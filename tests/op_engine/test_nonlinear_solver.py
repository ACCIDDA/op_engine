"""Tests for the backend-neutral nonlinear solver contract."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pytest

from op_engine import (
    Array,
    CoreSolver,
    DenseNewtonSolver,
    LinearSolveOptions,
    ModelCore,
    NewtonConfig,
    NewtonKrylovConfig,
    NonlinearConvergenceError,
    NonlinearIntegrationDiagnostics,
    NonlinearMethodConfig,
    NonlinearProblem,
    NonlinearSolver,
    NonlinearSolveResult,
    require_converged,
)
from op_engine.core_solver import AdaptiveConfig, RunConfig
from op_engine.loop_ops import get_loop_adapter
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

    FloatArray = NDArray[np.floating]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"max_iterations": 0}, "positive integer"),
        ({"max_iterations": True}, "positive integer"),
        ({"rtol": -1.0}, "non-negative"),
        ({"atol": float("nan")}, "non-negative"),
        ({"damping": 0.0}, r"in \(0, 1]"),
        ({"damping": 1.1}, r"in \(0, 1]"),
        ({"convergence": "max"}, "'residual' or 'scaled'"),
        ({"convergence": "scaled", "atol": 0.0}, "positive atol"),
    ],
)
def test_newton_config_rejects_invalid_values(
    kwargs: dict[str, object],
    match: str,
) -> None:
    """Static iteration policy is validated before numerical execution."""
    with pytest.raises(ValueError, match=match):
        NewtonConfig(**kwargs)  # type: ignore[arg-type]


# Stage residual ``Y - b + h*k*Y*(1 + Y/s)`` for ``y' = -k*y*(1 + y/s)`` with
# states spanning 1e7..1e-9, as in the SDIRK report of issue #357.
_SCALES = np.asarray([1e7, 1e3, 1.0, 1e-4, 1e-9])
_RATES = np.asarray([0.3, 1.0, 2.0, 3.0, 4.0])
_STEP = 1e-9


@pytest.fixture(params=["numpy", "jax", "torch"])
def xp(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Yield each CPU float64 namespace the dense solver supports.

    Yields:
        NumPy, ``jax.numpy`` with x64 enabled, or Torch.
    """
    if request.param == "numpy":
        yield np
    elif request.param == "torch":
        yield pytest.importorskip("torch")
    else:
        jax = pytest.importorskip("jax")
        enable = getattr(jax, "enable_x64", None)
        if enable is None:
            enable = jax.experimental.enable_x64
        with enable():
            yield pytest.importorskip("jax.numpy")


def _masks(xp: Any) -> bool:  # noqa: ANN401
    """Whether the namespace has a loop adapter and therefore masks updates.

    Returns:
        True for JAX; eager NumPy/Torch without a registered adapter stop.
    """
    return get_loop_adapter(xp) is not None


def _host(value: Any) -> FloatArray:  # noqa: ANN401
    return np.asarray(value.detach() if hasattr(value, "detach") else value)


def _badly_scaled_stage(xp: Any) -> tuple[NonlinearProblem, Array, FloatArray]:  # noqa: ANN401
    """Return the stage problem, its predictor and the quadratic-formula root."""
    hk = _STEP * _RATES
    scales, rates = xp.asarray(_SCALES), xp.asarray(hk)

    def residual(value: Array) -> Array:
        return cast("Array", value - scales + rates * value * (1.0 + value / scales))

    def jacobian(value: Array) -> Array:
        return cast("Array", xp.diag(1.0 + rates * (1.0 + 2.0 * value / scales)))

    # Positive root of (hk/s) Y**2 + (1 + hk) Y - b = 0 in cancellation-free form.
    root = 2.0 * _SCALES / ((1.0 + hk) + np.sqrt((1.0 + hk) ** 2 + 4.0 * hk))
    problem = NonlinearProblem(residual=residual, jacobian=jacobian)
    return problem, cast("Array", xp.asarray(_SCALES)), root


def _square_root_problem(xp: Any, parameter: object) -> NonlinearProblem:  # noqa: ANN401
    """Return ``x**2 - p`` with its analytic Jacobian in namespace ``xp``."""
    return NonlinearProblem(
        residual=lambda value: cast("Array", value * value - parameter),
        jacobian=lambda value: cast("Array", xp.reshape(2.0 * value, (1, 1))),
    )


def test_scaled_convergence_accepts_badly_scaled_root_at_roundoff(xp: Any) -> None:  # noqa: ANN401
    """A root accurate to roundoff is converged under the weighted test (#357)."""
    problem, predictor, root = _badly_scaled_stage(xp)

    absolute = DenseNewtonSolver().solve(problem, predictor)
    scaled = DenseNewtonSolver(NewtonConfig(convergence="scaled")).solve(
        problem, predictor
    )

    # The residual floor of the 1e7 component exceeds the absolute 1e-10 gate.
    np.testing.assert_allclose(_host(absolute.value), root, rtol=1e-15, atol=0.0)
    assert float(absolute.diagnostics.residual_norm.item()) > 1e-10
    assert not bool(absolute.diagnostics.converged.item())
    np.testing.assert_array_equal(_host(scaled.value), _host(absolute.value))
    assert bool(require_converged(scaled).diagnostics.converged.item())
    assert scaled.diagnostics.scaled_residual_norm is not None
    assert float(scaled.diagnostics.scaled_residual_norm.item()) < 1e-6


def test_scaled_early_exit_updates_a_passing_guess_once(
    xp: Any,  # noqa: ANN401
) -> None:
    """A guess within relative tolerance still receives one Newton update."""
    problem, predictor, root = _badly_scaled_stage(xp)

    result = DenseNewtonSolver(
        NewtonConfig(convergence="scaled", early_exit=True)
    ).solve(problem, predictor)

    # The explicit predictor already satisfies |Y_i - root_i| <= 1e-8 |root_i|.
    np.testing.assert_allclose(_host(predictor), root, rtol=1e-8, atol=0.0)
    updates = 8 if _masks(xp) else 1
    assert bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == updates
    assert result.diagnostics.residual_evaluations == updates + 1
    assert result.diagnostics.jacobian_evaluations == updates
    np.testing.assert_allclose(_host(result.value), root, rtol=1e-15, atol=0.0)


def test_scaled_convergence_accepts_exact_zero_with_tiny_atol(xp: Any) -> None:  # noqa: ANN401
    """An atol that underflows the state dtype does not make 0 / 0 residuals."""
    zero = xp.asarray([0.0], dtype=xp.float32)

    result = DenseNewtonSolver(NewtonConfig(convergence="scaled", atol=1e-46)).solve(
        NonlinearProblem(
            residual=lambda value: value,
            jacobian=lambda value: xp.ones((1, 1), dtype=value.dtype),
        ),
        zero,
    )

    assert bool(result.diagnostics.converged.item())
    assert float(result.value.item()) == 0.0


def test_early_exit_stops_after_first_converged_update(xp: Any) -> None:  # noqa: ANN401
    """Newton from 1.5 meets |x**2 - 2| <= 1e-10 + 1e-8 * 0.25 at update three."""
    result = DenseNewtonSolver(NewtonConfig(early_exit=True)).solve(
        _square_root_problem(xp, 2.0), xp.asarray([1.5], dtype=xp.float64)
    )

    # Errors are 2.5e-3, 2.1e-6 and 1.6e-12 after updates one to three; the
    # fourth would reach the float64 root itself.
    updates = 8 if _masks(xp) else 3
    third = 1.5
    for _ in range(3):
        third = (third + 2.0 / third) / 2.0
    assert bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == updates
    assert result.diagnostics.residual_evaluations == updates + 1
    assert result.diagnostics.jacobian_evaluations == updates
    np.testing.assert_allclose(_host(result.value), third, rtol=1e-15)
    np.testing.assert_allclose(_host(result.value), np.sqrt(2.0), rtol=1e-11)


def test_scaled_early_exit_reports_divergence_with_scaled_residual(
    xp: Any,  # noqa: ANN401
) -> None:
    """A rootless residual exhausts the cap and names its scaled norm."""
    result = DenseNewtonSolver(
        NewtonConfig(max_iterations=5, convergence="scaled", early_exit=True)
    ).solve(_square_root_problem(xp, -1.0), xp.asarray([0.5], dtype=xp.float64))

    assert not bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == 5
    with pytest.raises(NonlinearConvergenceError, match="scaled residual RMS="):
        require_converged(result)


def test_new_newton_controls_are_keyword_only() -> None:
    """Positional construction keeps its pre-#357 meaning for both configs."""
    inner = LinearSolveOptions(rtol=1e-3, atol=0.0)

    dense = NewtonConfig(5, 1e-6, 1e-9, 0.5)
    krylov = NewtonKrylovConfig(5, 1e-6, 1e-9, 0.5, inner, 4)

    assert (dense.max_iterations, dense.rtol, dense.atol, dense.damping) == (
        5,
        1e-6,
        1e-9,
        0.5,
    )
    assert (dense.convergence, dense.early_exit) == ("residual", False)
    assert (krylov.linear_options, krylov.max_backtracks) == (inner, 4)
    assert (krylov.convergence, krylov.early_exit) == ("residual", True)
    with pytest.raises(TypeError):
        NewtonConfig(5, 1e-6, 1e-9, 0.5, "scaled")  # type: ignore[misc]


def test_dense_newton_solves_scalar_root_and_exposes_diagnostics() -> None:
    """A scalar root converges with complete, array-valued diagnostics."""

    def residual(value: Array) -> Array:
        xp = value.__array_namespace__()
        return cast("Array", xp.subtract(xp.multiply(value, value), 2.0))

    def jacobian(value: Array) -> Array:
        xp = value.__array_namespace__()
        return cast("Array", xp.reshape(xp.multiply(value, 2.0), (1, 1)))

    solver = DenseNewtonSolver(NewtonConfig(max_iterations=6, atol=1e-14))
    result = solver.solve(
        NonlinearProblem(residual=residual, jacobian=jacobian),
        np.asarray([1.5], dtype=np.float64),
    )

    assert isinstance(solver, NonlinearSolver)
    assert result.value.__array_namespace__() is np
    np.testing.assert_allclose(result.value, np.sqrt(2.0), rtol=1e-13)
    assert bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == 6
    assert result.diagnostics.residual_evaluations == 7
    assert result.diagnostics.jacobian_evaluations == 6
    assert float(result.diagnostics.residual_norm.item()) < 1e-13
    assert require_converged(result) is result


def test_dense_newton_solves_vector_root() -> None:
    """The dense default flattens a vector residual into one Newton system."""
    target = np.asarray([2.0, 3.0], dtype=np.float64)

    def residual(value: Array) -> Array:
        value_numpy = cast("FloatArray", value)
        return value_numpy * value_numpy - target

    def jacobian(value: Array) -> Array:
        return np.diag(2.0 * cast("FloatArray", value))

    result = DenseNewtonSolver().solve(
        NonlinearProblem(residual=residual, jacobian=jacobian),
        np.asarray([1.5, 2.0], dtype=np.float64),
    )

    np.testing.assert_allclose(result.value, np.sqrt(target), rtol=1e-13)
    assert bool(result.diagnostics.converged.item())


def test_nonconvergence_is_data_until_checked_at_eager_boundary() -> None:
    """Iteration exhaustion is inspectable and only raises when explicitly checked."""

    def residual(value: Array) -> Array:
        xp = value.__array_namespace__()
        return cast("Array", xp.subtract(xp.multiply(value, value), 2.0))

    def jacobian(value: Array) -> Array:
        xp = value.__array_namespace__()
        return cast("Array", xp.reshape(xp.multiply(value, 2.0), (1, 1)))

    result = DenseNewtonSolver(
        NewtonConfig(max_iterations=1, rtol=0.0, atol=1e-14)
    ).solve(
        NonlinearProblem(residual=residual, jacobian=jacobian),
        np.asarray([10.0], dtype=np.float64),
    )

    assert not bool(result.diagnostics.converged.item())
    with pytest.raises(NonlinearConvergenceError) as caught:
        require_converged(result)
    assert caught.value.result is result


def test_dense_newton_requires_dense_jacobian() -> None:
    """A JVP-only problem remains valid for custom solvers, not the dense default."""
    problem = NonlinearProblem(
        residual=lambda value: value,
        jvp=lambda _value, vector: vector,
    )

    with pytest.raises(ValueError, match=r"requires NonlinearProblem.jacobian"):
        DenseNewtonSolver().solve(problem, np.asarray([1.0]))


def test_dense_newton_requires_floating_initial_guess() -> None:
    """Dense Array-API linear solves reject integer nonlinear iterates early."""
    problem = NonlinearProblem(
        residual=lambda value: value,
        jacobian=lambda _value: np.asarray([[1]]),
    )

    with pytest.raises(TypeError, match="floating-point dtype"):
        DenseNewtonSolver().solve(problem, np.asarray([1], dtype=np.int64))


def test_dense_newton_validates_callback_shape_and_dtype() -> None:
    """Callbacks cannot silently change the numerical problem boundary."""
    initial = np.asarray([1.0, 2.0], dtype=np.float64)

    with pytest.raises(ValueError, match="residual shape"):
        DenseNewtonSolver().solve(
            NonlinearProblem(
                residual=lambda _value: np.asarray([1.0]),
                jacobian=lambda _value: np.eye(2),
            ),
            initial,
        )

    with pytest.raises(TypeError, match=r"residual must preserve.*dtype"):
        DenseNewtonSolver().solve(
            NonlinearProblem(
                residual=lambda value: np.ones_like(value, dtype=np.float32),
                jacobian=lambda _value: np.eye(2),
            ),
            initial,
        )


def test_dense_newton_jax_jit_and_grad_unroll_iterations() -> None:
    """JAX traces and differentiates the fixed Newton iterations without host reads."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    solver = DenseNewtonSolver(NewtonConfig(max_iterations=6, rtol=1e-6, atol=1e-7))

    def solve(parameter: Array) -> tuple[Array, Array, Array]:
        def residual(value: Array) -> Array:
            return cast("Array", jnp.subtract(jnp.multiply(value, value), parameter))

        def jacobian(value: Array) -> Array:
            return cast("Array", jnp.reshape(jnp.multiply(value, 2.0), (1, 1)))

        result = solver.solve(
            NonlinearProblem(residual=residual, jacobian=jacobian),
            cast("Array", jnp.asarray([1.5], dtype=parameter.dtype)),
        )
        return (
            cast("Array", result.value[0]),
            result.diagnostics.converged,
            result.diagnostics.residual_norm,
        )

    parameter = jnp.asarray(2.0, dtype=jnp.float32)
    eager_value, eager_converged, _eager_norm = solve(parameter)
    compiled = jax.jit(solve)
    compiled_value, compiled_converged, compiled_norm = compiled(parameter)
    differentiated = jax.jit(jax.value_and_grad(lambda value: solve(value)[0]))
    value, gradient = differentiated(parameter)

    assert eager_value.__array_namespace__() is jnp
    assert bool(eager_converged.item())
    assert bool(compiled_converged.item())
    assert float(compiled_norm.item()) < 1e-6
    assert np.allclose(compiled_value, eager_value, rtol=1e-6)
    assert np.allclose(value, np.sqrt(2.0), rtol=1e-6)
    assert np.allclose(gradient, 1.0 / (2.0 * np.sqrt(2.0)), rtol=1e-5)


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_early_exit_gradient_follows_selected_update(backend: str) -> None:
    """JIT/autograd return and differentiate update two (NumPy has no AD)."""
    # |x**2 - 2| <= 1e-5 + 1e-4 * 0.25 first holds after the second update.
    solver = DenseNewtonSolver(
        NewtonConfig(max_iterations=6, rtol=1e-4, atol=1e-5, early_exit=True)
    )
    computed: list[int] = []

    def solve(parameter: Any) -> tuple[Any, Any]:  # noqa: ANN401
        xp = jnp if backend == "jax" else torch
        result = solver.solve(
            _square_root_problem(xp, parameter),
            xp.asarray([1.5], dtype=parameter.dtype),
        )
        computed.append(result.diagnostics.iterations)
        return result.value[0], result.diagnostics.converged

    if backend == "jax":
        jax = pytest.importorskip("jax")
        jnp = pytest.importorskip("jax.numpy")
        parameter = jnp.asarray(2.0, dtype=jnp.float32)
        root, converged = jax.jit(solve)(parameter)
        gradient = jax.jit(jax.grad(lambda value: solve(value)[0]))(parameter)
        expected_computed = [6, 6]
    else:
        torch = pytest.importorskip("torch")
        parameter = torch.tensor(2.0, dtype=torch.float32, requires_grad=True)
        root, converged = solve(parameter)
        (gradient,) = torch.autograd.grad(root, parameter)
        expected_computed = [2]

    # Two Newton maps x <- (x + p / x) / 2 from 1.5, differentiated by hand.
    first = (1.5 + 2.0 / 1.5) / 2.0
    second = (first + 2.0 / first) / 2.0
    first_derivative = 1.0 / (2.0 * 1.5)
    second_derivative = 0.5 * (first_derivative * (1.0 - 2.0 / first**2) + 1.0 / first)
    assert computed == expected_computed
    assert bool(converged.item())
    np.testing.assert_allclose(_host(root), second, rtol=1e-7)
    assert abs(second - np.sqrt(2.0)) > 1e-6
    np.testing.assert_allclose(_host(gradient), second_derivative, rtol=1e-6)


def test_jax_masked_singular_update_keeps_gradient_finite() -> None:
    """Updates masked after convergence ignore a singular Jacobian.

    For ``x**2 * (2 - x) - p`` the first update from ``x0 = 1`` gives exactly
    ``x1 = p``, with derivative one. At ``p = 0`` that is a root with a singular
    Jacobian, so the default path's next update is non-finite in value and
    gradient. The compiled Torch masked path is covered in test_torch_loop.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def solve(parameter: Array, *, early_exit: bool) -> Array:
        result = DenseNewtonSolver(NewtonConfig(early_exit=early_exit)).solve(
            NonlinearProblem(
                residual=lambda x: x * x * (2.0 - x) - parameter,
                jacobian=lambda x: jnp.reshape(4.0 * x - 3.0 * x * x, (1, 1)),
            ),
            cast("Array", jnp.ones(1, dtype=parameter.dtype)),
        )
        return cast("Array", result.value[0])

    parameter = jnp.asarray(0.0, dtype=jnp.float32)
    value, gradient = jax.jit(
        jax.value_and_grad(lambda value: solve(value, early_exit=True))
    )(parameter)
    default = jax.value_and_grad(lambda value: solve(value, early_exit=False))

    assert float(value) == 0.0
    assert float(gradient) == 1.0
    assert all(not np.isfinite(float(item)) for item in default(parameter))


def test_early_exit_rejects_damped_dense_updates() -> None:
    """One damped update would keep part of the guess's explicit derivative."""
    config = NewtonConfig(damping=0.9, early_exit=True)
    with pytest.raises(ValueError, match="requires damping=1"):
        DenseNewtonSolver(config)
    assert DenseNewtonSolver(NewtonConfig(damping=0.9)).config.damping == 0.9
    assert NewtonKrylovConfig(damping=0.9).early_exit


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("convergence", ["residual", "scaled"])
def test_early_exit_keeps_stiff_sdirk_gradients_implicit(
    backend: str, convergence: Literal["residual", "scaled"]
) -> None:
    """Stages whose predictor already passes keep the L-stable derivative.

    ``y' = -1000 * (y - theta)`` starts at its equilibrium, so every stage guess
    passes. Ten unit steps forget ``y0`` and follow ``theta``: the derivatives
    are one and zero, whereas differentiating the guesses gives about 1e53.
    """
    if backend == "jax":
        jax = pytest.importorskip("jax")
        xp = pytest.importorskip("jax.numpy")
    else:
        torch = pytest.importorskip("torch")
        xp = torch

    def final_state(inputs: Any) -> Any:  # noqa: ANN401
        core = ModelCore(1, 1, np.linspace(0.0, 10.0, 11))
        core.set_initial_state(xp.reshape(inputs[1], (1, 1)))
        solver = DenseNewtonSolver(
            NewtonConfig(rtol=1e-6, atol=1e-6, convergence=convergence, early_exit=True)
        )
        CoreSolver(core).run(
            lambda _time, state: -1000.0 * (state - inputs[0]),
            config=RunConfig(
                method="sdirk2",
                nonlinear=NonlinearMethodConfig(
                    rhs_jacobian=lambda _time, state: xp.full(
                        (1, 1), -1000.0, dtype=state.dtype
                    ),
                    solver=solver,
                ),
            ),
        )
        return core.get_current_state()[0, 0]

    if backend == "jax":
        inputs = xp.ones(2, dtype=xp.float32)
        value, gradient = jax.value_and_grad(final_state)(inputs)
    else:
        inputs = torch.ones(2, dtype=torch.float32, requires_grad=True)
        value = final_state(inputs)
        (gradient,) = torch.autograd.grad(value, inputs)

    np.testing.assert_allclose(_host(value), 1.0, rtol=1e-6)
    np.testing.assert_allclose(_host(gradient), [1.0, 0.0], atol=1e-4)


def test_fixed_sdirk2_scaled_newton_accepts_badly_scaled_stages(
    xp: Any,  # noqa: ANN401
) -> None:
    """Roundoff-limited fixed SDIRK2 stages of a 1e7..1e-9 state converge (#357)."""
    scales, rates = xp.asarray(_SCALES), xp.asarray(_RATES)

    def run(newton: NewtonConfig) -> tuple[ModelCore, object]:
        def rhs(_time: float, state: Array) -> Array:
            value = xp.reshape(state, (5,))
            return cast(
                "Array",
                xp.reshape(-rates * value * (1.0 + value / scales), state.shape),
            )

        def jacobian(_time: float, state: Array) -> Array:
            value = xp.reshape(state, (5,))
            return cast("Array", xp.diag(-rates * (1.0 + 2.0 * value / scales)))

        core = ModelCore(
            5,
            1,
            np.linspace(0.0, 1e-7, 11),
            options=ModelCoreOptions(dtype=np.float64),
        )
        core.set_initial_state(xp.reshape(scales, (5, 1)))
        config = RunConfig(
            method="sdirk2",
            nonlinear=NonlinearMethodConfig(
                rhs_jacobian=jacobian, solver=DenseNewtonSolver(newton)
            ),
        )
        return core, CoreSolver(core).run(rhs, config=config)

    with pytest.raises(NonlinearConvergenceError, match="after 8 iterations"):
        run(NewtonConfig())
    core, diagnostics = run(NewtonConfig(convergence="scaled", early_exit=True))

    # Bernoulli solution of y' = -k*y*(1 + y/s) with y(0) = s.
    decay = np.exp(-_RATES * 1e-7)
    exact = _SCALES * decay / (2.0 - decay)
    assert isinstance(diagnostics, NonlinearIntegrationDiagnostics)
    assert diagnostics.require_converged() is diagnostics
    iterations = np.asarray(diagnostics.iterations)
    assert np.all(iterations == 8) if _masks(xp) else np.all(iterations < 8)
    np.testing.assert_allclose(
        _host(core.get_current_state()).ravel(), exact, rtol=1e-12
    )


class _MixedNewton:
    """Dense Newton that drops the scaled norm from every second solve."""

    def __init__(self, config: NewtonConfig) -> None:
        self._solver = DenseNewtonSolver(config)
        self._solves = 0

    def solve(self, problem: NonlinearProblem, initial: Array) -> NonlinearSolveResult:
        """Return the dense result, without its scaled norm on even solves."""
        result = self._solver.solve(problem, initial)
        self._solves += 1
        if self._solves % 2:
            return result
        return replace(
            result, diagnostics=replace(result.diagnostics, scaled_residual_norm=None)
        )


@pytest.mark.parametrize("path", ["fixed", "adaptive", "replay"])
def test_sdirk_collects_scaled_residual_norms_per_stage(xp: Any, path: str) -> None:  # noqa: ANN401
    """Each stage reports its weighted norm; residual mode reports none (#370)."""
    times = np.asarray([0.0, 0.5, 1.0])

    def rhs(_time: object, state: Array) -> Array:
        return cast("Array", -state * state)

    def run(solver: NonlinearSolver) -> tuple[NonlinearIntegrationDiagnostics, Array]:
        config = RunConfig(
            method="sdirk2",
            adaptive=path != "fixed",
            adaptive_cfg=AdaptiveConfig(),
            nonlinear=NonlinearMethodConfig(
                rhs_jacobian=lambda _time, state: (-2.0 * state).reshape(1, 1),
                solver=solver,
            ),
        )

        def prepared() -> CoreSolver:
            core = ModelCore(1, 1, times)
            core.set_initial_state(xp.asarray([[1.0]], dtype=xp.float32))
            return CoreSolver(core)

        core_solver = prepared()
        diagnostics = core_solver.run(rhs, config=config)
        if path == "replay":
            schedule = core_solver.last_adaptive_schedule
            assert schedule is not None
            core_solver = prepared()
            diagnostics = core_solver.replay_adaptive_schedule(
                rhs, schedule, config=config
            )
        assert diagnostics is not None
        return diagnostics, core_solver.core.get_current_state()

    newton = NewtonConfig(rtol=1e-3, atol=1e-3, convergence="scaled")
    scaled, state = run(DenseNewtonSolver(newton))
    default, _ = run(DenseNewtonSolver(NewtonConfig(rtol=1e-3, atol=1e-3)))
    mixed, _ = run(cast("NonlinearSolver", _MixedNewton(newton)))

    norms = scaled.scaled_residual_norm
    assert norms is not None
    assert default.scaled_residual_norm is None
    assert norms.shape == scaled.residual_norm.shape
    assert norms.dtype == state.dtype
    # The state decays from 1 to about 1/2, so each stage scale
    # 1e-3 * (1 + |Y|) lies between 1.4e-3 and 2.1e-3.
    residual = np.asarray(scaled.residual_norm)
    assert np.all(np.asarray(norms) <= residual / 1.4e-3)
    assert np.all(np.asarray(norms) >= residual / 2.1e-3)
    # Stages without a scaled norm are nan, not zero, when other stages have one.
    assert mixed.scaled_residual_norm is not None
    missing = np.isnan(np.asarray(mixed.scaled_residual_norm))
    np.testing.assert_array_equal(missing, np.arange(missing.size) % 2 == 1)
