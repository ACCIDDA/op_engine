"""Tests for the backend-neutral nonlinear solver contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from op_engine import (
    Array,
    DenseNewtonSolver,
    NewtonConfig,
    NonlinearConvergenceError,
    NonlinearProblem,
    NonlinearSolver,
    require_converged,
)

if TYPE_CHECKING:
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


def _badly_scaled_stage() -> tuple[NonlinearProblem, FloatArray]:
    """Return the stage problem and its independent quadratic-formula root."""
    hk = _STEP * _RATES

    def residual(value: Array) -> Array:
        state = cast("FloatArray", value)
        return state - _SCALES + hk * state * (1.0 + state / _SCALES)

    def jacobian(value: Array) -> Array:
        return np.diag(1.0 + hk * (1.0 + 2.0 * cast("FloatArray", value) / _SCALES))

    # Positive root of (hk/s) Y**2 + (1 + hk) Y - b = 0 in cancellation-free form.
    root = 2.0 * _SCALES / ((1.0 + hk) + np.sqrt((1.0 + hk) ** 2 + 4.0 * hk))
    return NonlinearProblem(residual=residual, jacobian=jacobian), root


def _sqrt_two_problem() -> NonlinearProblem:
    return NonlinearProblem(
        residual=lambda value: cast("FloatArray", value) ** 2 - 2.0,
        jacobian=lambda value: np.reshape(2.0 * cast("FloatArray", value), (1, 1)),
    )


def test_scaled_convergence_accepts_badly_scaled_root_at_roundoff() -> None:
    """A root accurate to roundoff is converged under the weighted test (#357)."""
    problem, root = _badly_scaled_stage()

    absolute = DenseNewtonSolver().solve(problem, _SCALES.copy())
    scaled = DenseNewtonSolver(NewtonConfig(convergence="scaled")).solve(
        problem, _SCALES.copy()
    )

    # The residual floor of the 1e7 component exceeds the absolute 1e-10 gate.
    np.testing.assert_allclose(absolute.value, root, rtol=1e-15, atol=0.0)
    assert float(absolute.diagnostics.residual_norm.item()) > 1e-10
    assert not bool(absolute.diagnostics.converged.item())
    np.testing.assert_array_equal(scaled.value, absolute.value)
    assert bool(require_converged(scaled).diagnostics.converged.item())
    assert scaled.diagnostics.scaled_residual_norm is not None
    assert float(scaled.diagnostics.scaled_residual_norm.item()) < 1e-6


def test_scaled_early_exit_returns_first_iterate_within_relative_tolerance() -> None:
    """The weighted test bounds each component's relative stage error by rtol."""
    problem, root = _badly_scaled_stage()

    result = DenseNewtonSolver(
        NewtonConfig(convergence="scaled", early_exit=True)
    ).solve(problem, _SCALES.copy())

    # The explicit predictor already satisfies |Y_i - root_i| <= 1e-8 |root_i|.
    assert bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == 0
    assert result.diagnostics.residual_evaluations == 1
    assert result.diagnostics.jacobian_evaluations == 0
    np.testing.assert_allclose(result.value, root, rtol=1e-8, atol=0.0)


def test_early_exit_stops_after_first_converged_update() -> None:
    """Newton from 1.5 meets |x**2 - 2| <= 1e-10 + 1e-8 * 0.25 at update three."""
    result = DenseNewtonSolver(NewtonConfig(early_exit=True)).solve(
        _sqrt_two_problem(), np.asarray([1.5])
    )

    # Errors are 2.5e-3, 2.1e-6 and 1.6e-12 after updates one to three.
    assert bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == 3
    assert result.diagnostics.residual_evaluations == 4
    assert result.diagnostics.jacobian_evaluations == 3
    np.testing.assert_allclose(result.value, np.sqrt(2.0), rtol=1e-11)


def test_scaled_early_exit_reports_divergence_with_scaled_residual() -> None:
    """A rootless residual exhausts the cap and names its scaled norm."""
    result = DenseNewtonSolver(
        NewtonConfig(max_iterations=5, convergence="scaled", early_exit=True)
    ).solve(
        NonlinearProblem(
            residual=lambda value: cast("FloatArray", value) ** 2 + 1.0,
            jacobian=lambda value: np.reshape(2.0 * cast("FloatArray", value), (1, 1)),
        ),
        np.asarray([0.5]),
    )

    assert not bool(result.diagnostics.converged.item())
    assert result.diagnostics.iterations == 5
    with pytest.raises(NonlinearConvergenceError, match="scaled residual RMS="):
        require_converged(result)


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


def test_dense_newton_jax_early_exit_masks_traced_updates() -> None:
    """JIT keeps the fixed trip but returns and differentiates update two."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    # |x**2 - 2| <= 1e-5 + 1e-4 * 0.25 first holds after the second update.
    config = NewtonConfig(max_iterations=6, rtol=1e-4, atol=1e-5, early_exit=True)
    eager = DenseNewtonSolver(config).solve(
        _sqrt_two_problem(), np.asarray([1.5], dtype=np.float32)
    )
    computed: list[int] = []

    def solve(parameter: Array) -> tuple[Array, Array]:
        result = DenseNewtonSolver(config).solve(
            NonlinearProblem(
                residual=lambda value: cast(
                    "Array", jnp.subtract(jnp.multiply(value, value), parameter)
                ),
                jacobian=lambda value: cast(
                    "Array", jnp.reshape(jnp.multiply(value, 2.0), (1, 1))
                ),
            ),
            cast("Array", jnp.asarray([1.5], dtype=parameter.dtype)),
        )
        computed.append(result.diagnostics.iterations)
        return cast("Array", result.value[0]), result.diagnostics.converged

    parameter = jnp.asarray(2.0, dtype=jnp.float32)
    root, converged = jax.jit(solve)(parameter)
    gradient = jax.jit(jax.grad(lambda value: solve(value)[0]))(parameter)

    # Two Newton maps x <- (x + p / x) / 2 from 1.5, differentiated by hand.
    first = (1.5 + 2.0 / 1.5) / 2.0
    second = (first + 2.0 / first) / 2.0
    first_derivative = 1.0 / (2.0 * 1.5)
    second_derivative = 0.5 * (first_derivative * (1.0 - 2.0 / first**2) + 1.0 / first)
    assert eager.diagnostics.iterations == 2
    assert computed == [6, 6]
    assert bool(converged.item())
    np.testing.assert_allclose(eager.value[0], second, rtol=1e-7)
    np.testing.assert_allclose(np.asarray(root), second, rtol=1e-7)
    assert abs(second - np.sqrt(2.0)) > 1e-6
    np.testing.assert_allclose(np.asarray(gradient), second_derivative, rtol=1e-6)
