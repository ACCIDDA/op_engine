"""Implicit and IMEX fixed steps through one compiled loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_engine import (
    CoreSolver,
    DenseNewtonSolver,
    ModelCore,
    NewtonConfig,
    NonlinearIntegrationConvergenceError,
    NonlinearMethodConfig,
    loop_ops,
)
from op_engine.core_solver import OperatorSpecs, RunConfig
from op_engine.loop_ops import LoopAdapter
from op_engine.matrix_ops import make_stage_operator_factory

if TYPE_CHECKING:
    from collections.abc import Iterator

LINEARIZED = ("implicit-euler", "trapezoidal", "bdf2", "ros2")
IMEX = ("imex-euler", "imex-heun-tr", "imex-trbdf2", "imex-ark3")
METHODS = (*LINEARIZED, "sdirk2", *IMEX)
SOLVER = DenseNewtonSolver(NewtonConfig(rtol=1e-10, atol=1e-12))


@pytest.fixture
def jax() -> Iterator[Any]:
    """Yield JAX with float64 enabled.

    Yields:
        The JAX module.
    """
    module = pytest.importorskip("jax")
    previous = module.config.jax_enable_x64
    module.config.update("jax_enable_x64", True)  # noqa: FBT003
    yield module
    module.config.update("jax_enable_x64", previous)


def _operators(xp: Any, method: str, rate: Any) -> OperatorSpecs:  # noqa: ANN401
    base = -rate * xp.asarray([[1.0, 0.0], [0.0, 2.0]], dtype=xp.float64)

    def factory(scheme: str) -> Any:  # noqa: ANN401
        return make_stage_operator_factory(lambda _ctx: base, scheme=scheme)

    if method == "imex-trbdf2":
        return OperatorSpecs(tr=factory("trapezoidal"), bdf2=factory("implicit-euler"))
    if method == "imex-heun-tr":
        return OperatorSpecs(default=factory("trapezoidal"))
    return OperatorSpecs(default=factory("implicit-euler"))


def _solve(  # noqa: PLR0913
    xp: Any,  # noqa: ANN401
    method: str,
    rate: Any,  # noqa: ANN401
    times: np.ndarray,
    *,
    loop: str = "scan",
    checkpoint: bool = False,
    solver: DenseNewtonSolver = SOLVER,
) -> tuple[Any, Any]:
    """Solve a coupled nonlinear problem whose coefficients depend on time.

    Returns:
        Trajectory and any nonlinear diagnostics.
    """
    core = ModelCore(2, 1, times)
    core.set_initial_state(xp.asarray([[1.0], [0.5]], dtype=xp.float64))

    def rhs(time: Any, y: Any) -> Any:  # noqa: ANN401
        first, second = y[0, 0], y[1, 0]
        mixing = first * second
        return xp.stack([
            xp.stack([-rate * (1.0 + time) * mixing]),
            xp.stack([mixing - 2.0 * rate * second]),
        ])

    def jacobian(time: Any, y: Any) -> Any:  # noqa: ANN401
        first, second = y[0, 0], y[1, 0]
        scale = -rate * (1.0 + time)
        return xp.stack([
            xp.stack([scale * second, scale * first]),
            xp.stack([second, first - 2.0 * rate]),
        ])

    config = RunConfig(
        method=cast("Any", method),
        fixed_loop=cast("Any", loop),
        fixed_checkpoint=checkpoint,
        jacobian=jacobian,
        nonlinear=NonlinearMethodConfig(rhs_jacobian=jacobian, solver=solver)
        if method == "sdirk2"
        else None,
        operators=_operators(xp, method, rate) if method in IMEX else OperatorSpecs(),
    )
    diagnostics = CoreSolver(core).run(rhs, config=config)
    return core.state_array, diagnostics


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("checkpoint", [False, True])
def test_scan_matches_unrolled_values_and_derivatives(
    jax: Any,  # noqa: ANN401
    method: str,
    *,
    checkpoint: bool,
) -> None:
    """One compiled loop gives the eager NumPy solution and its derivative."""
    xp = jax.numpy
    times = np.linspace(0.0, 1.5, 8)
    expected, _ = _solve(np, method, 1.3, times, loop="unroll")

    def final(rate: Any) -> Any:  # noqa: ANN401
        states, _ = _solve(xp, method, rate, times, checkpoint=checkpoint)
        return states[-1].sum(), states

    (_, states), slope = jax.jit(jax.value_and_grad(final, has_aux=True))(1.3)
    np.testing.assert_allclose(states, expected, rtol=1e-12)
    step = 1e-5
    above, below = (
        _solve(np, method, 1.3 + shift, times, loop="unroll")[0][-1].sum()
        for shift in (step, -step)
    )
    assert float(slope) == pytest.approx((above - below) / (2.0 * step), rel=1e-7)


def _equations(graph: Any) -> int:  # noqa: ANN401
    """Count equations, including those in nested programs.

    Returns:
        Total number of equations.
    """
    count = 0
    for equation in graph.eqns:
        count += 1
        for value in equation.params.values():
            inner = getattr(value, "jaxpr", value)
            if hasattr(inner, "eqns"):
                count += _equations(inner)
    return count


@pytest.mark.parametrize("method", METHODS)
def test_traced_program_does_not_grow_with_steps(jax: Any, method: str) -> None:  # noqa: ANN401
    """Trace size is constant when scanned and linear when unrolled (#365)."""

    def size(steps: int, loop: str) -> int:
        times = np.linspace(0.0, 1.0, steps + 1)
        graph = jax.make_jaxpr(
            lambda rate: _solve(jax.numpy, method, rate, times, loop=loop)
        )(1.0)
        return _equations(graph.jaxpr)

    assert size(8, "scan") == size(64, "scan")
    assert size(8, "unroll") > 1.5 * size(4, "unroll")


@pytest.mark.parametrize("method", METHODS)
def test_scan_batches_parameters(jax: Any, method: str) -> None:  # noqa: ANN401
    """Independent parameter values share one compiled program under ``vmap``."""
    times = np.linspace(0.0, 1.0, 6)
    rates = (0.4, 1.7)
    batch = jax.jit(jax.vmap(lambda r: _solve(jax.numpy, method, r, times)[0]))(
        jax.numpy.asarray(rates)
    )
    for row, rate in zip(batch, rates, strict=True):
        expected, _ = _solve(np, method, rate, times, loop="unroll")
        np.testing.assert_allclose(row, expected, rtol=1e-12)


@pytest.mark.parametrize("update", [True, False])
@pytest.mark.parametrize("convergence", ["residual", "scaled"])
def test_sdirk_scan_keeps_every_diagnostic(
    jax: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
    convergence: str,
    *,
    update: bool,
) -> None:
    """Each field matches the unrolled record, with or without row updates."""
    if not update:
        monkeypatch.setattr(
            loop_ops, "_LOOP_ADAPTERS", {"jax.numpy": LoopAdapter(jax.lax.scan)}
        )
    solver = DenseNewtonSolver(
        NewtonConfig(rtol=1e-8, atol=1e-10, convergence=cast("Any", convergence))
    )
    records = [
        jax.jit(
            lambda rate, loop=loop: _solve(
                jax.numpy,
                "sdirk2",
                rate,
                np.linspace(0.0, 1.0, 5),
                loop=loop,
                solver=solver,
            )[1]
        )(1.1)
        for loop in ("scan", "unroll")
    ]
    leaves = [jax.tree_util.tree_flatten(record) for record in records]
    assert leaves[0][1] == leaves[1][1]
    assert records[0].stage_converged.shape == (8,)
    for scanned, unrolled in zip(leaves[0][0], leaves[1][0], strict=True):
        assert scanned.dtype == unrolled.dtype
        # Residuals of converged stages are themselves rounding error.
        np.testing.assert_allclose(scanned, unrolled, rtol=1e-6, atol=1e-6)


def test_sdirk_scan_reports_failed_steps(jax: Any) -> None:  # noqa: ANN401
    """An eager scan raises at the end; a compiled one returns the record."""
    weak = DenseNewtonSolver(NewtonConfig(max_iterations=1, rtol=1e-14, atol=1e-14))
    times = np.linspace(0.0, 1.0, 4)
    core = ModelCore(1, 1, times)
    core.set_initial_state(jax.numpy.asarray([[1.0]]))
    solver = CoreSolver(core)
    config = RunConfig(
        method="sdirk2",
        fixed_loop="scan",
        nonlinear=NonlinearMethodConfig(
            rhs_jacobian=lambda _t, y: cast("Any", -2.0 * cast("Any", y)), solver=weak
        ),
    )
    with pytest.raises(NonlinearIntegrationConvergenceError) as caught:
        solver.run(lambda _t, y: cast("Any", -(cast("Any", y) ** 2)), config=config)
    assert caught.value.diagnostics is solver.last_nonlinear_diagnostics
    assert core.current_step == 0

    _, record = jax.jit(
        lambda rate: _solve(jax.numpy, "sdirk2", rate, times, solver=weak)
    )(1.0)
    assert not bool(record.converged)
    with pytest.raises(NonlinearIntegrationConvergenceError):
        record.require_converged()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("method", [*LINEARIZED, *IMEX])
def test_registered_eager_adapters_run_implicit_steps(
    backend: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loop driver is not specific to JAX."""
    xp = pytest.importorskip(backend)

    def scan(body: Any, carry: Any, inputs: Any) -> tuple[Any, None]:  # noqa: ANN401
        for item in zip(*inputs, strict=True):
            carry, output = body(carry, item)
            assert output is None
        return carry, None

    def update(buffer: Any, index: Any, value: Any) -> Any:  # noqa: ANN401
        rows = list(buffer)
        rows[int(index)] = value
        return xp.stack(rows)

    times = np.linspace(0.0, 1.0, 6)
    rate = xp.asarray(1.3, dtype=xp.float64)
    expected, _ = _solve(np, method, 1.3, times, loop="unroll")
    monkeypatch.setattr(
        loop_ops,
        "_LOOP_ADAPTERS",
        dict.fromkeys(
            ("array_api_compat.numpy", "array_api_compat.torch"),
            LoopAdapter(scan=scan, update=update),
        ),
    )
    actual, _ = _solve(xp, method, rate, times)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-12)
