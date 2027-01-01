"""Save-grid replay scans, traced IMEX operators and unused error estimates."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from array_api_compat import array_namespace
from scipy.sparse import csr_matrix

from op_engine import CoreSolver, ModelCore, loop_ops
from op_engine.core_solver import (
    AdaptiveConfig,
    AdaptiveStepSchedule,
    OperatorSpecs,
    RunConfig,
)
from op_engine.loop_ops import LoopAdapter
from op_engine.matrix_ops import StageOperatorContext, make_stage_operator_factory

if TYPE_CHECKING:
    from collections.abc import Iterator

TIMES = np.asarray([0.0, 0.2, 0.5, 1.0])
IMEX = ("imex-euler", "imex-heun-tr", "imex-trbdf2", "imex-ark3")
OPERATOR = np.asarray([[-2.0, 1.0], [0.5, -1.5]])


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


def _operators(method: str, base: Any) -> OperatorSpecs:  # noqa: ANN401
    """Build each method's stage factories from one base operator.

    Returns:
        Operator specification for ``method``.
    """

    def factory(scheme: str) -> Any:  # noqa: ANN401
        return make_stage_operator_factory(lambda _ctx: base, scheme=scheme)

    if method == "imex-trbdf2":
        return OperatorSpecs(tr=factory("trapezoidal"), bdf2=factory("implicit-euler"))
    scheme = "trapezoidal" if method == "imex-heun-tr" else "implicit-euler"
    return OperatorSpecs(default=factory(scheme))


def _imex_final(
    xp: Any,  # noqa: ANN401
    method: str,
    base: Any,  # noqa: ANN401
    schedule: AdaptiveStepSchedule | None = None,
    loop: str = "unroll",
) -> Any:  # noqa: ANN401
    core = ModelCore(2, 1, TIMES)
    core.set_initial_state(xp.asarray([[1.0], [0.5]], dtype=xp.float64))
    config = RunConfig(
        method=cast("Any", method),
        operators=_operators(method, base),
        adaptive=schedule is not None,
        replay_loop=cast("Any", loop),
    )

    def rhs(_time: Any, state: Any) -> Any:  # noqa: ANN401
        return -0.3 * state * state

    if schedule is None:
        CoreSolver(core).run(rhs, config=config)
    else:
        CoreSolver(core).replay_adaptive_schedule(rhs, schedule, config=config)
    return core.get_current_state()


@pytest.mark.parametrize("method", IMEX)
def test_jitted_imex_matches_eager_numpy(jax: Any, method: str) -> None:  # noqa: ANN401
    """A traced dense operator gives the NumPy solution and its derivative."""
    expected = _imex_final(np, method, OPERATOR)
    solve = jax.jit(lambda base: _imex_final(jax.numpy, method, base))
    np.testing.assert_allclose(solve(jax.numpy.asarray(OPERATOR)), expected, rtol=1e-13)

    def loss(factor: Any) -> Any:  # noqa: ANN401
        base = factor * jax.numpy.asarray(OPERATOR)
        return _imex_final(jax.numpy, method, base).sum()

    step = 1e-6
    difference = (
        _imex_final(np, method, (1.0 + step) * OPERATOR).sum()
        - _imex_final(np, method, (1.0 - step) * OPERATOR).sum()
    ) / (2.0 * step)
    assert float(jax.jit(jax.grad(loss))(1.0)) == pytest.approx(difference, rel=1e-7)


@pytest.mark.parametrize("method", IMEX)
@pytest.mark.parametrize("native", [False, True])
def test_scanned_imex_replay_accepts_traced_steps(
    jax: Any,  # noqa: ANN401
    method: str,
    native: bool,  # noqa: FBT001
) -> None:
    """Step sizes are scan inputs; NumPy and JAX base operators both work."""
    schedule = AdaptiveStepSchedule(
        output_times=tuple(TIMES), step_sizes=((0.1, 0.1), (0.3,), (0.2, 0.2, 0.1))
    )
    base = jax.numpy.asarray(OPERATOR) if native else OPERATOR
    expected = _imex_final(np, method, OPERATOR, schedule)
    actual = _imex_final(jax.numpy, method, base, schedule, "scan")
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_stage_factory_edge_inputs(jax: Any) -> None:  # noqa: ANN401
    """SciPy operators need concrete steps; host steps must be finite."""
    context = StageOperatorContext(t=0.0, y=np.ones((2, 1)))
    sparse = make_stage_operator_factory(lambda _ctx: csr_matrix(OPERATOR))
    left, right = sparse(0.1, 1.0, context)
    assert isinstance(left, csr_matrix)
    assert isinstance(right, csr_matrix)
    with pytest.raises(TypeError, match="concrete step size"):
        jax.jit(lambda dt: sparse(dt, 1.0, context)[0])(0.1)
    dense = make_stage_operator_factory(
        lambda _ctx: cast("Any", jax.numpy.asarray(OPERATOR))
    )
    with pytest.raises(ValueError, match="finite"):
        dense(float("inf"), 1.0, context)
    scalar = make_stage_operator_factory(lambda _ctx: cast("Any", np.float64(1.0)))
    with pytest.raises(TypeError, match="base_builder"):
        scalar(0.1, 1.0, context)


@pytest.mark.parametrize("backend", ["jax.numpy", "torch"])
def test_sparse_factory_reads_concrete_backend_steps(backend: str) -> None:
    """A concrete backend scalar gives the same CSR operators as a float."""
    xp = pytest.importorskip(backend)
    context = StageOperatorContext(t=0.0, y=np.ones((2, 1)))
    factory = make_stage_operator_factory(
        lambda _ctx: csr_matrix(OPERATOR), scheme="trapezoidal"
    )
    # A power of two is the same number in float32 and float64.
    actual = factory(cast("Any", xp.asarray(0.125)), 1.0, context)
    for native, host in zip(actual, factory(0.125, 1.0, context), strict=True):
        assert isinstance(native, csr_matrix)
        np.testing.assert_array_equal(native.toarray(), np.asarray(host.todense()))


def test_numpy_operator_keeps_a_float32_traced_solve(jax: Any) -> None:  # noqa: ANN401
    """A float64 NumPy operator is cast to the traced step's precision."""
    context = StageOperatorContext(t=0.0, y=np.ones((2, 1)))
    factory = make_stage_operator_factory(lambda _ctx: OPERATOR)
    left, right = jax.jit(lambda dt: factory(dt, 1.0, context))(
        jax.numpy.asarray(0.1, dtype="float32")
    )
    assert left.dtype == right.dtype == "float32"


REPLAY_METHODS = ("euler", "rk4", "dopri5", "trapezoidal", "ros2")


def _replay(jax: Any, method: str, rate: Any, steps: int) -> Any:  # noqa: ANN401
    core = ModelCore(1, 1, np.asarray([0.0, 0.5, 1.0]))
    core.set_initial_state(jax.numpy.asarray([[1.0]]))
    schedule = AdaptiveStepSchedule(
        output_times=(0.0, 0.5, 1.0),
        step_sizes=((0.5 / steps,) * steps, (0.25, 0.25)),
    )
    CoreSolver(core).replay_adaptive_schedule(
        lambda _t, y: rate * y,
        schedule,
        config=RunConfig(
            method=cast("Any", method),
            adaptive=True,
            jacobian=lambda _t, _y: rate * jax.numpy.ones((1, 1)),
            replay_loop="scan",
        ),
    )
    return core.state_array


@pytest.mark.parametrize("method", REPLAY_METHODS)
def test_jax_replay_scan_carries_only_output_rows(jax: Any, method: str) -> None:  # noqa: ANN401
    """No scan output grows with the recorded step count (#372)."""
    for steps in (32, 128):
        graph = jax.make_jaxpr(
            lambda rate, count=steps: _replay(jax, method, rate, count)
        )(-1.0).jaxpr
        (scan,) = [eq for eq in graph.eqns if eq.primitive.name == "scan"]
        shapes = [var.aval.shape for var in scan.outvars]
        assert scan.params["length"] == steps + 1
        assert all(steps + 1 not in shape for shape in shapes)
        assert (2, 1, 1) in shapes


@pytest.mark.parametrize("method", REPLAY_METHODS)
def test_replay_rows_match_the_stacked_scan(
    jax: Any,  # noqa: ANN401
    method: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Values are bitwise equal to stacking; gradients agree to roundoff."""

    def results() -> tuple[np.ndarray, float]:
        values = jax.jit(lambda rate: _replay(jax, method, rate, 7))(-1.3)
        gradient = jax.jit(
            jax.grad(lambda rate: (_replay(jax, method, rate, 7) ** 2).sum())
        )(-1.3)
        return np.asarray(values), float(gradient)

    rows = results()
    monkeypatch.setattr(
        loop_ops,
        "_LOOP_ADAPTERS",
        {"jax.numpy": LoopAdapter(scan=jax.lax.scan, checkpoint=jax.checkpoint)},
    )
    stacked = results()
    assert rows[0].tobytes() == stacked[0].tobytes()
    assert rows[1] == pytest.approx(stacked[1], rel=1e-13)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("method", ["trapezoidal", "bdf2"])
def test_fixed_implicit_steps_skip_the_unused_estimate(
    backend: str, method: str
) -> None:
    """Each fixed step evaluates one right-hand side and one Jacobian (#364)."""
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else backend)
    calls = {"rhs": 0, "jacobian": 0}

    def rhs(_time: float, state: Any) -> Any:  # noqa: ANN401
        calls["rhs"] += 1
        return -state

    def jacobian(_time: float, state: Any) -> Any:  # noqa: ANN401
        calls["jacobian"] += 1
        return -xp.ones((1, 1), dtype=state.dtype)

    core = ModelCore(1, 1, np.linspace(0.0, 1.0, 11))
    core.set_initial_state(xp.asarray([[1.0]]))
    CoreSolver(core).run(
        rhs, config=RunConfig(method=cast("Any", method), jacobian=jacobian)
    )
    assert calls == {"rhs": 10, "jacobian": 10}
    # The linear problem has a closed-form one-step map for each method.
    history = [1.0, 1.0 / 1.1]
    for _ in range(9):
        history.append((2.0 * history[-1] - 0.5 * history[-2]) / 1.6)
    expected = (0.95 / 1.05) ** 10 if method == "trapezoidal" else history[-1]
    assert float(core.get_current_state()[0, 0]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("loop", ["unroll", "scan"])
def test_trapezoidal_replay_skips_the_unused_estimate(
    loop: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each replayed step evaluates one right-hand side and one Jacobian."""

    def scan(body: Any, carry: Any, inputs: Any) -> tuple[Any, None]:  # noqa: ANN401
        for item in zip(*inputs, strict=True):
            carry, _ = body(carry, item)
        return carry, None

    def update(buffer: Any, index: Any, value: Any) -> Any:  # noqa: ANN401
        result = buffer.copy()
        result[int(index)] = value
        return result

    monkeypatch.setattr(
        loop_ops,
        "_LOOP_ADAPTERS",
        {array_namespace(np.ones(1)).__name__: LoopAdapter(scan=scan, update=update)},
    )
    calls = {"rhs": 0, "jacobian": 0}

    def rhs(_time: float, state: Any) -> Any:  # noqa: ANN401
        calls["rhs"] += 1
        return -state

    def jacobian(_time: float, _state: Any) -> Any:  # noqa: ANN401
        calls["jacobian"] += 1
        return -np.ones((1, 1))

    core = ModelCore(1, 1, np.asarray([0.0, 0.5, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    CoreSolver(core).replay_adaptive_schedule(
        rhs,
        AdaptiveStepSchedule(
            output_times=(0.0, 0.5, 1.0), step_sizes=((0.25, 0.25), (0.5,))
        ),
        config=RunConfig(
            method="trapezoidal",
            adaptive=True,
            jacobian=jacobian,
            replay_loop=cast("Any", loop),
        ),
    )
    assert calls == {"rhs": 3, "jacobian": 3}


def test_adaptive_trapezoidal_still_estimates_its_error() -> None:
    """Skipping applies to fixed steps and replay, not live error control."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    solver.run(
        lambda _t, y: cast("Any", -10.0 * cast("Any", y)),
        config=RunConfig(
            method="trapezoidal",
            adaptive=True,
            adaptive_cfg=AdaptiveConfig(rtol=1e-4, atol=1e-6, dt_init=1.0),
            jacobian=lambda _t, _y: np.asarray([[-10.0]]),
        ),
    )
    schedule = solver.last_adaptive_schedule
    assert schedule is not None
    assert schedule.rejected_attempts is not None
    assert schedule.rejected_attempts[0] > 0


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("method", ["implicit-euler", "imex-euler", "imex-trbdf2"])
def test_doubled_steps_skip_the_unused_full_step(  # noqa: PLR0914
    backend: str,
    method: str,
    *,
    replay: bool,
    jax: Any,  # noqa: ANN401
) -> None:
    """Fixed and replayed steps take two half steps and no full step (#364)."""
    xp = jax.numpy if backend == "jax" else np
    step_sizes: list[float] = []
    calls = {"rhs": 0, "jacobian": 0}

    def rhs(_time: float, state: Any) -> Any:  # noqa: ANN401
        calls["rhs"] += 1
        return -state if method == "implicit-euler" else 0.0 * state

    def base(context: StageOperatorContext) -> Any:  # noqa: ANN401
        del context
        return xp.asarray([[-1.0]])

    def factory(scheme: str) -> Any:  # noqa: ANN401
        build = make_stage_operator_factory(base, scheme=scheme)

        def recorded(dt: float, scale: float, context: StageOperatorContext) -> Any:  # noqa: ANN401
            step_sizes.append(float(dt))
            return build(dt, scale, context)

        return recorded

    def jacobian(_time: float, _state: Any) -> Any:  # noqa: ANN401
        calls["jacobian"] += 1
        return xp.asarray([[-1.0]])

    operators = (
        OperatorSpecs(tr=factory("trapezoidal"), bdf2=factory("implicit-euler"))
        if method == "imex-trbdf2"
        else OperatorSpecs(default=factory("implicit-euler"))
    )
    settings: dict[str, Any] = (
        {"jacobian": jacobian}
        if method == "implicit-euler"
        else {"operators": operators}
    )
    times = np.asarray([0.0, 0.5, 1.0])
    core = ModelCore(1, 1, times)
    core.set_initial_state(xp.asarray([[1.0]]))
    solver = CoreSolver(core, operator_axis="state")
    config = RunConfig(method=cast("Any", method), adaptive=replay, **settings)
    if replay:
        schedule = AdaptiveStepSchedule(
            output_times=(0.0, 0.5, 1.0), step_sizes=((0.5,), (0.5,))
        )
        solver.replay_adaptive_schedule(rhs, schedule, config=config)
    else:
        solver.run(rhs, config=config)

    stages = 2 if method == "imex-trbdf2" else 1
    if method == "implicit-euler":
        assert calls == {"rhs": 4, "jacobian": 4}
    else:
        assert calls["rhs"] == (12 if method == "imex-trbdf2" else 4)
        assert len(step_sizes) == 4 * stages
        assert max(step_sizes) == pytest.approx(0.25)
    # Closed-form one-step maps for y' = -y over four steps of size h = 1/4.
    h, gamma = 0.25, 2.0 - np.sqrt(2.0)
    middle = (1.0 - gamma * h / 2.0) / (1.0 + gamma * h / 2.0)
    trbdf2 = (middle / (gamma * (2.0 - gamma))) - (
        (1.0 - gamma) ** 2 / (gamma * (2.0 - gamma))
    )
    trbdf2 /= 1.0 + (1.0 - gamma) / (2.0 - gamma) * h
    factor = trbdf2 if method == "imex-trbdf2" else 1.0 / (1.0 + h)
    assert float(core.get_current_state()[0, 0]) == pytest.approx(factor**4, rel=1e-12)


@pytest.mark.parametrize("method", ["implicit-euler", "imex-euler"])
def test_fixed_step_ignores_a_singular_full_step(method: str) -> None:
    """Only ``I - h A`` is singular for y' = y with h = 1; half steps give 4."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    base = np.asarray([[1.0]])
    implicit: dict[str, Any] = (
        {"jacobian": lambda _t, _y: base}
        if method == "implicit-euler"
        else {"operators": _operators(method, base)}
    )
    CoreSolver(core, operator_axis="state").run(
        lambda _t, y: (1.0 if method == "implicit-euler" else 0.0) * y,
        config=RunConfig(method=cast("Any", method), **implicit),
    )
    assert float(core.get_current_state()[0, 0]) == pytest.approx(4.0)


@pytest.mark.parametrize("method", ["implicit-euler", "imex-euler", "imex-trbdf2"])
def test_doubled_steps_still_control_live_adaptive_error(method: str) -> None:
    """Live control keeps the full-step comparison and rejects a large step."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core, operator_axis="state")
    base = np.asarray([[-10.0]])
    implicit: dict[str, Any] = (
        {"jacobian": lambda _t, _y: base}
        if method == "implicit-euler"
        else {"operators": _operators(method, base)}
    )

    def rhs(_time: float, state: Any) -> Any:  # noqa: ANN401
        return (-10.0 if method == "implicit-euler" else 0.0) * state

    solver.run(
        rhs,
        config=RunConfig(
            method=cast("Any", method),
            adaptive=True,
            adaptive_cfg=AdaptiveConfig(rtol=1e-4, atol=1e-6, dt_init=1.0),
            **implicit,
        ),
    )
    schedule = solver.last_adaptive_schedule
    assert schedule is not None
    assert schedule.rejected_attempts is not None
    assert schedule.rejected_attempts[0] > 0
