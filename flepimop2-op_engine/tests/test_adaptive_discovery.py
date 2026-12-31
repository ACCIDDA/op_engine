# flepimop2-op_engine: Operator-Partitioned Engine Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Compiled JAX discovery follows the core solver's step-size control."""

from __future__ import annotations

from dataclasses import fields, make_dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from op_engine import CoreSolver, ModelCore, core_solver
from op_engine.core_solver import AdaptiveConfig, DtControllerConfig, RunConfig
from op_engine.model_core import ModelCoreOptions

from flepimop2.engine import op_engine as provider
from flepimop2.engine.op_engine.config import SolverMethod

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

pytestmark = pytest.mark.skipif(
    not hasattr(core_solver, "initial_step_size"),
    reason="installed core restarts step control in every output interval",
)

METHODS = [
    SolverMethod.EULER,
    SolverMethod.HEUN,
    SolverMethod.RK4,
    SolverMethod.DOPRI5,
]


@pytest.fixture
def jnp() -> Iterator[Any]:
    """Yield ``jax.numpy`` with float64 enabled.

    Yields:
        The JAX array namespace.
    """
    jax = pytest.importorskip("jax")
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)  # noqa: FBT003
    yield jax.numpy
    jax.config.update("jax_enable_x64", previous)


def _solver(initial: Any, times: np.ndarray) -> CoreSolver:  # noqa: ANN401
    core = ModelCore(2, 1, times, options=ModelCoreOptions(dtype=initial.dtype))
    core.set_initial_state(initial)
    return CoreSolver(core)


def _discover(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    rhs: Callable[[Any, Any], Any],
    times: np.ndarray,
    config: RunConfig,
) -> core_solver.AdaptiveStepSchedule:
    return provider._run_jax_adaptive_explicit_discovery(  # noqa: SLF001
        _solver(jnp.asarray([[1.0], [0.5]]), times),
        rhs,
        method=method,
        times=times,
        config=config,
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dt_init", [None, 0.4])
@pytest.mark.parametrize("breakpoints", [(), (0.35,)])
def test_compiled_and_host_controllers_accept_the_same_mesh(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    dt_init: float | None,
    breakpoints: tuple[float, ...],
) -> None:
    """Both controllers start, carry and clamp steps identically."""
    times = np.asarray([0.0, 0.3, 0.301, 1.0])
    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-4, atol=1e-7, dt_init=dt_init),
        forcing_breakpoints=breakpoints,
    )

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        return -3.0 * state * (1.0 + time)

    host = _solver(np.asarray([[1.0], [0.5]]), times)
    host.run(rhs, config=config)
    expected = host.last_adaptive_schedule
    assert expected is not None

    found = _discover(jnp, method, rhs, times, config)

    for actual_steps, host_steps in zip(
        found.step_sizes, expected.step_sizes, strict=True
    ):
        np.testing.assert_allclose(actual_steps, host_steps, rtol=1e-6)


def test_compiled_discovery_reports_non_finite_steps(jnp: Any) -> None:  # noqa: ANN401
    """The compiled controller raises the core error with its location."""

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        factor = jnp.where(time > 0.5, jnp.asarray([[1.0], [jnp.nan]]), 1.0)
        return -state * factor

    times = np.asarray([0.0, 0.25, 1.0])
    config = RunConfig(method="heun", adaptive=True, adaptive_cfg=AdaptiveConfig())
    with pytest.raises(core_solver.NonFiniteStepError) as caught:
        _discover(jnp, SolverMethod.HEUN, rhs, times, config)
    assert caught.value.components == (1,)
    assert caught.value.time == pytest.approx(0.5, abs=1e-4)

    with pytest.raises(core_solver.NonFiniteStepError) as start:
        _discover(
            jnp, SolverMethod.HEUN, lambda _t, state: state * jnp.nan, times, config
        )
    assert start.value.time == 0.0
    assert start.value.components == (0, 1)


def test_compiled_discovery_keeps_tolerance_errors(jnp: Any) -> None:  # noqa: ANN401
    """Finite step exhaustion is not reported as a non-finite step."""
    times = np.asarray([0.0, 1.0])
    for adaptive, controller, message in (
        (AdaptiveConfig(max_steps=2), DtControllerConfig(), "max_steps"),
        (AdaptiveConfig(dt_init=1.0, max_reject=1), DtControllerConfig(), "max_reject"),
        (AdaptiveConfig(dt_init=1.0), DtControllerConfig(dt_min=0.9), "dt_min"),
    ):
        config = RunConfig(
            method="heun",
            adaptive=True,
            adaptive_cfg=adaptive,
            dt_controller=controller,
        )
        with pytest.raises(RuntimeError, match=message) as caught:
            _discover(
                jnp, SolverMethod.HEUN, lambda _t, state: -20.0 * state, times, config
            )
        assert not isinstance(caught.value, core_solver.NonFiniteStepError)


def _first_step(
    jnp: Any,  # noqa: ANN401
    rhs: Callable[[Any, Any], Any],
    reduction: Any = "rms",  # noqa: ANN401
    initial: Any = ((1.0,), (0.5,)),  # noqa: ANN401
    **options: Any,  # noqa: ANN401
) -> float:
    """Return the compiled controller's starting step on ``[0, 1]``."""
    config = RunConfig(
        method="dopri5",
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-4, atol=1e-7),
        **options,
    )
    return float(
        provider._jax_first_proposal(  # noqa: SLF001
            rhs,
            method=SolverMethod.DOPRI5,
            start=0.0,
            end=min((1.0, *config.forcing_breakpoints)),
            state=jnp.asarray(initial),
            config=config,
            error_reduction=reduction,
        )
    )


def test_starting_probe_stays_on_the_incoming_side_of_a_jump(jnp: Any) -> None:  # noqa: ANN401
    """A probe as long as the first segment does not see the later forcing."""

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        return -state * jnp.where(time >= 0.1, 200.0, 1e-4)

    assert _first_step(jnp, rhs, forcing_breakpoints=(0.1,)) == pytest.approx(0.1)


def test_starting_step_uses_the_error_reduction_and_limits(jnp: Any) -> None:  # noqa: ANN401
    """Independent blocks use the largest component; ``dt_min`` still applies."""

    def rhs(_time: Any, state: Any) -> Any:  # noqa: ANN401
        return state * jnp.asarray([[-20.0], [0.0]])

    rms, largest = (_first_step(jnp, rhs, name) for name in ("rms", "max"))
    assert largest < 0.95 * rms
    limits = DtControllerConfig(dt_min=0.5)
    assert _first_step(jnp, rhs, dt_controller=limits) == pytest.approx(0.5)


def test_non_finite_start_fails_on_the_first_attempt(jnp: Any) -> None:  # noqa: ANN401
    """No shorter step is tried when the first derivative is already non-finite."""
    config = RunConfig(
        method="heun", adaptive=True, adaptive_cfg=AdaptiveConfig(dt_init=0.4)
    )
    with pytest.raises(core_solver.NonFiniteStepError) as caught:
        _discover(
            jnp,
            SolverMethod.HEUN,
            lambda _t, state: state * jnp.nan,
            np.asarray([0.0, 1.0]),
            config,
        )
    assert caught.value.step_size == pytest.approx(0.4)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_compiled_discovery_refuses_sub_clock_steps(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    dtype: str,
    fraction: float,
) -> None:
    """A rounded clock increment cannot silently exceed the integrated duration."""
    numeric = getattr(np, dtype)
    start = numeric(1.0)
    target = np.nextafter(start, numeric(np.inf))
    width = float(target - start)
    times = np.asarray([start, target], dtype=np.float64)
    solver = _solver(jnp.zeros((2, 1), dtype=getattr(jnp, dtype)), times)
    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(dt_init=fraction * width, max_steps=10),
    )
    with pytest.raises(RuntimeError, match="cannot advance") as caught:
        provider._run_jax_adaptive_explicit_discovery(  # noqa: SLF001
            solver,
            lambda _t, state: jnp.full_like(state, 1.0 / width),
            method=method,
            times=times,
            config=config,
        )
    assert not isinstance(caught.value, core_solver.NonFiniteStepError)
    np.testing.assert_array_equal(solver.core.get_current_state(), 0.0)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("start_value", [-1.0, 1.0])
@pytest.mark.parametrize("fraction", [1.0, 1.75])
def test_compiled_clock_and_integrated_mesh_agree(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    dtype: str,
    start_value: float,
    fraction: float,
) -> None:
    """One-ULP steps and downward-rounded proposals have the analytic endpoint."""
    numeric = getattr(np, dtype)
    start = numeric(start_value)
    middle = np.nextafter(start, numeric(np.inf))
    target = np.nextafter(middle, numeric(np.inf))
    width = float(middle - start)
    times = np.asarray([start, target], dtype=np.float64)
    solver = _solver(jnp.zeros((2, 1), dtype=getattr(jnp, dtype)), times)
    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(dt_init=fraction * width, max_steps=10),
    )
    schedule = provider._run_jax_adaptive_explicit_discovery(  # noqa: SLF001
        solver,
        lambda _t, state: jnp.full_like(state, 1.0 / width),
        method=method,
        times=times,
        config=config,
    )
    np.testing.assert_allclose(solver.core.get_current_state(), 2.0, rtol=1e-6)
    assert schedule.step_sizes == ((width, width),)


@pytest.mark.parametrize("method", [SolverMethod.HEUN, SolverMethod.DOPRI5])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_compiled_non_finite_retry_below_clock_retains_named_error(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    dtype: str,
) -> None:
    """A known non-finite step cannot be repaired by a sub-clock retry."""
    numeric = getattr(np, dtype)
    start = numeric(1.0)
    target = np.nextafter(start, numeric(np.inf))
    width = float(target - start)
    times = np.asarray([start, target], dtype=np.float64)
    solver = _solver(jnp.zeros((2, 1), dtype=getattr(jnp, dtype)), times)
    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(dt_init=width, max_steps=10),
        dt_controller=DtControllerConfig(fac_min=0.75),
    )
    with pytest.raises(core_solver.NonFiniteStepError):
        provider._run_jax_adaptive_explicit_discovery(  # noqa: SLF001
            solver,
            lambda t, state: jnp.where(t > start, jnp.nan, jnp.ones_like(state)),
            method=method,
            times=times,
            config=config,
        )


@pytest.fixture
def work_metadata() -> None:
    """Require new metadata only when testing a core that supplies its field."""
    if "rhs_evaluations" not in {
        item.name for item in fields(core_solver.AdaptiveStepSchedule)
    }:
        pytest.skip("historical installed core predates RHS work metadata")


@pytest.mark.usefixtures("work_metadata")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("breakpoints", [(), (0.125,), (10.0,)])
def test_compiled_rhs_work_matches_executed_stage_callbacks(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    breakpoints: tuple[float, ...],
) -> None:
    """Device counts match logical executions, including cold/warm forced segments."""
    import jax  # noqa: PLC0415

    seen: list[float] = []

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(lambda value: seen.append(float(value)), time, ordered=True)
        return jnp.ones_like(state)

    times = np.asarray([0.0, 0.25, 0.5])
    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=0.0, atol=1e-8, dt_init=0.25),
        dt_controller=DtControllerConfig(dt_max=0.25),
        forcing_breakpoints=breakpoints,
    )
    expected = (
        (
            (4, 2)
            if method in {SolverMethod.EULER, SolverMethod.HEUN}
            else (22, 11)
            if method is SolverMethod.RK4
            else (14, 7)
        )
        if breakpoints == (0.125,)
        else (
            (2, 2)
            if method in {SolverMethod.EULER, SolverMethod.HEUN}
            else (11, 11)
            if method is SolverMethod.RK4
            else (7, 7)
            if breakpoints
            else (7, 6)
        )
    )
    for _ in range(2):
        seen.clear()
        schedule = _discover(jnp, method, rhs, times, config)
        jax.effects_barrier()
        assert schedule.rhs_evaluations == expected
        assert schedule.rejected_attempts == (0, 0)
        assert len(seen) == sum(expected)


@pytest.mark.usefixtures("work_metadata")
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dt_init", [None, 1.0])
def test_compiled_work_includes_probes_and_rejected_attempts(
    jnp: Any,  # noqa: ANN401
    method: SolverMethod,
    dt_init: float | None,
) -> None:
    """Executed callback effects retain retries and startup work."""
    import jax  # noqa: PLC0415

    seen: list[float] = []

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(lambda value: seen.append(float(value)), time, ordered=True)
        return -2.0 * state

    config = RunConfig(
        method=cast("Any", method.value),
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-3, atol=1e-5, dt_init=dt_init),
    )
    schedule = _discover(jnp, method, rhs, np.asarray([0.0, 1.0, 2.0]), config)
    jax.effects_barrier()
    assert schedule.attempted_steps is not None
    assert schedule.rejected_attempts is not None
    assert schedule.rhs_evaluations is not None
    attempts = sum(schedule.attempted_steps)
    accepted = sum(map(len, schedule.step_sizes))
    extra = 2 if dt_init is None else 0
    expected = (
        6 * attempts + 1
        if method is SolverMethod.DOPRI5
        else 10 * attempts + accepted
        if method is SolverMethod.RK4
        else attempts + accepted
    ) + extra
    assert sum(schedule.rhs_evaluations) == len(seen) == expected
    if dt_init is not None:
        assert sum(schedule.rejected_attempts) > 0


@pytest.mark.usefixtures("work_metadata")
def test_lowering_does_not_execute_rhs_callbacks(jnp: Any) -> None:  # noqa: ANN401
    """Compiling the controller has no measured runtime stage effects."""
    import jax  # noqa: PLC0415

    seen: list[int] = []
    state = jnp.asarray([[1.0], [0.5]])
    solver = _solver(state, np.asarray([0.0, 0.25]))

    def rhs(time: Any, value: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(lambda _time: seen.append(1), time, ordered=True)
        return jnp.ones_like(value)

    config = RunConfig(
        method="dopri5", adaptive=True, adaptive_cfg=AdaptiveConfig(dt_init=0.25)
    )
    function = jax.jit(
        lambda value: provider._jax_discovery_interval(  # noqa: SLF001
            solver,
            rhs,
            method=SolverMethod.DOPRI5,
            start=jnp.asarray(0.0),
            target=jnp.asarray(0.25),
            initial_state=value,
            first_stage=jnp.zeros_like(value),
            has_first_stage=jnp.zeros((), dtype=jnp.bool),
            proposal=jnp.asarray(0.25),
            config=config,
            error_reduction="rms",
        )
    )
    compiled = function.lower(state).compile()
    jax.effects_barrier()
    assert seen == []
    result = compiled(state)
    jax.effects_barrier()
    assert int(np.asarray(result.rhs_evaluations)) == len(seen) == 7


def test_counter_overflow_refused_before_compilation(
    jnp: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hostile attempt budget fails before JIT or allocating its step buffer."""
    import jax  # noqa: PLC0415

    def refuse(*_args: object, **_kwargs: object) -> None:
        msg = "overflow refusal must precede compilation"
        raise AssertionError(msg)

    monkeypatch.setattr(jax, "jit", refuse)
    config = RunConfig(
        method="rk4", adaptive=True, adaptive_cfg=AdaptiveConfig(max_steps=2**30)
    )
    with pytest.raises(ValueError, match="overflow int32"):
        _discover(
            jnp, SolverMethod.RK4, lambda _t, y: -y, np.asarray([0.0, 1.0]), config
        )


@pytest.mark.parametrize("count_field", [None, "rejected_attempts", "rhs_evaluations"])
def test_discovery_preserves_historical_schedule_constructor(
    jnp: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
    count_field: str | None,
) -> None:
    """Old cores receive only independently supported trailing count fields."""
    layout: list[tuple[str, type]] = [("output_times", tuple), ("step_sizes", tuple)]
    if count_field is not None:
        layout.append((count_field, tuple))
    legacy = make_dataclass("LegacySchedule", layout)
    monkeypatch.setattr(provider, "AdaptiveStepSchedule", legacy)
    config = RunConfig(
        method="heun", adaptive=True, adaptive_cfg=AdaptiveConfig(dt_init=0.25)
    )
    schedule = _discover(
        jnp,
        SolverMethod.HEUN,
        lambda _t, y: jnp.ones_like(y),
        np.asarray([0.0, 0.25]),
        config,
    )
    assert schedule.step_sizes == ((0.25,),)
    for name, expected in (("rejected_attempts", (0,)), ("rhs_evaluations", (2,))):
        if name == count_field:
            assert getattr(schedule, name) == expected
        else:
            assert not hasattr(schedule, name)


@pytest.mark.usefixtures("work_metadata")
@pytest.mark.parametrize("unavailable", ["absent", "none"])
def test_no_startup_probe_count_without_core_estimator(
    jnp: Any,  # noqa: ANN401
    monkeypatch: pytest.MonkeyPatch,
    unavailable: str,
) -> None:
    """Historical first-step fallback does not counterfeit unexecuted probes."""
    import jax  # noqa: PLC0415

    seen: list[int] = []

    def rhs(time: Any, state: Any) -> Any:  # noqa: ANN401
        jax.debug.callback(lambda _time: seen.append(1), time, ordered=True)
        return jnp.ones_like(state)

    if unavailable == "absent":
        monkeypatch.delattr(core_solver, "initial_step_size")
    else:
        monkeypatch.setattr(core_solver, "initial_step_size", None)
    config = RunConfig(method="heun", adaptive=True)
    schedule = _discover(
        jnp, SolverMethod.HEUN, rhs, np.asarray([0.0, 0.25, 0.5]), config
    )
    jax.effects_barrier()
    assert schedule.rhs_evaluations == (2, 2)
    assert len(seen) == 4


@pytest.mark.usefixtures("work_metadata")
def test_zero_interval_discovery_has_no_work(jnp: Any) -> None:  # noqa: ANN401
    """A single requested state has empty recorded work and never calls the RHS."""

    def refuse(_time: Any, _state: Any) -> Any:  # noqa: ANN401
        msg = "no-interval discovery must not call the RHS"
        raise AssertionError(msg)

    schedule = _discover(
        jnp,
        SolverMethod.RK4,
        refuse,
        np.asarray([0.0]),
        RunConfig(method="rk4", adaptive=True),
    )
    assert schedule.rhs_evaluations == ()
    assert schedule.rejected_attempts == ()
