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

"""Unit tests for flepimop2.engine.op_engine."""

from __future__ import annotations

import functools
import math
import subprocess  # noqa: S404
import sys
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from flepimop2.axis import ResolvedShape
from flepimop2.parameter.abc import ModelStateSpecification, ParameterValue
from flepimop2.system.abc import SystemABC
from flepimop2.typing import StateChangeEnum
from op_engine import DenseNewtonSolver, NewtonConfig
from op_engine.core_solver import AdaptiveStepSchedule, RunConfig
from typing_extensions import override

from flepimop2.engine.op_engine import (
    AdaptiveReplayMode,
    AdaptiveSchedule,
    AdaptiveScheduleAccuracyError,
    OpEngineEngineConfig,
    OpEngineFlepimop2Engine,
    PreparedExecution,
    ReplayCheckpoint,
    SolverMethod,
    _validate_state_tree,  # noqa: PLC2701 - focused internal regression
)

if TYPE_CHECKING:
    from flepimop2.typing import IdentifierString, SystemProtocol
    from op_engine import Array

# -----------------------------------------------------------------------------
# Test helpers
# -----------------------------------------------------------------------------


class _GoodStepper:
    """Simple stepper returning dy/dt = y."""

    def __call__(
        self,
        time: np.float64,
        state: np.ndarray,
        **params: object,
    ) -> np.ndarray:
        _ = time
        _ = params
        return state


class _GoodSystem(SystemABC, module="test_good"):
    """SystemABC implementation exposing a valid stepper via bind()."""

    state_change: StateChangeEnum = StateChangeEnum.FLOW

    def __init__(self) -> None:
        super().__init__()
        self._stepper: SystemProtocol = _GoodStepper()
        self.options = {
            "operators": {
                "default": (np.eye(1, dtype=np.float64), np.eye(1, dtype=np.float64))
            }
        }

    def _bind_impl(
        self, params: dict[IdentifierString, Any] | None = None
    ) -> SystemProtocol:
        return functools.partial(self._stepper, **(params or {}))


class _DeltaSystem(_GoodSystem, module="test_delta"):
    """SystemABC implementation with incompatible state_change."""

    state_change: StateChangeEnum = StateChangeEnum.DELTA


class _RateSystem(SystemABC, module="test_rate"):
    """Elementwise exponential system accepting a dynamic rate parameter."""

    state_change: StateChangeEnum = StateChangeEnum.FLOW

    @override
    def _bind_impl(
        self,
        params: dict[IdentifierString, Any] | None = None,
    ) -> SystemProtocol:
        bound = params or {}

        def step(
            _time: object,
            state: Array,
            **dynamic: object,
        ) -> Array:
            rate = dynamic.get("rate", bound.get("rate"))
            if rate is None:
                msg = "rate is required"
                raise ValueError(msg)
            xp = cast("Any", state.__array_namespace__())
            return cast("Array", xp.multiply(state, rate))

        return cast("SystemProtocol", step)


def _initial_state(
    *values: float,
) -> tuple[dict[str, ParameterValue], ModelStateSpecification]:
    """Build scalar state entries and their declared ordering.

    Returns:
        Parameter values and their model-state specification.
    """
    names = tuple(f"x{idx}" for idx in range(len(values)))
    entries = {
        name: ParameterValue(np.asarray(value), ResolvedShape())
        for name, value in zip(names, values, strict=True)
    }
    return entries, ModelStateSpecification(parameter_names=names)


def _identity_rhs_jacobian(_time: float, state: Array) -> Array:
    """Return a full flattened identity Jacobian in the state namespace."""
    xp = cast("Any", state.__array_namespace__())
    return cast("Array", xp.eye(math.prod(state.shape), dtype=state.dtype))


# -----------------------------------------------------------------------------
# Engine construction
# -----------------------------------------------------------------------------


def test_public_engine_wrapper_defines_module() -> None:
    """Public engine wrapper satisfies flepimop2's concrete module contract."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)

    assert isinstance(engine, OpEngineFlepimop2Engine)
    assert engine.module == "flepimop2.engine.op_engine"


def test_structured_rhs_mapping_order_is_not_semantic() -> None:
    """Structured state is validated by key identity and returned canonically."""
    reference = {"first": np.zeros(2), "second": np.ones(2)}
    result = {"second": np.full(2, 2.0), "first": np.full(2, 3.0)}

    checked = _validate_state_tree(result, reference, source="test stepper")

    assert tuple(checked) == ("first", "second")
    np.testing.assert_array_equal(checked["first"], result["first"])
    np.testing.assert_array_equal(checked["second"], result["second"])


# -----------------------------------------------------------------------------
# Engine run behavior
# -----------------------------------------------------------------------------


def test_engine_run_basic_shape_and_dtype() -> None:
    """Engine returns correctly shaped float64 output array."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    system = _GoodSystem()

    times = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0, 2.0)

    out = engine.run(system, times, initial_state, {}, model_state=model_state)

    assert out.shape == (3, 3)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out[:, 0], times)


def test_engine_run_identity_rhs_behavior() -> None:
    """
    With dy/dt = y, state values should grow monotonically.

    This test validates wiring correctness, not numerical accuracy.
    """
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    system = _GoodSystem()

    times = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)

    out = engine.run(system, times, initial_state, {}, model_state=model_state)

    state_values = out[:, 1]
    assert state_values[1] >= state_values[0]
    assert state_values[2] >= state_values[1]


@pytest.mark.parametrize("method", [SolverMethod.RK4, SolverMethod.DOPRI5])
def test_jax_fixed_explicit_trajectory_is_one_differentiable_scan(
    method: SolverMethod,
) -> None:
    """Long JAX trajectories stay compact and differentiable."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=method, fixed_max_step=0.00075),
    )
    system = _GoodSystem()
    times = np.linspace(0.0, 1.0, 1001, dtype=np.float64)
    _initial, model_state = _initial_state(1.0)

    def solve(initial: object) -> object:
        result = engine.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
        )
        return result[-1, 1]

    initial = jnp.asarray(1.0, dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(solve)(initial)
    scan_equations = [
        equation for equation in jaxpr.jaxpr.eqns if equation.primitive.name == "scan"
    ]
    assert len(scan_equations) == 1

    value, derivative = jax.jit(jax.value_and_grad(solve))(initial)
    assert value == pytest.approx(np.e, rel=2e-5)
    assert derivative == pytest.approx(np.e, rel=2e-5)


def test_fixed_dopri_scan_carries_only_requested_outputs() -> None:
    """Hidden DOPRI5 states are carry-only rather than scan outputs."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            fixed_max_step=0.03,
        ),
    )
    system = _GoodSystem()
    times = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    model_state = ModelStateSpecification(parameter_names=("x0",))

    def solve(initial: object) -> object:
        return engine.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
        )

    jaxpr = jax.make_jaxpr(solve)(jnp.asarray(1.0, dtype=jnp.float32))
    scan_equations = [
        equation for equation in jaxpr.jaxpr.eqns if equation.primitive.name == "scan"
    ]
    assert len(scan_equations) == 1
    scan = scan_equations[0]
    output_shapes = tuple(variable.aval.shape for variable in scan.outvars)

    assert scan.params["length"] == 40
    assert len(scan.outvars) == 3
    assert (10, 1, 1) in output_shapes
    assert (40, 1, 1) not in output_shapes


@pytest.mark.parametrize(
    "checkpoint",
    [ReplayCheckpoint.STEP, ReplayCheckpoint.CHUNK],
)
def test_fixed_dopri_checkpoint_policies_preserve_gradients(
    checkpoint: ReplayCheckpoint,
) -> None:
    """Fixed step/chunk rematerialization preserves values and gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            fixed_max_step=0.03,
            fixed_checkpoint=checkpoint,
            checkpoint_chunk_size=7,
        ),
    )
    system = _GoodSystem()
    times = np.linspace(0.0, 1.0, 11, dtype=np.float64)
    model_state = ModelStateSpecification(parameter_names=("x0",))

    def solve(initial: Array) -> Array:
        trajectory = engine.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
        )
        return cast("Array", trajectory[-1, 1])

    initial = jnp.asarray(1.0, dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(solve)(initial)
    value, gradient = jax.jit(jax.value_and_grad(solve))(initial)
    scan_equations = [
        equation for equation in jaxpr.jaxpr.eqns if equation.primitive.name == "scan"
    ]

    assert len(scan_equations) == 1
    assert "remat" in str(jaxpr)
    assert scan_equations[0].params["length"] == (
        40 if checkpoint is ReplayCheckpoint.STEP else math.ceil(40 / 7)
    )
    assert value == pytest.approx(np.e, rel=2e-5)
    assert gradient == pytest.approx(float(value), rel=2e-5)


def test_adaptive_schedule_discovery_and_replay_are_explicit() -> None:
    """Provider discovery returns a reusable artifact and matching replay."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            rtol=1e-5,
            atol=1e-8,
        ),
    )
    system = _GoodSystem()
    times = np.asarray([0.0, 0.3, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)

    discovered = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    )

    assert isinstance(discovered.schedule, AdaptiveSchedule)
    assert discovered.schedule.method is SolverMethod.HEUN
    assert discovered.schedule.step_schedule.output_times == tuple(times)
    assert discovered.diagnostics is None
    assert discovered.require_converged() is discovered
    assert engine.last_adaptive_schedule is discovered.schedule

    replayed = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
        schedule=discovered.schedule,
    )
    ordinary_replay = engine.run(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
        adaptive_schedule=discovered.schedule,
    )

    assert replayed.schedule is discovered.schedule
    assert engine.last_adaptive_schedule is discovered.schedule
    np.testing.assert_allclose(replayed.trajectory, discovered.trajectory)
    np.testing.assert_allclose(ordinary_replay, discovered.trajectory)


@pytest.mark.skipif(
    "rejected_attempts" not in AdaptiveStepSchedule.__dataclass_fields__,
    reason="installed core predates rejected-attempt counts (#356)",
)
@pytest.mark.parametrize("field_name", ["rejected_attempts", "rhs_evaluations"])
def test_discovery_counts_do_not_split_prepared_replay_cache(field_name: str) -> None:
    """Descriptive discovery counts are outside the prepared structural key."""
    if field_name not in AdaptiveStepSchedule.__dataclass_fields__:
        pytest.skip(f"installed core predates {field_name}")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            rtol=1e-5,
            atol=1e-8,
        ),
    )
    system = _GoodSystem()
    times = np.asarray([0.0, 0.3, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    schedule = engine.run_adaptive(
        system, times, initial_state, {}, model_state=model_state
    ).schedule
    assert getattr(schedule.step_schedule, field_name) is not None
    variants = [
        replace(
            schedule,
            step_schedule=replace(schedule.step_schedule, **{field_name: counts}),
        )
        for counts in (None, (7, 3))
    ]

    prepared = [
        engine.prepare(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=candidate,
        )
        for candidate in (schedule, *variants)
    ]

    assert prepared[1] is prepared[0]
    assert prepared[2] is prepared[0]
    assert engine.prepared_cache_size == 1


@pytest.mark.parametrize(
    "method",
    [
        SolverMethod.EULER,
        SolverMethod.HEUN,
        SolverMethod.RK4,
        SolverMethod.DOPRI5,
    ],
)
def test_compiled_jax_discovery_replays_each_explicit_method(
    method: SolverMethod,
) -> None:
    """Every explicit controller branch discovers and validates one JAX mesh."""
    jnp = pytest.importorskip("jax.numpy")
    system = _GoodSystem()
    times = np.asarray([0.0, 0.4, 1.0], dtype=np.float64)
    initial_state = {
        "x0": ParameterValue(jnp.asarray(1.0, dtype=jnp.float32), ResolvedShape())
    }
    model_state = ModelStateSpecification(parameter_names=("x0",))
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=method,
            adaptive=True,
            rtol=1e-3,
            atol=1e-6,
            max_steps=256,
        ),
    )

    discovered = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    )
    replayed = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
        schedule=discovered.schedule,
    )

    assert discovered.schedule.state_layout.value == "flat"
    assert all(discovered.schedule.step_schedule.step_sizes)
    assert replayed.replay_diagnostics is not None
    assert bool(replayed.replay_diagnostics.accurate.item())
    np.testing.assert_allclose(
        replayed.trajectory,
        discovered.trajectory,
        rtol=5e-7,
        atol=5e-7,
    )


def test_compact_replay_reports_frozen_mesh_accuracy() -> None:
    """Replay detects a materially stale mesh without breaking JAX gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    system = _RateSystem()
    times = np.asarray([0.0, 1.0], dtype=np.float64)
    initial_state = {
        "x0": ParameterValue(jnp.asarray(1.0, dtype=jnp.float32), ResolvedShape())
    }
    model_state = ModelStateSpecification(parameter_names=("x0",))
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            adaptive=True,
            rtol=1e-5,
            atol=1e-8,
            max_steps=128,
        ),
    )

    def parameters(rate: Array) -> dict[str, ParameterValue]:
        return {"rate": ParameterValue(rate, ResolvedShape())}

    discovery_rate = jnp.asarray(0.1, dtype=jnp.float32)
    discovered = engine.run_adaptive(
        system,
        times,
        initial_state,
        parameters(discovery_rate),
        model_state=model_state,
    )
    replayed = engine.run_adaptive(
        system,
        times,
        initial_state,
        parameters(discovery_rate),
        model_state=model_state,
        schedule=discovered.schedule,
    )

    diagnostics = replayed.replay_diagnostics
    assert diagnostics is not None
    assert bool(diagnostics.accurate.item())
    assert diagnostics.max_error_norm.item() <= diagnostics.error_factor.item()
    assert diagnostics.step_count.item() == sum(
        map(len, discovered.schedule.step_schedule.step_sizes)
    )
    assert replayed.require_accurate() is replayed

    stale = engine.run_adaptive(
        system,
        times,
        initial_state,
        parameters(jnp.asarray(5.0, dtype=jnp.float32)),
        model_state=model_state,
        schedule=discovered.schedule,
    )
    stale_diagnostics = stale.replay_diagnostics
    assert stale_diagnostics is not None
    assert not bool(stale_diagnostics.accurate.item())
    assert stale_diagnostics.inaccurate_steps.item() > 0
    with pytest.raises(
        AdaptiveScheduleAccuracyError,
        match="discover a fresh schedule",
    ):
        stale.require_accurate()

    def objective(rate: Array) -> Array:
        trajectory = engine.run(
            system,
            times,
            initial_state,
            parameters(rate),
            model_state=model_state,
            adaptive_schedule=discovered.schedule,
        )
        return cast("Array", trajectory[-1, 1])

    value, gradient = jax.jit(jax.value_and_grad(objective))(discovery_rate)
    assert value == pytest.approx(math.exp(0.1), rel=2e-5)
    assert gradient == pytest.approx(float(value), rel=2e-5)


def test_adaptive_schedule_replay_validates_method_controls_and_grid() -> None:
    """A frozen mesh cannot silently cross incompatible provider settings."""
    system = _GoodSystem()
    times = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.HEUN, adaptive=True),
    )
    schedule = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    ).schedule

    wrong_method = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.RK4, adaptive=True),
    )
    with pytest.raises(ValueError, match="does not match configured method"):
        wrong_method.run(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )

    wrong_controls = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            rtol=1e-4,
        ),
    )
    with pytest.raises(ValueError, match="controller settings"):
        wrong_controls.run(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )

    for changed_control in (
        {"dt_init": 0.1},
        {"max_reject": 7},
        {"max_steps": 20},
    ):
        changed_engine = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                method=SolverMethod.HEUN,
                adaptive=True,
                **changed_control,  # type: ignore[arg-type]
            ),
        )
        with pytest.raises(ValueError, match="controller settings"):
            changed_engine.run(
                system,
                times,
                initial_state,
                {},
                model_state=model_state,
                adaptive_schedule=schedule,
            )

    wrong_layout = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            state_layout="pytree",
        ),
    )
    with pytest.raises(ValueError, match="state layout or block axis"):
        wrong_layout.run(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )

    with pytest.raises(ValueError, match="output_times"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )


def test_compact_replay_scan_and_gradient_parity() -> None:  # noqa: PLR0914
    """Long explicit meshes stay compact without changing values or gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    times = np.linspace(0.0, 2.0, 33, dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    system = _GoodSystem()

    def make_engine(mode: AdaptiveReplayMode) -> OpEngineFlepimop2Engine:
        return OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                method=SolverMethod.HEUN,
                adaptive=True,
                rtol=1e-5,
                atol=1e-8,
                adaptive_replay=mode,
            ),
        )

    discovery_engine = make_engine(AdaptiveReplayMode.AUTO)
    schedule = discovery_engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    ).schedule
    compact_engine = make_engine(AdaptiveReplayMode.COMPACT)
    unrolled_engine = make_engine(AdaptiveReplayMode.UNROLLED)

    def final_state(engine: OpEngineFlepimop2Engine, initial: Array) -> Array:
        trajectory = engine.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )
        return cast("Array", trajectory[-1, 1])

    initial = jnp.asarray(1.0, dtype=jnp.float32)
    compact = functools.partial(final_state, compact_engine)
    unrolled = functools.partial(final_state, unrolled_engine)
    compact_jaxpr = jax.make_jaxpr(compact)(initial)
    scan_equations = [
        equation
        for equation in compact_jaxpr.jaxpr.eqns
        if equation.primitive.name == "scan"
    ]
    compact_value, compact_gradient = jax.jit(jax.value_and_grad(compact))(initial)
    unrolled_value, unrolled_gradient = jax.value_and_grad(unrolled)(initial)
    epsilon = 1e-3
    finite_gradient = (compact(initial + epsilon) - compact(initial - epsilon)) / (
        2.0 * epsilon
    )

    assert len(scan_equations) == 1
    assert compact_value == pytest.approx(float(unrolled_value), rel=1e-6)
    assert compact_gradient == pytest.approx(float(unrolled_gradient), rel=2e-6)
    assert compact_gradient == pytest.approx(float(finite_gradient), rel=2e-3)


@pytest.mark.parametrize(
    "checkpoint",
    [ReplayCheckpoint.STEP, ReplayCheckpoint.CHUNK],
)
def test_checkpointed_compact_replay_rematerializes_the_scan_step(
    checkpoint: ReplayCheckpoint,
) -> None:
    """Replay checkpoint policies emit rematerialization and keep gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    times = np.linspace(0.0, 1.0, 33, dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    system = _GoodSystem()
    discovery = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(adaptive=True),
    )
    schedule = discovery.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    ).schedule
    checkpointed = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            adaptive=True,
            adaptive_replay=AdaptiveReplayMode.COMPACT,
            replay_checkpoint=checkpoint,
            checkpoint_chunk_size=7,
        ),
    )

    def solve(initial: Array) -> Array:
        trajectory = checkpointed.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )
        return cast("Array", trajectory[-1, 1])

    initial = jnp.asarray(1.0, dtype=jnp.float32)
    jaxpr = jax.make_jaxpr(solve)(initial)
    value, gradient = jax.jit(jax.value_and_grad(solve))(initial)

    assert "remat" in str(jaxpr)
    assert value == pytest.approx(np.e, rel=2e-5)
    assert gradient == pytest.approx(float(value), rel=2e-5)


def test_schedule_context_and_forced_compact_backend_are_validated() -> None:
    """Caller tags catch stale schedules and forced compact mode requires JAX."""
    system = _GoodSystem()
    times = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    discovery = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(adaptive=True, schedule_tag="model-v1"),
    )
    schedule = discovery.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    ).schedule

    stale = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(adaptive=True, schedule_tag="model-v2"),
    )
    with pytest.raises(ValueError, match="schedule_tag"):
        stale.run(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )

    forced_compact = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            adaptive=True,
            adaptive_replay=AdaptiveReplayMode.COMPACT,
            schedule_tag="model-v1",
        ),
    )
    with pytest.raises(TypeError, match="requires JAX"):
        forced_compact.run(
            system,
            times,
            initial_state,
            {},
            model_state=model_state,
            adaptive_schedule=schedule,
        )


def test_adaptive_entry_point_requires_adaptive_configuration() -> None:
    """Schedule discovery is unavailable for a fixed-step configuration."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(adaptive=False),
    )
    initial_state, model_state = _initial_state(1.0)

    with pytest.raises(ValueError, match="adaptive=True"):
        engine.run_adaptive(
            _GoodSystem(),
            np.asarray([0.0, 1.0]),
            initial_state,
            {},
            model_state=model_state,
        )


# -----------------------------------------------------------------------------
# Prepared execution
# -----------------------------------------------------------------------------


def test_prepare_caches_structure_not_dynamic_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Equivalent value contracts reuse one binding and prepared object."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.RK4,
            fixed_max_step=0.05,
        ),
    )
    system = _RateSystem()
    times = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    params = {"rate": ParameterValue(np.asarray(0.2), ResolvedShape())}
    bind_calls = 0
    original_bind = system.bind

    def tracking_bind(
        params: dict[IdentifierString, Any] | None = None,
        **kwargs: object,
    ) -> SystemProtocol:
        nonlocal bind_calls
        bind_calls += 1
        return original_bind(params=params, **kwargs)

    monkeypatch.setattr(system, "bind", tracking_bind)
    prepared = engine.prepare(
        system,
        times,
        initial_state,
        params,
        model_state=model_state,
    )
    cached = engine.prepare(
        system,
        times,
        {"x0": ParameterValue(np.asarray(4.0), ResolvedShape())},
        {"rate": ParameterValue(np.asarray(-0.3), ResolvedShape())},
        model_state=model_state,
    )

    assert isinstance(prepared, PreparedExecution)
    assert cached is prepared
    assert bind_calls == 1
    assert engine.prepared_cache_size == 1
    assert prepared.internal_step_count == 20

    first = prepared.run(initial_state, params)
    second = prepared(
        {"x0": np.asarray(2.0)},
        {"rate": np.asarray(-0.1)},
    )
    assert first[-1, 1] == pytest.approx(math.exp(0.2), rel=1e-6)
    assert second[-1, 1] == pytest.approx(2.0 * math.exp(-0.1), rel=1e-6)
    assert bind_calls == 1

    changed_grid = engine.prepare(
        system,
        np.asarray([0.0, 1.0], dtype=np.float64),
        initial_state,
        params,
        model_state=model_state,
    )
    assert changed_grid is not prepared
    assert engine.prepared_cache_size == 2
    assert bind_calls == 2

    assert engine.clear_prepared_cache() == 2
    assert engine.prepared_cache_size == 0
    rebuilt = engine.prepare(
        system,
        times,
        initial_state,
        params,
        model_state=model_state,
    )
    assert rebuilt is not prepared
    assert bind_calls == 3


def test_prepared_execution_validates_dynamic_contract() -> None:
    """Prepared calls reject structural changes before numerical execution."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    initial_state, model_state = _initial_state(1.0)
    params = {"rate": ParameterValue(np.asarray(0.2), ResolvedShape())}
    prepared = engine.prepare(
        _RateSystem(),
        np.asarray([0.0, 1.0], dtype=np.float64),
        initial_state,
        params,
        model_state=model_state,
    )

    with pytest.raises(ValueError, match="names"):
        prepared({"wrong": np.asarray(1.0)}, {"rate": np.asarray(0.2)})
    with pytest.raises(ValueError, match="shapes"):
        prepared({"x0": np.asarray([1.0])}, {"rate": np.asarray(0.2)})
    with pytest.raises(ValueError, match="dtypes"):
        prepared(
            {"x0": np.asarray(1.0, dtype=np.float32)},
            {"rate": np.asarray(0.2)},
        )


def test_prepared_jax_callable_is_jittable_and_differentiable() -> None:  # noqa: PLR0914
    """A prepared callable keeps dynamic values in one compact JAX scan."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            fixed_max_step=0.1,
        ),
    )
    system = _RateSystem()
    times = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
    model_state = ModelStateSpecification(parameter_names=("x0",))
    prepared = engine.prepare(
        system,
        times,
        {"x0": ParameterValue(jnp.asarray(1.0), ResolvedShape())},
        {
            "rate": ParameterValue(
                np.asarray(0.2, dtype=np.float64),
                ResolvedShape(),
            )
        },
        model_state=model_state,
    )

    def final_state(rate: Array, initial: Array) -> Array:
        trajectory = prepared({"x0": initial}, {"rate": rate})
        return cast("Array", trajectory[-1, 1])

    rate = jnp.asarray(0.2)
    initial = jnp.asarray(1.5)
    jaxpr = jax.make_jaxpr(final_state)(rate, initial)
    scan_equations = [
        equation for equation in jaxpr.jaxpr.eqns if equation.primitive.name == "scan"
    ]
    compiled = jax.jit(prepared)
    direct = compiled({"x0": initial}, {"rate": rate})
    value, gradients = jax.jit(jax.value_and_grad(final_state, argnums=(0, 1)))(
        rate,
        initial,
    )
    expected = 1.5 * math.exp(0.2)

    assert len(scan_equations) == 1
    assert direct[-1, 1] == pytest.approx(expected, rel=1e-6)
    assert value == pytest.approx(expected, rel=1e-6)
    assert gradients[0] == pytest.approx(expected, rel=1e-6)
    assert gradients[1] == pytest.approx(math.exp(0.2), rel=1e-6)


def test_prepare_replays_a_discovered_adaptive_schedule() -> None:
    """Prepared adaptive execution reuses the accepted mesh exactly."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            rtol=1e-5,
            atol=1e-8,
        ),
    )
    system = _RateSystem()
    times = np.asarray([0.0, 0.4, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    params = {"rate": ParameterValue(np.asarray(0.2), ResolvedShape())}
    schedule = engine.run_adaptive(
        system,
        times,
        initial_state,
        params,
        model_state=model_state,
    ).schedule
    prepared = engine.prepare(
        system,
        times,
        initial_state,
        params,
        model_state=model_state,
        adaptive_schedule=schedule,
    )
    ordinary = engine.run(
        system,
        times,
        initial_state,
        params,
        model_state=model_state,
        adaptive_schedule=schedule,
    )

    assert prepared.adaptive
    assert prepared.internal_step_count == sum(
        map(len, schedule.step_schedule.step_sizes)
    )
    np.testing.assert_allclose(prepared.run(initial_state, params), ordinary)


# -----------------------------------------------------------------------------
# Error handling
# -----------------------------------------------------------------------------


def test_engine_rejects_non_increasing_times() -> None:
    """Engine rejects non-strictly-increasing time grids."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    system = _GoodSystem()

    times = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)

    with pytest.raises(ValueError, match="strictly increasing"):
        engine.run(system, times, initial_state, {}, model_state=model_state)


def test_engine_requires_model_state_ordering() -> None:
    """Engine requires semantic ordering for structured initial state."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    system = _GoodSystem()

    times = np.array([0.0, 1.0], dtype=np.float64)
    initial_state, _model_state = _initial_state(1.0, 2.0)

    with pytest.raises(ValueError, match="model_state must be provided"):
        engine.run(system, times, initial_state, {})


def test_validate_system_checks_state_change() -> None:
    """Engine validates state_change compatibility via validate_system."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    good = _GoodSystem()
    assert engine.validate_system(good) is None

    bad = _DeltaSystem()
    issues = engine.validate_system(bad)
    assert issues is not None
    assert issues[0].kind == "incompatible_system"


# -----------------------------------------------------------------------------
# validate_system: IMEX + missing operators
# -----------------------------------------------------------------------------


def test_validate_imex_missing_operators() -> None:
    """IMEX method without operators in config or system → missing_operators."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    system = _GoodSystem()
    system.options = {}

    issues = engine.validate_system(system)
    assert issues is not None
    kinds = [i.kind for i in issues]
    assert "missing_operators" in kinds


def test_validate_imex_system_provides_operators() -> None:
    """IMEX method + system.option('operators') provided → no operator warning."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    system = _GoodSystem()
    # _GoodSystem already has operators in options

    issues = engine.validate_system(system)
    assert issues is None


def test_validate_imex_config_provides_operators() -> None:
    """IMEX method + operators in engine config → no operator warning."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.IMEX_EULER,
            operators={
                "default": [np.eye(1).tolist(), np.eye(1).tolist()],
            },
        ),
    )
    system = _GoodSystem()
    system.options = {}

    issues = engine.validate_system(system)
    assert issues is None


# -----------------------------------------------------------------------------
# validate_system: implicit/Rosenbrock + missing jacobian
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method",
    [
        SolverMethod.IMPLICIT_EULER,
        SolverMethod.TRAPEZOIDAL,
        SolverMethod.BDF2,
        SolverMethod.ROS2,
    ],
)
def test_validate_implicit_missing_jacobian(method: SolverMethod) -> None:
    """Implicit/Rosenbrock method without system jacobian → missing_jacobian."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=method),
    )
    system = _GoodSystem()
    # no "jacobian" in system.options

    issues = engine.validate_system(system)
    assert issues is not None
    kinds = [i.kind for i in issues]
    assert "missing_jacobian" in kinds


@pytest.mark.parametrize(
    "method",
    [
        SolverMethod.IMPLICIT_EULER,
        SolverMethod.TRAPEZOIDAL,
        SolverMethod.BDF2,
        SolverMethod.ROS2,
    ],
)
def test_validate_implicit_with_jacobian(method: SolverMethod) -> None:
    """Implicit/Rosenbrock method + system provides jacobian → no warning."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=method),
    )
    system = _GoodSystem()
    system.options = {
        **(system.options or {}),
        "jacobian": lambda _t, y: -np.eye(len(y)),
    }

    issues = engine.validate_system(system)
    assert issues is None


def test_validate_sdirk2_requires_full_rhs_jacobian() -> None:
    """SDIRK2 reports its distinct full-system Jacobian requirement."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.SDIRK2),
    )
    system = _GoodSystem()

    issues = engine.validate_system(system)
    assert issues is not None
    assert "missing_rhs_jacobian" in {issue.kind for issue in issues}

    system.options = {
        **(system.options or {}),
        "rhs_jacobian": _identity_rhs_jacobian,
    }
    assert engine.validate_system(system) is None


def test_validate_explicit_no_extra_issues() -> None:
    """Explicit methods do not trigger operator or jacobian warnings."""
    for method in (
        SolverMethod.EULER,
        SolverMethod.HEUN,
        SolverMethod.RK4,
        SolverMethod.DOPRI5,
    ):
        engine = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(method=method),
        )
        system = _GoodSystem()
        system.options = {}
        assert engine.validate_system(system) is None


# -----------------------------------------------------------------------------
# Bind API integration
# -----------------------------------------------------------------------------


def test_engine_uses_bind_not_stepper() -> None:
    """Engine calls system.bind() rather than accessing system._stepper."""
    engine = OpEngineFlepimop2Engine(state_change=StateChangeEnum.FLOW)
    system = _GoodSystem()
    bind_called = False
    original_bind = system.bind

    def tracking_bind(
        params: dict[IdentifierString, Any] | None = None, **kwargs: object
    ) -> SystemProtocol:
        nonlocal bind_called
        bind_called = True
        return original_bind(params, **kwargs)

    system.bind = tracking_bind  # type: ignore[method-assign]

    times = np.array([0.0, 0.1], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)
    engine.run(system, times, initial_state, {}, model_state=model_state)

    assert bind_called, "Engine should call system.bind()"


# -----------------------------------------------------------------------------
# Jacobian wiring for implicit methods
# -----------------------------------------------------------------------------


def test_run_implicit_method_uses_system_jacobian() -> None:
    """Implicit method retrieves jacobian from system.option and runs."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMPLICIT_EULER),
    )
    system = _GoodSystem()

    def neg_identity_jac(_t: float, y: np.ndarray) -> np.ndarray:
        return -np.eye(len(y), dtype=np.float64)

    system.options = {**(system.options or {}), "jacobian": neg_identity_jac}

    times = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)

    out = engine.run(system, times, initial_state, {}, model_state=model_state)

    assert out.shape == (3, 2)
    assert out.dtype == np.float64


@pytest.mark.parametrize("method", [SolverMethod.IMPLICIT_EULER, SolverMethod.SDIRK2])
def test_fixed_loop_scans_implicit_methods(method: SolverMethod) -> None:
    """One compiled step serves every output time and matches the unrolled loop."""
    try:
        RunConfig(method="implicit-euler", fixed_loop="scan")
    except ValueError:
        pytest.skip("installed core scans explicit methods only (#365)")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    system = _GoodSystem()
    system.options = {
        **(system.options or {}),
        "jacobian": _identity_rhs_jacobian,
        "rhs_jacobian": _identity_rhs_jacobian,
        # Reachable in JAX's default float32 precision.
        "nonlinear_solver": DenseNewtonSolver(NewtonConfig(rtol=1e-3, atol=1e-5)),
    }
    initial_state, model_state = _initial_state(1.0)
    shape = next(iter(initial_state.values())).shape

    def graph(loop: str, steps: int) -> tuple[Any, Any]:
        engine = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig.model_validate({
                "method": method,
                "fixed_loop": loop,
                "fixed_scan_checkpoint": loop == "scan",
            }),
        )

        def solve(value: Any) -> Any:  # noqa: ANN401
            return engine.run(
                system,
                np.linspace(0.0, 1.0, steps + 1),
                {name: ParameterValue(value, shape) for name in initial_state},
                {},
                model_state=model_state,
            )

        return jax.make_jaxpr(solve)(jnp.asarray(1.0)).jaxpr, solve(jnp.asarray(1.0))

    scanned, values = graph("scan", 5)
    unrolled, expected = graph("unroll", 5)
    assert [eq.primitive.name for eq in scanned.eqns].count("scan") == 1
    assert "scan" not in {eq.primitive.name for eq in unrolled.eqns}
    assert len(graph("scan", 20)[0].eqns) == len(scanned.eqns)
    np.testing.assert_allclose(values, expected, rtol=1e-6)


def test_sdirk2_runs_and_replays_adaptively_with_jax_gradients() -> None:
    """The provider exposes nonlinear discovery and differentiable replay."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.SDIRK2,
            adaptive=True,
            dt_init=0.05,
            max_reject=10,
            max_steps=100,
            rtol=1e-4,
            atol=1e-7,
        ),
    )
    system = _GoodSystem()
    system.options = {
        **(system.options or {}),
        "rhs_jacobian": _identity_rhs_jacobian,
    }
    times = np.asarray([0.0, 0.2, 0.4], dtype=np.float64)
    initial_state, model_state = _initial_state(1.0)

    discovered = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
    )
    replayed = engine.run_adaptive(
        system,
        times,
        initial_state,
        {},
        model_state=model_state,
        schedule=discovered.schedule,
    )

    assert discovered.diagnostics is not None
    assert replayed.require_converged() is replayed
    np.testing.assert_allclose(replayed.trajectory, discovered.trajectory)

    def solve(initial: Array) -> Array:
        trajectory = engine.run(
            system,
            times,
            {"x0": ParameterValue(initial, ResolvedShape())},
            {},
            model_state=model_state,
            adaptive_schedule=discovered.schedule,
        )
        return cast("Array", trajectory[-1, 1])

    initial = jnp.asarray(1.0, dtype=jnp.float32)
    value, derivative = jax.jit(jax.value_and_grad(solve))(initial)

    assert np.isfinite(float(value))
    assert derivative == pytest.approx(float(value), rel=2e-5)


class _ImpulseSystem(_GoodSystem, module="test_impulses"):
    """Producer contract with an ordinary stepper that refuses silent omission."""

    def __init__(self) -> None:
        super().__init__()

        def rhs(_time: object, state: np.ndarray, **params: object) -> np.ndarray:
            return state * params["rate"]

        def update(_time: object, state: np.ndarray, **params: object) -> np.ndarray:
            return state + params["jump"]

        self.options = {
            "impulses": (SimpleNamespace(time=0.5, name="add", eval_fn=update),),
            "impulse_times": (0.5,),
            "impulse_rhs": rhs,
        }

    @override
    def _bind_impl(
        self, params: dict[IdentifierString, Any] | None = None
    ) -> SystemProtocol:
        msg = "Ordinary RHS must not silently omit impulses"
        raise NotImplementedError(msg)


@pytest.mark.parametrize("adaptive", [False, True])
def test_provider_flat_impulses_and_replay(*, adaptive: bool) -> None:
    """Producer records bind dynamic arrays and store the post-event solution."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method="dopri5",
            adaptive=adaptive,
            schedule_tag="linear-decay-add-v1",
            fixed_max_step=None if adaptive else 0.05,
            rtol=1e-9,
            atol=1e-11,
        ),
    )
    initial, model_state = _initial_state(1.0)
    params = {
        "rate": ParameterValue(np.asarray(-0.4), ResolvedShape()),
        "jump": ParameterValue(np.asarray(1.2), ResolvedShape()),
    }
    system = _ImpulseSystem()
    times = np.asarray([0.0, 0.5, 2.0])
    result = engine.run(system, times, initial, params, model_state=model_state)
    expected = [1.0, math.exp(-0.2) + 1.2, math.exp(-0.8) + 1.2 * math.exp(-0.6)]
    np.testing.assert_allclose(result[:, 1], expected, rtol=2e-8)
    if adaptive:
        assert engine.last_adaptive_schedule is not None
        replay = engine.run(
            system,
            times,
            initial,
            params,
            model_state=model_state,
            adaptive_schedule=engine.last_adaptive_schedule,
        )
        np.testing.assert_allclose(replay, result, rtol=2e-8)


def test_provider_impulses_reject_core_without_state_maps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older supported core fails visibly before a producer map is omitted."""
    monkeypatch.setitem(sys.modules, "op_engine.impulses", None)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW, config=OpEngineEngineConfig(method="rk4")
    )
    system = _ImpulseSystem()
    issues = engine.validate_system(system) or []
    assert any("core with state-map support" in issue.msg for issue in issues)
    initial, model_state = _initial_state(1.0)
    with pytest.raises(ValueError, match="core with state-map support"):
        engine.run(system, np.asarray([0.0, 1.0]), initial, {}, model_state=model_state)


def test_provider_imports_without_core_state_map_module() -> None:
    """Ordinary provider imports do not require the optional newer core API."""
    code = (
        "import op_engine, sys; "
        "sys.modules['op_engine.impulses'] = None; "
        "import flepimop2.engine.op_engine"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603


@pytest.mark.parametrize(
    "controls",
    [
        {"method": "bdf2"},
        {"state_layout": "pytree"},
        {"fixed_loop": "scan"},
        {"mode": "stochastic"},
        {"adaptive": True, "adaptive_replay": "compact"},
    ],
)
def test_provider_impulses_refuse_unsupported_paths(
    controls: dict[str, object],
) -> None:
    """Alternate drivers must not drop state replacements before dispatch."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig.model_validate({"method": "rk4"} | controls),
    )
    system = _ImpulseSystem()
    initial, model_state = _initial_state(1.0)
    with pytest.raises(ValueError, match="ordinary flat eager"):
        engine.run(system, np.asarray([0.0, 1.0]), initial, {}, model_state=model_state)
    assert any(
        issue.kind == "invalid_impulses"
        for issue in engine.validate_system(system) or []
    )


def test_provider_impulses_refuse_prepared_execution() -> None:
    """Prepared callbacks have no state-map contract in this increment."""
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW, config=OpEngineEngineConfig(method="rk4")
    )
    initial, model_state = _initial_state(1.0)
    with pytest.raises(ValueError, match="ordinary flat eager"):
        engine.prepare(
            _ImpulseSystem(),
            np.asarray([0.0, 1.0]),
            initial,
            {},
            model_state=model_state,
        )
