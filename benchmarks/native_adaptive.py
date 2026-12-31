"""Profile the existing shared-clock adaptive controller without replacing it."""

from __future__ import annotations

import cProfile
import importlib.metadata
import pstats
import time
from collections import Counter
from dataclasses import asdict
from typing import TYPE_CHECKING, cast

import numpy as np
from array_api_compat import device

from benchmarks.native_ensemble import load_backend, synchronize, to_host
from op_engine import CoreSolver, ModelCore, array_namespace
from op_engine.core_solver import (
    AdaptiveConfig,
    AdaptiveStepSchedule,
    DtControllerConfig,
    RunConfig,
)
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from op_engine import Array, Scalar


def _same_discovery(left: AdaptiveStepSchedule, right: AdaptiveStepSchedule) -> bool:
    """Compare measured work as well as the mesh's numerical identity.

    Returns:
        Whether repeated discovery produced identical steps and work records.
    """
    return (
        left == right
        and left.rejected_attempts == right.rejected_attempts
        and left.rhs_evaluations == right.rhs_evaluations
    )


def _validate_profile_work(
    schedule: AdaptiveStepSchedule, *, attempts: int, rhs_calls: int
) -> None:
    """Require discovery metadata to match independent Python profiling.

    Raises:
        RuntimeError: If work is missing or disagrees with actual profiled calls.
    """
    if (
        schedule.attempted_steps is None
        or schedule.rhs_evaluations is None
        or sum(schedule.attempted_steps) != attempts
        or sum(schedule.rhs_evaluations) != rhs_calls
    ):
        msg = "Discovery counters disagree with independently profiled calls"
        raise RuntimeError(msg)


def profile_adaptive(  # noqa: PLR0914, PLR0915 - explicit profiling boundaries
    backend: str, size: int, method: str, repeats: int
) -> dict[str, object]:
    """Measure existing adaptive execution and one separate profiled repetition.

    Returns:
        Timings, accepted/attempted/rejected counts and overlapping Python
        residence times, never a kernel-time or independent-lane-clock claim.

    Raises:
        RuntimeError: If trajectory or repeat-controller validation fails.
    """
    setup = time.perf_counter()
    xp = load_backend(backend)
    initial_np = np.stack((np.linspace(1.0, 1.5, size), np.zeros(size)), axis=1)
    initial = xp.asarray(initial_np, dtype=xp.float64)
    rates_np = np.linspace(0.1, 0.7, size)
    rates = xp.asarray(rates_np, dtype=xp.float64)
    namespace = array_namespace(initial)
    times = np.asarray([0.0, 0.3, 1.0])
    reference_s = initial_np[None, :, 0] * np.exp(-times[:, None] * rates_np[None, :])
    reference = np.stack((reference_s, initial_np[None, :, 0] - reference_s), axis=2)
    config = RunConfig(
        method=method,
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-6, atol=1e-8, dt_init=0.05, max_steps=4096),
        dt_controller=DtControllerConfig(dt_max=0.1),
    )
    synchronize(initial, backend)
    synchronize(rates, backend)
    setup_seconds = time.perf_counter() - setup

    def _profile_rhs(_time: Scalar, state: Array) -> Array:
        flow = rates * state[:, 0]
        return cast("Array", namespace.stack((-flow, flow), axis=1))

    def execute() -> tuple[Array, AdaptiveStepSchedule]:
        core = ModelCore(
            size, 2, times, options=ModelCoreOptions(axis_names=("replicate", "state"))
        )
        core.set_initial_state(initial)
        solver = CoreSolver(core)
        solver.run(_profile_rhs, config=config)
        synchronize(core.state_array, backend)
        assert core.state_array is not None  # noqa: S101 - internal solver invariant
        assert solver.last_adaptive_schedule is not None  # noqa: S101
        return core.state_array, solver.last_adaptive_schedule

    start = time.perf_counter()
    history, schedule = execute()
    first_seconds = time.perf_counter() - start
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        history, repeated_schedule = execute()
        samples.append(time.perf_counter() - start)
        if not _same_discovery(repeated_schedule, schedule):
            msg = "Adaptive warm repetition changed the accepted schedule"
            raise RuntimeError(msg)
    profiler = cProfile.Profile()
    start = time.perf_counter()
    history, profiled_schedule = profiler.runcall(execute)
    profiled_seconds = time.perf_counter() - start
    host = to_host(history, backend)
    if not _same_discovery(profiled_schedule, schedule) or not np.allclose(
        host, reference, rtol=1e-5, atol=1e-8
    ):
        msg = "Profiled adaptive run failed schedule or analytic validation"
        raise RuntimeError(msg)
    selected = {
        "_advance_explicit_adaptive_to_time",
        "_attempt_explicit_step",
        "_error_norm",
        "propose_step_size",
        "_profile_rhs",
    }
    rows = []
    calls: Counter[str] = Counter()
    for (filename, _line, name), (
        primitive,
        total,
        own,
        cumulative,
        _callers,
    ) in pstats.Stats(profiler).stats.items():
        if name in selected or (filename == "~" and "'item'" in name):
            rows.append({
                "function": name,
                "primitive_calls": primitive,
                "total_calls": total,
                "self_seconds": own,
                "cumulative_seconds": cumulative,
            })
        calls[name] += total
    attempts = calls["_attempt_explicit_step"]
    rhs_calls = calls["_profile_rhs"]
    accepted = sum(map(len, schedule.step_sizes))
    _validate_profile_work(schedule, attempts=attempts, rhs_calls=rhs_calls)
    if attempts < accepted:
        msg = "Profiler did not observe all accepted step attempts"
        raise RuntimeError(msg)
    return {
        "status": "success",
        "backend": backend,
        "method": method,
        "state_shape": list(initial.shape),
        "output_shape": list(history.shape),
        "dtype": str(initial.dtype),
        "device": str(device(initial)),
        "backend_version": importlib.metadata.version(backend),
        "adaptive_config": asdict(config.adaptive_cfg),
        "dt_controller_config": asdict(config.dt_controller),
        "controller_contract": (
            "One global RMS norm and shared clock; not independent lane controllers"
        ),
        "rtol": 1e-6,
        "atol": 1e-8,
        "dt_init": 0.05,
        "dt_max": 0.1,
        "max_steps_per_output_interval": 4096,
        "setup_seconds": setup_seconds,
        "first_execution_seconds": first_seconds,
        "warm_execution_seconds": samples,
        "profiled_execution_seconds": profiled_seconds,
        "adaptive_accepted_steps": accepted,
        "adaptive_attempted_steps": attempts,
        "adaptive_rejected_steps": attempts - accepted,
        "adaptive_rhs_evaluations": rhs_calls,
        "adaptive_rhs_evaluations_per_interval": schedule.rhs_evaluations,
        "adaptive_rejected_steps_per_interval": schedule.rejected_attempts,
        "work_measurement_phase": "one separately profiled eager discovery",
        "accepted_step_sizes": schedule.step_sizes,
        "trajectory_max_absolute_error": float(np.max(np.abs(host - reference))),
        "python_profile_rows": sorted(rows, key=lambda row: str(row["function"])),
        "profile_contract": (
            "Overlapping Python residence times, not additive kernel durations; "
            "item includes NumPy and backend scalars"
        ),
    }
