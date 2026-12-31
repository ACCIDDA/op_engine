"""Measure standalone CPU replay orchestration over the existing step kernel.

Run ``python -m benchmarks.replay_lifecycle NEW_DIRECTORY``. Each trajectory
retains its own discovered mesh. No new solver or adaptive controller is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import solve_ivp

import op_engine
from op_engine import Array, CoreSolver, ModelCore, Scalar
from op_engine.core_solver import AdaptiveConfig, RunConfig

POLICIES = ("scalar", "chunks_of_two", "buckets_by_exact_step_count")

RATES = (0.5, 5.0, 1.0, 50.0) * 4


def discover(
    rate: float, *, max_steps: int = 10000
) -> tuple[np.ndarray, np.ndarray, float]:
    """Discover one accepted mesh using the existing eager NumPy controller.

    Returns:
        Start times, positive step sizes and total discovery elapsed seconds.

    Raises:
        RuntimeError: Native discovery refuses or returns no accepted mesh.
    """
    start = perf_counter()
    core = ModelCore(2, 1, np.array([0.0, 1.0]))
    core.set_initial_state(np.array([[1.0], [0.0]]))
    solver = CoreSolver(core)

    def rhs(_t: Scalar, y: Array) -> Array:
        flow = rate * y[0]
        return cast("Array", np.stack((-flow, flow)))

    solver.run(
        rhs,
        config=RunConfig(
            method="dopri5",
            adaptive=True,
            adaptive_cfg=AdaptiveConfig(rtol=1e-7, atol=1e-10, max_steps=max_steps),
        ),
    )
    schedule = solver.last_adaptive_schedule
    if schedule is None:
        msg = "Discovery returned no schedule"
        raise RuntimeError(msg)
    steps = np.asarray(schedule.step_sizes[0], dtype=np.float64)
    starts = np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    return starts, steps, perf_counter() - start


def _driver(solver: CoreSolver, rate: Array, starts: Array, steps: Array) -> Array:
    """Replay one mesh with the public functional DOPRI5 step and native scan.

    Returns:
        Native final two-pool state on this fixed accepted schedule.
    """

    def rhs(_t: Scalar, y: Array) -> Array:
        flow = rate * y[0]
        return cast("Array", jnp.stack((-flow, flow)))

    initial = jnp.asarray([[1.0], [0.0]], dtype=jnp.float64)
    first, cache = solver.fixed_explicit_step(
        rhs, method="dopri5", t=starts[0], dt=steps[0], y=initial
    )

    def step(
        carry: tuple[Array, Array | None], item: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array | None], None]:
        state, derivative = carry
        time, width = item
        result = solver.fixed_explicit_step(
            rhs,
            method="dopri5",
            t=time,
            dt=width,
            y=state,
            first_stage=derivative,
        )
        return result, None

    (final, _cache), _ = jax.lax.scan(step, (first, cache), (starts[1:], steps[1:]))
    return cast("Array", final)


def _save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def reference_states(directory: Path, policy: str) -> np.ndarray:
    """Persist each native reference before starting the next callback.

    Returns:
        Independently computed final states in original trajectory order.

    Native faults propagate with preceding results retained; unsuccessful
    native statuses fail the independent assessment.
    """
    ledger: list[dict[str, object]] = [{"state": "planned"} for _ in RATES]
    file = directory / f"{policy}-references.json"
    _save(file, ledger)
    final = []
    for index, rate in enumerate(RATES):
        ledger[index]["state"] = "running"
        _save(file, ledger)
        try:
            ref = solve_ivp(
                lambda _t, y, r=rate: [-r * y[0], r * y[0]],
                (0, 1),
                [1.0, 0.0],
                method="DOP853",
                rtol=1e-11,
                atol=1e-13,
            )
            np.savez(directory / f"{policy}-reference-{index}.npz", t=ref.t, y=ref.y)
            ledger[index].update(
                state="completed",
                success=bool(ref.success),
                status=int(ref.status),
                message=str(ref.message),
                nfev=int(ref.nfev),
            )
            _save(file, ledger)
            final.append(ref.y[:, -1])
        except Exception as error:
            ledger[index].update(
                state="fault", reason=f"{type(error).__name__}: {error}"
            )
            _save(file, ledger)
            raise
    np.testing.assert_equal([row["success"] for row in ledger], [True] * len(RATES))
    return np.asarray(final)[..., None]


def refresh_control(directory: Path, solver: CoreSolver) -> None:
    """Save each refresh phase before the next callback and assess analytic error.

    Incorrect reused/refreshed outcomes fail the analytic control.
    """
    old_t, old_h, _ = discover(0.05)
    np.savez(directory / "refresh-old-mesh.npz", starts=old_t, steps=old_h)
    reused = np.asarray(
        _driver(solver, jnp.asarray(50.0), jnp.asarray(old_t), jnp.asarray(old_h))
    )
    np.savez(directory / "refresh-old-state.npz", reused=reused)
    fresh_t, fresh_h, refresh_seconds = discover(50.0)
    np.savez(directory / "refresh-fresh-mesh.npz", starts=fresh_t, steps=fresh_h)
    refreshed = np.asarray(
        _driver(solver, jnp.asarray(50.0), jnp.asarray(fresh_t), jnp.asarray(fresh_h))
    )
    expected = np.array([[np.exp(-50.0)], [1 - np.exp(-50.0)]])
    old_error = float(np.max(np.abs(reused - expected)))
    fresh_error = float(np.max(np.abs(refreshed - expected)))
    np.savez(
        directory / "refresh.npz",
        old_starts=old_t,
        old_steps=old_h,
        fresh_starts=fresh_t,
        fresh_steps=fresh_h,
        reused=reused,
        refreshed=refreshed,
        analytic=expected,
    )
    _save(
        directory / "refresh.json",
        {
            "old_mesh_error": old_error,
            "refreshed_error": fresh_error,
            "discovery_seconds": refresh_seconds,
            "old_steps": len(old_h),
            "fresh_steps": len(fresh_h),
        },
    )
    np.testing.assert_array_less(2e-6, old_error)
    np.testing.assert_array_less(fresh_error, 2e-6)


def run(directory: Path) -> None:  # noqa: C901, PLR0914, PLR0915 -- retained sequential lifecycle
    """Retain all mesh, lifecycle, independent-reference and refresh records.

    Raises:
        AssertionError: A declared accuracy or expected refusal control fails.
        RuntimeError: Unexpected solver or native runtime failures propagate.
    """
    campaign_started = perf_counter()
    directory.mkdir(parents=True, exist_ok=False)
    jax.config.update("jax_enable_x64", True)  # noqa: FBT003 -- native configuration API
    jax.config.update("jax_platforms", "cpu")
    source = Path(__file__).read_bytes()
    runtime_root = Path(op_engine.__file__).parent
    engine_sources = {
        str(path.relative_to(runtime_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(runtime_root.rglob("*.py"))
    }
    (directory / "source.py").write_bytes(source)
    plan = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "engine_sources": engine_sources,
        "engine_import_path": "/".join(runtime_root.parts[-2:]),
        "devices": [device.platform for device in jax.devices()],
        "rates": RATES,
        "policies": POLICIES,
        "warm_repeats": 3,
        "accuracy_limit": 2e-6,
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("op-engine", "jax", "jaxlib", "numpy", "scipy")
        },
        "scope": "manufactured CPU; imports excluded; shared process",
        "memory_scope": (
            "cumulative Linux process RSS and compiler estimates; not incremental peak"
        ),
        "compilation_scope": "shared runtime and caches; not isolated cold compilation",
    }

    def save(name: str, value: object) -> None:
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False))

    save("plan.json", plan)
    ledger = [
        {"index": i, "rate": rate, "status": "planned"} for i, rate in enumerate(RATES)
    ]
    save("discovery.json", ledger)
    policies: list[dict[str, object]] = [
        {"policy": policy, "status": "planned", "measurements": []}
        for policy in POLICIES
    ]
    save("policies.json", policies)
    current: dict[str, object] | None = None
    try:
        np.testing.assert_equal(
            [device.platform for device in jax.devices()], ["cpu"] * len(jax.devices())
        )
        refusal_start = perf_counter()
        try:
            discover(50.0, max_steps=1)
        except RuntimeError as error:
            if str(error) != "Exceeded max_steps while advancing to output time":
                raise
            save(
                "numerical-refusal.json",
                {
                    "status": "numerical_refusal",
                    "reason": str(error),
                    "seconds": perf_counter() - refusal_start,
                    "partial_steps": None,
                    "partial_reason": "No public partial mesh after refusal",
                },
            )
        else:
            msg = "The work-budget refusal control unexpectedly succeeded"
            raise AssertionError(msg)
        meshes = []
        for index, rate in enumerate(RATES):
            ledger[index]["status"] = "running"
            save("discovery.json", ledger)
            starts, steps, elapsed = discover(rate)
            meshes.append((starts, steps))
            np.savez(directory / f"mesh-{index}.npz", starts=starts, steps=steps)
            ledger[index].update(status="completed", seconds=elapsed, steps=len(steps))
            save("discovery.json", ledger)
        solver = CoreSolver(ModelCore(2, 1, np.array([0.0, 1.0])))
        lengths = sorted({len(mesh[1]) for mesh in meshes})
        grouped = [
            [i for i, mesh in enumerate(meshes) if len(mesh[1]) == length]
            for length in lengths
        ]
        for policy_index, policy in enumerate(POLICIES):
            chunks = (
                [[i] for i in range(len(RATES))]
                if policy == "scalar"
                else [
                    group[start : start + 2]
                    for group in grouped
                    for start in range(0, len(group), 2)
                ]
                if policy == "chunks_of_two"
                else grouped
            )
            row = policies[policy_index]
            current = row
            row.update(status="running", groups=chunks)
            save("policies.json", policies)
            output = np.empty((len(RATES), 2, 1))
            group_records = []
            for indices in chunks:
                tick = perf_counter()
                host = (
                    np.array([RATES[i] for i in indices]),
                    np.stack([meshes[i][0] for i in indices]),
                    np.stack([meshes[i][1] for i in indices]),
                )
                arrays = jax.device_put(host)
                jax.block_until_ready(arrays)
                transfer = perf_counter() - tick
                function = jax.jit(jax.vmap(lambda r, t, h: _driver(solver, r, t, h)))
                tick = perf_counter()
                lowered = function.lower(*arrays)
                lowering = perf_counter() - tick
                tick = perf_counter()
                executable = lowered.compile()
                compilation = perf_counter() - tick
                ticks = []
                for _ in range(4):
                    tick = perf_counter()
                    result = executable(*arrays)
                    result.block_until_ready()
                    ticks.append(perf_counter() - tick)
                tick = perf_counter()
                values = np.asarray(result)
                returned = perf_counter() - tick
                np.savez(
                    directory / f"{policy}-group-{len(group_records)}.npz",
                    indices=np.asarray(indices),
                    output=values,
                )
                output[indices] = values
                memory = executable.memory_analysis()
                group_records.append({
                    "indices": indices,
                    "steps_each": len(meshes[indices[0]][1]),
                    "input_transfer_seconds": transfer,
                    "lowering_seconds": lowering,
                    "compilation_seconds": compilation,
                    "first_execution_seconds": ticks[0],
                    "warm_execution_seconds": ticks[1:],
                    "return_transfer_seconds": returned,
                    "compiler_temporary_bytes": memory.temp_size_in_bytes
                    if memory
                    else None,
                    "process_peak_rss_bytes": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss
                    * 1024,
                })
                row["measurements"] = group_records
                save("policies.json", policies)
            reference = np.exp(-np.asarray(RATES))
            expected = np.stack((reference, 1 - reference), axis=1)[..., None]
            scipy = reference_states(directory, policy)
            np.savez(
                directory / f"{policy}.npz",
                output=output,
                analytic=expected,
                scipy=scipy,
            )
            np.testing.assert_allclose(output, expected, rtol=0, atol=2e-6)
            np.testing.assert_allclose(output, scipy, rtol=0, atol=2e-6)
            row.update(
                status="completed",
                maximum_error=float(np.max(np.abs(output - expected))),
            )
            save("policies.json", policies)
        refresh_control(directory, solver)
        save(
            "result.json",
            {
                "status": "completed",
                "policies": 3,
                "trajectories_each": len(RATES),
                "campaign_seconds": perf_counter() - campaign_started,
                "campaign_scope": (
                    "all setup, controls, discovery, compilation, execution, "
                    "validation "
                    "and persistence before this receipt; imports excluded"
                ),
            },
        )
    except Exception as error:
        if current is not None:
            current["status"] = "fault"
        save("policies.json", policies)
        for entry in ledger:
            if entry["status"] == "running":
                entry["status"] = "fault"
        save("discovery.json", ledger)
        save("fault.json", {"type": type(error).__name__, "reason": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    run(parser.parse_args().directory)
