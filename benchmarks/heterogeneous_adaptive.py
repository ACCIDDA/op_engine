"""Manufactured CPU comparison of shared, independent and chunked clocks.

Run with ``python -m benchmarks.heterogeneous_adaptive --directory NEW``.
No applied-model inputs or runtime timing thresholds are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path
from typing import cast

import numpy as np
from scipy.integrate import solve_ivp

from op_engine import Array, CoreSolver, ModelCore, Scalar
from op_engine.core_solver import AdaptiveConfig, RunConfig
from op_engine.model_core import ModelCoreOptions

_LIMIT_MESSAGES = {
    "Exceeded max_steps while advancing to output time",
    "Too many rejected steps while advancing to output time",
    "dt fell below dt_min while advancing to output time",
}


def run_group(
    rates: np.ndarray, *, max_steps: int = 10000
) -> tuple[np.ndarray | None, dict[str, object]]:
    """Measure an eager NumPy group, retaining recognized numerical refusals.

    Returns:
        History or None and the group's actual work/status/timing record.

    Raises:
        RuntimeError: Unexpected engine or callback faults propagate.
    """
    setup_start = time.perf_counter()
    times = np.asarray([0.0, 0.3, 1.0])
    core = ModelCore(
        len(rates),
        2,
        times,
        options=ModelCoreOptions(axis_names=("replicate", "state")),
    )
    core.set_initial_state(np.tile([1.0, 0.0], (len(rates), 1)))
    solver = CoreSolver(core)
    calls = 0

    def rhs(_time: Scalar, state: Array) -> Array:
        nonlocal calls
        calls += 1
        flow = rates * state[:, 0]
        return cast("Array", np.stack((-flow, flow), axis=1))

    config = RunConfig(
        method="dopri5",
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-7, atol=1e-10, max_steps=max_steps),
    )
    setup_seconds = time.perf_counter() - setup_start
    start = time.perf_counter()
    status = "completed"
    reason = None
    try:
        solver.run(rhs, config=config)
    except RuntimeError as error:
        if str(error) not in _LIMIT_MESSAGES:
            raise
        status, reason = "numerical_refusal", str(error)
    elapsed = time.perf_counter() - start
    schedule = solver.last_adaptive_schedule if status == "completed" else None
    accepted = (
        sum(len(group) for group in schedule.step_sizes)
        if schedule is not None
        else None
    )
    record: dict[str, object] = {
        "rates": rates.tolist(),
        "status": status,
        "reason": reason,
        "setup_seconds": setup_seconds,
        "execution_seconds": elapsed,
        "compilation_seconds": 0.0,
        "compilation_reason": "NumPy eager; no compiler",
        "rhs_batch_calls": calls,
        "rhs_lane_evaluations": calls * len(rates),
        "accepted_shared_steps": accepted,
        "partial_accepted_steps": None,
        "partial_counter_reason": "No public partial schedule after refusal",
    }
    history = np.asarray(core.state_array) if status == "completed" else None
    return history, record


def _attempt_manifest() -> list[dict[str, object]]:
    """Enumerate every group before execution.

    Returns:
        The complete ordered manufactured attempt manifest.
    """
    planned = []
    for label, size in (("shared", 4), ("chunked", 2), ("independent", 1)):
        for repetition in range(3):
            for reverse in (False, True):
                order = np.arange(4)[::-1] if reverse else np.arange(4)
                for offset in range(0, 4, size):
                    planned.append({  # noqa: PERF401 - explicit ordered attempt manifest
                        "attempt_id": f"{label}-{repetition}-{reverse}-{offset}",
                        "trajectory_ids": order[offset : offset + size].tolist(),
                        "repetition": repetition,
                        "reverse": reverse,
                        "group_size": size,
                        "clock": "shared within group",
                        "max_steps": 10000,
                        "limited": False,
                    })
    for size in (4, 1):
        for offset in range(0, 4, size):
            planned.append({  # noqa: PERF401 - explicit ordered attempt manifest
                "attempt_id": f"limited-{size}-{offset}",
                "trajectory_ids": list(range(offset, offset + size)),
                "group_size": size,
                "clock": "shared within group",
                "max_steps": 1,
                "limited": True,
            })
    return planned


def _independent_reference(
    directory: Path, rates: np.ndarray, times: np.ndarray, reference: np.ndarray
) -> None:
    """Retain independent-solver outputs before checking absolute agreement.

    Raises:
        RuntimeError: If an independent reference fails or disagrees.
    """
    passed = True
    for index, rate in enumerate(rates):
        prefix = directory / f"independent-reference-{index}"
        try:
            ref = solve_ivp(
                lambda _t, state, rate=rate: [-rate * state[0], rate * state[0]],
                (0.0, 1.0),
                [1.0, 0.0],
                t_eval=times,
                method="DOP853",
                rtol=1e-11,
                atol=1e-13,
            )
            np.save(str(prefix) + "-times.npy", ref.t)
            np.save(str(prefix) + "-states.npy", ref.y)
            error = None
            if ref.y.shape == reference[:, index].T.shape:
                raw_error = float(np.max(np.abs(ref.y.T - reference[:, index])))
                error = raw_error if np.isfinite(raw_error) else None
            accurate = bool(ref.success and error is not None and error <= 2e-10)
            prefix.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "trajectory_id": index,
                        "rate": float(rate),
                        "method": "DOP853",
                        "rtol": 1e-11,
                        "atol": 1e-13,
                        "absolute_error_limit": 2e-10,
                        "success": ref.success,
                        "native_status": ref.status,
                        "message": ref.message,
                        "nfev": ref.nfev,
                        "njev": ref.njev,
                        "nlu": ref.nlu,
                        "max_absolute_error": error,
                        "accuracy_passed": accurate,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            passed = passed and accurate
        except Exception as error:
            prefix.with_suffix(".fault.json").write_text(
                json.dumps(
                    {
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                    indent=2,
                )
                + "\n"
            )
            raise
    if not passed:
        message = "Independent reference qualification failed; raw evidence retained"
        raise RuntimeError(message)


def comparison(directory: Path) -> None:
    """Retain complete manufactured attempts, analytic controls and CPU costs.

    Raises:
        RuntimeError: If completed manufactured controls fail.
    """
    directory.mkdir(parents=True, exist_ok=False)
    rates = np.asarray([0.05, 0.5, 5.0, 50.0])
    times = np.asarray([0.0, 0.3, 1.0])
    planned = _attempt_manifest()
    plan = {
        "rates": rates.tolist(),
        "times": times.tolist(),
        "attempts": planned,
        "method": "dopri5",
        "rtol": 1e-7,
        "atol": 1e-10,
        "absolute_error_limit": 3e-7,
        "engine": version("op_engine"),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "python": platform.python_version(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "manufactured eager CPU; no applied-model performance claim",
    }
    (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    np.save(directory / "rates.npy", rates)
    reference_s = np.exp(-times[:, None] * rates)
    reference = np.stack((reference_s, 1 - reference_s), axis=2)
    np.save(directory / "reference.npy", reference)
    _independent_reference(directory, rates, times, reference)
    records = []
    for attempt in planned:
        ids = np.asarray(attempt["trajectory_ids"])
        attempt_id = attempt["attempt_id"]
        try:
            history, record = run_group(rates[ids], max_steps=attempt["max_steps"])
            record.update(attempt)
            record["accuracy_status"] = "unresolved"
            record["trajectory_outcomes"] = [
                {
                    "trajectory_id": int(identity),
                    "status": "unresolved",
                    "max_error": None,
                }
                for identity in ids
            ]
            if history is not None:
                # Retain raw numerical output before validation can fail.
                np.save(directory / f"{attempt_id}.npy", history)
                errors = np.max(np.abs(history - reference[:, ids]), axis=(0, 2))
                accurate = bool(np.all(np.isfinite(errors)) and np.all(errors <= 3e-7))
                record["accuracy_status"] = "passed" if accurate else "failed"
                record["trajectory_outcomes"] = [
                    {
                        "trajectory_id": int(identity),
                        "status": "passed"
                        if np.isfinite(error) and error <= 3e-7
                        else "accuracy_failed",
                        "max_error": float(error) if np.isfinite(error) else None,
                    }
                    for identity, error in zip(ids, errors, strict=True)
                ]
            record["qualification_pass"] = record["accuracy_status"] == "passed" or (
                attempt["limited"] and record["status"] == "numerical_refusal"
            )
            records.append(record)
            (directory / f"{attempt_id}.json").write_text(
                json.dumps(record, indent=2, allow_nan=False) + "\n"
            )
            (directory / "attempts.json").write_text(
                json.dumps(records, indent=2, allow_nan=False) + "\n"
            )
        except Exception as error:
            (directory / "fault.json").write_text(
                json.dumps(
                    {
                        "attempt_id": attempt_id,
                        "type": type(error).__name__,
                        "message": str(error),
                        "completed_attempts": len(records),
                    },
                    indent=2,
                )
                + "\n"
            )
            raise
    passed = all(row["qualification_pass"] for row in records) and any(
        row["status"] == "numerical_refusal" for row in records
    )
    (directory / "qualification.json").write_text(
        json.dumps(
            {
                "passed": passed,
                "planned": len(planned),
                "recorded": len(records),
            },
            indent=2,
        )
        + "\n"
    )
    if not passed:
        message = "Manufactured qualification failed; all planned attempts retained"
        raise RuntimeError(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    comparison(parser.parse_args().directory)
