# Copyright (C) 2026 Joshua Macdonald, Carl Pearson, Timothy Willard
# SPDX-License-Identifier: GPL-3.0-or-later
"""Manufactured cohort with caller-declared individual intervention windows."""

from __future__ import annotations

import json

import numpy as np
from flepimop2.axis import ResolvedShape
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum

from flepimop2.engine.op_engine import OpEngineEngineConfig, OpEngineFlepimop2Engine


def _system(grid: np.ndarray, count: int) -> OpSystemSystem:
    return OpSystemSystem(
        spec={
            "kind": "transitions",
            "time_interpolation": "previous",
            "axes": [
                {"name": "time", "type": "continuous", "coords": grid.tolist()},
                {"name": "rep", "coords": [f"r{i}" for i in range(count)]},
            ],
            "state": ["x[rep]", "z[rep]"],
            "initial_state": {
                "x[rep]": {"shaped": "start", "axes": ["rep"]},
                "z[rep]": {"shaped": "zero", "axes": ["rep"]},
            },
            "transitions": [
                {
                    "name": "transfer",
                    "from": "x[rep]",
                    "to": "z[rep]",
                    "rate": "rate[time,rep]",
                }
            ],
        }
    )


def run_cohort(  # noqa: PLR0913 - explicit example execution controls
    backend: str,
    method: str,
    layout: str,
    execution: str,
    *,
    windows: np.ndarray,
    rates: np.ndarray,
    times: np.ndarray,
) -> np.ndarray:
    """Execute this manufactured cohort control with caller tables.

    Args:
        backend: ``numpy`` or optional ``jax`` for the input arrays.
        method: An existing explicit integration method, RK4 or DOPRI5 here.
        layout: Existing provider flat or shaped-state layout.
        execution: Fixed, adaptive, prepared-fixed or prepared-replay workflow.
        windows: Individual start/stop coordinates, shape (replicate, 2).
        rates: Transfer rates within each window, shape (replicate,).
        times: Requested output coordinates within this example's [0, 2] range.

    Returns:
        Host trajectory columns (time, all x states, all z states). This is a
        teaching helper for the stated controls, not a new solver/table API.
    """
    if backend == "numpy":
        xp = np
    else:
        import jax.numpy as xp  # noqa: PLC0415 - optional example dependency
    # Keep every individual's jump; a shared deterministic solve clips at the union.
    grid = np.unique(np.concatenate(([0.0, 2.0], windows.ravel())))
    count = len(rates)
    values = np.where(
        (grid[:, None] >= windows[:, 0]) & (grid[:, None] < windows[:, 1]),
        rates,
        0.0,
    )
    system = _system(grid, count)
    params = {
        "start": ParameterValue(
            xp.ones(count, dtype=xp.float32), ResolvedShape(("rep",), (count,))
        ),
        "zero": ParameterValue(
            xp.zeros(count, dtype=xp.float32), ResolvedShape(("rep",), (count,))
        ),
        "rate": ParameterValue(
            xp.asarray(values, dtype=xp.float32),
            ResolvedShape(("time", "rep"), values.shape),
        ),
    }
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=method,
            state_layout=layout,
            adaptive=execution in {"adaptive", "prepared-replay"},
            fixed_max_step=None
            if execution in {"adaptive", "prepared-replay"}
            else 0.05,
            rtol=2e-6,
            atol=1e-8,
            max_steps=1000,
        ),
    )
    if execution in {"adaptive", "prepared-replay"}:
        discovered = engine.run_adaptive(system, times, {}, params)
        if execution == "adaptive":
            return np.asarray(discovered.trajectory)
        prepared = engine.prepare(
            system, times, {}, params, adaptive_schedule=discovered.schedule
        )
    elif execution == "prepared-fixed":
        prepared = engine.prepare(system, times, {}, params)
    else:
        return np.asarray(engine.run(system, times, {}, params))
    if backend == "jax":
        import jax  # noqa: PLC0415 - optional example dependency

        run = jax.jit(prepared)
    else:
        run = prepared
    return np.asarray(run({}, {key: value.value for key, value in params.items()}))


if __name__ == "__main__":
    windows = np.asarray([[0.3, 1.1], [0.7, 1.7], [0.0, 0.7]])
    rates = np.asarray([0.8, 1.2, 0.4])
    times = np.asarray([0.0, 0.3, 0.5, 0.7, 1.1, 1.7, 2.0])
    result = run_cohort(
        "numpy", "rk4", "flat", "fixed", windows=windows, rates=rates, times=times
    )
    expected = np.exp(-rates * (windows[:, 1] - windows[:, 0]))
    np.testing.assert_allclose(result[-1, 1:4], expected, rtol=2e-5, atol=2e-6)
    print(  # noqa: T201 - standalone teaching output
        json.dumps({
            "final_x": result[-1, 1:4].tolist(),
            "analytic_x": expected.tolist(),
        })
    )
