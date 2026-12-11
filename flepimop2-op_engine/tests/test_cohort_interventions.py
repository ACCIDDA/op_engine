# Copyright (C) 2026 Joshua Macdonald, Carl Pearson, Timothy Willard
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent references for the actual published cohort example source."""

from __future__ import annotations

import runpy
from pathlib import Path

import numpy as np
import pytest

run_cohort = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "examples/cohort_interventions.py")
)["run_cohort"]


@pytest.mark.parametrize(
    ("backend", "method", "layout", "execution"),
    [
        ("numpy", "rk4", "flat", "fixed"),
        ("numpy", "dopri5", "pytree", "adaptive"),
        ("jax", "rk4", "flat", "fixed"),
        ("jax", "dopri5", "pytree", "adaptive"),
        ("jax", "rk4", "pytree", "prepared-fixed"),
        ("jax", "dopri5", "pytree", "prepared-replay"),
    ],
)
def test_distinct_windows_match_analytic_and_individual_runs(
    backend: str, method: str, layout: str, execution: str
) -> None:
    """Compare one cohort with actual scalar solves and an independent integral."""
    if backend == "jax":
        pytest.importorskip("jax")
    windows = np.asarray([[0.3, 1.1], [0.7, 1.7], [0.0, 0.7]])
    rates = np.asarray([0.8, 1.2, 0.4])
    times = np.asarray([0.0, 0.3, 0.5, 0.7, 1.1, 1.7, 2.0])
    cohort = run_cohort(
        backend, method, layout, execution, windows=windows, rates=rates, times=times
    )
    expected_x = np.exp(
        -rates
        * np.clip(times[:, None] - windows[:, 0], 0.0, windows[:, 1] - windows[:, 0])
    )
    assert cohort.shape == (len(times), 7)
    np.testing.assert_allclose(cohort[:, 1:4], expected_x, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(cohort[:, 4:7], 1.0 - expected_x, rtol=2e-5, atol=2e-6)
    for i in range(3):
        single = run_cohort(
            backend,
            method,
            layout,
            execution,
            windows=windows[i : i + 1],
            rates=rates[i : i + 1],
            times=times,
        )
        np.testing.assert_allclose(cohort[:, 1 + i], single[:, 1], rtol=2e-5, atol=2e-6)
        np.testing.assert_allclose(cohort[:, 4 + i], single[:, 2], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        cohort[:, 1:4] + cohort[:, 4:7], 1.0, rtol=2e-6, atol=2e-6
    )
