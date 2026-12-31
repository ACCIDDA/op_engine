"""Native ensemble recipes keep independent lanes and shared method definitions."""

from __future__ import annotations

import subprocess  # noqa: S404
from argparse import Namespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchmarks.native_ensemble import load_backend, solve_ensemble, to_host
from op_engine import array_namespace
from scripts.benchmark_native_ensemble import _isolated, main  # noqa: PLC2701

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def _backend_configuration(backend: str) -> Iterator[None]:
    """Restore worker-specific JAX configuration in the shared test process."""
    if backend != "jax":
        yield
        return
    jax = pytest.importorskip("jax")
    previous = {
        name: getattr(jax.config, name)
        for name in ("jax_enable_x64", "jax_enable_compilation_cache")
    }
    try:
        yield
    finally:
        for name, value in previous.items():
            jax.config.update(name, value)


@pytest.mark.usefixtures("_backend_configuration")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_native_lanes_match_scalar_solves_and_analytic_balances(
    backend: str, method: str
) -> None:
    """Different rates remain independent under the native batched fixed method."""
    pytest.importorskip(backend)
    xp = load_backend(backend)
    initial_np = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    rates_np = np.array([0.1, 0.4, 0.7])
    initial = xp.asarray(initial_np, dtype=xp.float64)
    rates = xp.asarray(rates_np, dtype=xp.float64)
    history = solve_ensemble(initial, rates, method=method)
    host = to_host(history, backend)
    assert history.shape == (3, 3, 2)
    assert history.dtype == initial.dtype
    assert array_namespace(history) is array_namespace(initial)
    for lane in range(3):
        scalar = solve_ensemble(
            initial[lane : lane + 1], rates[lane : lane + 1], method=method
        )
        np.testing.assert_allclose(
            host[:, lane], to_host(scalar, backend)[:, 0], rtol=1e-13, atol=1e-14
        )
    times = np.array([0.0, 0.3, 1.0])
    s = initial_np[None, :, 0] * np.exp(-times[:, None] * rates_np[None, :])
    np.testing.assert_allclose(host[:, :, 0], s, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(
        host.sum(axis=2), np.broadcast_to(initial_np[:, 0], (3, 3)), rtol=1e-13
    )
    if backend == "jax":
        jax = pytest.importorskip("jax")
        mapped = jax.jit(
            lambda value: solve_ensemble(value, rates, method=method, loop="scan")
        )(initial)
        np.testing.assert_allclose(mapped, host, rtol=1e-13, atol=1e-14)


def test_timeout_retains_partial_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker interrupted before completion supplies no fabricated timing."""

    def timeout(*_args: object, **_kwargs: object) -> None:
        command = "worker"
        raise subprocess.TimeoutExpired(
            command, 0.01, output=b"partial", stderr=b"diagnostic"
        )

    monkeypatch.setattr(subprocess, "run", timeout)
    row = _isolated(
        "numpy", 2, "dopri5", Namespace(timeout=0.01, repeats=1, execution="fixed")
    )
    assert row["status"] == "timeout"
    assert row["timing_result"] is None
    assert row["stdout"] == "partial"
    assert row["stderr"] == "diagnostic"


def test_existing_output_is_rejected_before_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retained evidence is neither overwritten nor recomputed accidentally."""
    output = tmp_path / "receipt.jsonl"
    output.write_text("retained\n", encoding="utf-8")

    def unavailable(*_args: object) -> None:
        pytest.fail("A worker was started for an existing output path")

    monkeypatch.setattr("scripts.benchmark_native_ensemble._isolated", unavailable)
    with pytest.raises(SystemExit):
        main(["--output", str(output)])
    assert output.read_text(encoding="utf-8") == "retained\n"


@pytest.mark.usefixtures("_backend_configuration")
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
@pytest.mark.parametrize("method", ["rk4", "dopri5"])
def test_adaptive_profile_preserves_shared_controller(
    backend: str, method: str
) -> None:
    """Profiling reports actual attempts and the unchanged shared-clock policy."""
    pytest.importorskip(backend)
    from benchmarks.native_adaptive import profile_adaptive  # noqa: PLC0415

    row = profile_adaptive(backend, 2, method, 1)
    assert row["status"] == "success"
    assert (
        row["adaptive_attempted_steps"]
        == row["adaptive_accepted_steps"] + row["adaptive_rejected_steps"]
    )
    assert row["adaptive_accepted_steps"] > 0
    assert row["adaptive_rhs_evaluations"] == sum(
        row["adaptive_rhs_evaluations_per_interval"]
    )
    assert (
        sum(row["adaptive_rejected_steps_per_interval"])
        == row["adaptive_rejected_steps"]
    )
    # With no forcing: DOPRI reuses FSAL; RK4 doubles steps but not accepted starts.
    expected_rhs = (
        1 + 6 * row["adaptive_attempted_steps"]
        if method == "dopri5"
        else 10 * row["adaptive_attempted_steps"] + row["adaptive_accepted_steps"]
    )
    assert row["adaptive_rhs_evaluations"] == expected_rhs
    assert row["work_measurement_phase"] == "one separately profiled eager discovery"
    assert row["trajectory_max_absolute_error"] < 1e-5
    assert "global RMS" in row["controller_contract"]
    functions = {entry["function"] for entry in row["python_profile_rows"]}
    assert {
        "_attempt_explicit_step",
        "_error_norm",
        "propose_step_size",
        "_profile_rhs",
    } <= functions


def test_adaptive_profile_refuses_gpu_before_work() -> None:
    """CPU controller profiles cannot accidentally become CUDA measurements."""
    with pytest.raises(SystemExit):
        main(["--execution", "adaptive-profile", "--backends", "cupy"])
