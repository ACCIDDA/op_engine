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

"""Native backend/device preservation across the PyTree provider boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from array_api_compat import device
from flepimop2.axis import Axis, AxisCollection, ResolvedShape
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum
from op_engine import array_namespace
from op_engine.core_solver import AdaptiveStepSchedule

import flepimop2.engine.op_engine as provider
from flepimop2.engine.op_engine import (
    OpEngineEngineConfig,
    OpEngineFlepimop2Engine,
    SolverMethod,
    StateLayout,
)

if TYPE_CHECKING:
    from flepimop2.typing import Array


def _array(backend: str, values: object) -> Array:
    """Create a native CPU or optional CUDA array.

    Returns:
        An array on the explicitly selected backend and device.
    """
    if backend.startswith("torch"):
        torch = pytest.importorskip("torch")
        if backend == "torch-cuda" and not torch.cuda.is_available():
            pytest.skip("Torch CUDA device is unavailable")
        return torch.asarray(
            values,
            dtype=torch.float64,
            device="cuda:0" if backend == "torch-cuda" else "cpu",
        )
    if backend == "cupy":
        cupy = pytest.importorskip("cupy")
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("CuPy CUDA device is unavailable")
        return cupy.asarray(values, dtype=cupy.float64)
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    return xp.asarray(values)


def _host(value: Array, backend: str) -> np.ndarray:
    """Read test outputs outside the provider execution boundary.

    Returns:
        A NumPy view or explicit host copy of the test result.
    """
    if backend.startswith("torch"):
        return value.detach().cpu().numpy()
    if backend == "cupy":
        return value.get()
    return np.asarray(value)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch", "torch-cuda", "cupy"])
def test_native_pytree_result_preserves_device_and_values(backend: str) -> None:
    """A fixed RK4 solve returns native states and a same-device time column."""
    initial = _array(backend, [1.0, 2.0])
    rate = _array(backend, 0.1)
    axes = AxisCollection({
        "loc": Axis(name="loc", kind="categorical", size=2, labels=("a", "b")),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [{"name": "loc", "coords": ["a", "b"]}],
            "state": ["X[loc]"],
            "equations": {"X[loc]": "-rate * X[loc]"},
            "initial_state": {"X[loc]": {"shaped": "x0", "axes": ["loc"]}},
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.RK4,
            fixed_max_step=0.5,
            state_layout=StateLayout.PYTREE,
        ),
    )
    times = np.asarray([0.0, 0.5])
    result = engine.run(
        system,
        times,
        {},
        {
            "x0": ParameterValue(initial, axes.resolve_shape(("loc",))),
            "rate": ParameterValue(rate, ResolvedShape()),
        },
        model_state=system.model_state(axes),
    )
    assert array_namespace(result) is array_namespace(initial)
    assert device(result) == device(initial)
    assert result.dtype == initial.dtype
    assert result.shape == (2, 3)
    # One RK4 step for x'=-0.1*x: the fourth-order exponential polynomial.
    multiplier = 1 - 0.05 + 0.05**2 / 2 - 0.05**3 / 6 + 0.05**4 / 24
    np.testing.assert_allclose(
        _host(result, backend),
        [[0.0, 1.0, 2.0], [0.5, multiplier, 2 * multiplier]],
        rtol=2e-6,
        atol=1e-7,
    )
    # Exercise formatting independently of model packing and state extraction.
    formatted = provider._format_result(times, result[:, 1:])  # noqa: SLF001
    assert device(formatted) == device(initial)
    np.testing.assert_allclose(_host(formatted, backend), _host(result, backend))


def test_namespace_discovery_rejects_non_arrays() -> None:
    """Delegation retains the core's explicit unsupported-input failure."""
    with pytest.raises(TypeError, match="supported array objects"):
        provider._namespace_of([1.0])  # noqa: SLF001


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_adaptive_discovery_rejected_attempt_counts_by_backend(backend: str) -> None:
    """Core-driven discovery records counts; compiled JAX discovery does not yet.

    NumPy and eager Torch discovery call the core controller, whose per-interval
    counts are wrapped unchanged. JAX explicit discovery uses the provider's compiled
    controller, which documents ``rejected_attempts=None`` (#361).
    """
    if "rejected_attempts" not in AdaptiveStepSchedule.__dataclass_fields__:
        pytest.skip("installed core predates rejected-attempt counts (#356)")
    initial = _array(backend, [1.0, 2.0])
    rate = _array(backend, 0.1)
    axes = AxisCollection({
        "loc": Axis(name="loc", kind="categorical", size=2, labels=("a", "b")),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [{"name": "loc", "coords": ["a", "b"]}],
            "state": ["X[loc]"],
            "equations": {"X[loc]": "-rate * X[loc]"},
            "initial_state": {"X[loc]": {"shaped": "x0", "axes": ["loc"]}},
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.HEUN,
            adaptive=True,
            rtol=1e-6,
            atol=1e-9,
            dt_init=0.5,
            state_layout=StateLayout.PYTREE,
        ),
    )
    times = np.asarray([0.0, 0.5, 1.0])

    solution = engine.run_adaptive(
        system,
        times,
        {},
        {
            "x0": ParameterValue(initial, axes.resolve_shape(("loc",))),
            "rate": ParameterValue(rate, ResolvedShape()),
        },
        model_state=system.model_state(axes),
    )
    trajectory = solution.trajectory
    assert trajectory.dtype == initial.dtype
    decay = np.exp(-0.1 * times)
    np.testing.assert_allclose(
        _host(trajectory, backend),
        np.stack((times, decay, 2.0 * decay), axis=1),
        rtol=1e-5,
    )
    schedule = solution.schedule.step_schedule

    counts = schedule.rejected_attempts
    if backend == "jax":
        assert counts is None
        assert schedule.attempted_steps is None
    else:
        assert counts is not None
        assert len(counts) == len(times) - 1
        # The first attempt of 0.5 is far above the tolerance.
        assert all(isinstance(count, int) for count in counts)
        assert counts[0] > 0
        assert schedule.attempted_steps == tuple(
            len(steps) + count
            for steps, count in zip(schedule.step_sizes, counts, strict=True)
        )
