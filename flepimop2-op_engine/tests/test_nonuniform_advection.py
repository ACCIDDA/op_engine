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

"""Aging along a non-uniform continuous axis from op_system to op_engine."""

from __future__ import annotations

import numpy as np
import pytest
from flepimop2.axis import Axis, AxisCollection, ResolvedShape
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum
from scipy.linalg import expm

from flepimop2.engine.op_engine import (
    OpEngineEngineConfig,
    OpEngineFlepimop2Engine,
    SolverMethod,
    StateLayout,
)

AGES = np.asarray([0.0, 0.25, 0.5, 1.5, 3.5])
WIDTHS = np.asarray([0.25, 0.25, 0.625, 1.5, 2.0])
SPEED = 1.0
MORTALITY = 0.2
INITIAL = np.asarray([[4.0, 3.0, 2.0, 1.0, 0.5], [1.0, 0.0, 2.0, 0.0, 1.0]])
TIMES = np.linspace(0.0, 1.0, 101)


def _aging_system(
    bc: str = "absorbing", ages: np.ndarray = AGES
) -> tuple[OpSystemSystem, AxisCollection]:
    """Build mortality and unit-speed aging for two locations.

    Returns:
        The compiled system and the axes that shape its state.
    """
    labels = tuple(str(age) for age in ages)
    axes = AxisCollection({
        "loc": Axis(name="loc", kind="categorical", size=2, labels=("a", "b")),
        "age": Axis(name="age", kind="categorical", size=ages.size, labels=labels),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {"name": "loc", "coords": ["a", "b"]},
                {"name": "age", "type": "continuous", "coords": ages.tolist()},
            ],
            "state": ["X[loc, age]"],
            "equations": {"X[loc, age]": "-mortality * X[loc, age]"},
            "operators": [
                {"kind": "advection", "axis": "age", "velocity": "speed", "bc": bc}
            ],
            "initial_state": {"X[loc, age]": {"shaped": "x0", "axes": ["loc", "age"]}},
            "factorize_axes": ["loc"],
        }
    )
    return system, axes


def _parameters(axes: AxisCollection, mortality: float) -> dict[str, ParameterValue]:
    """Bind the shared initial state and rates.

    Returns:
        Provider parameter values.
    """
    return {
        "x0": ParameterValue(INITIAL, axes.resolve_shape(("loc", "age"))),
        "speed": ParameterValue(np.asarray(SPEED), ResolvedShape()),
        "mortality": ParameterValue(np.asarray(mortality), ResolvedShape()),
    }


def _reference(mortality: float) -> np.ndarray:
    """Solve the semi-discrete absorbing system with a matrix exponential.

    Returns:
        States with shape ``(time, loc, age)``.
    """
    generator = np.diag(-SPEED / WIDTHS - mortality)
    generator += np.diag(SPEED / WIDTHS[1:], k=-1)
    return np.stack([INITIAL @ expm(time * generator).T for time in TIMES])


def _states(trajectory: object) -> np.ndarray:
    """Remove the time column.

    Returns:
        States with shape ``(time, loc, age)``.
    """
    return np.asarray(trajectory)[:, 1:].reshape(TIMES.size, *INITIAL.shape)


@pytest.mark.parametrize(
    ("method", "layout"),
    [
        (SolverMethod.RK4, StateLayout.FLAT),
        (SolverMethod.RK4, StateLayout.PYTREE),
        (SolverMethod.RK4, StateLayout.BLOCK),
        (SolverMethod.IMEX_HEUN_TR, StateLayout.FLAT),
        (SolverMethod.IMEX_TRBDF2, StateLayout.FLAT),
        (SolverMethod.IMEX_ARK3, StateLayout.FLAT),
    ],
)
def test_fixed_step_aging_matches_matrix_exponential(
    method: SolverMethod,
    layout: StateLayout,
) -> None:
    """Explicit layouts and IMEX partitions share one non-uniform operator."""
    system, axes = _aging_system()
    parameters = _parameters(axes, MORTALITY)
    if layout is StateLayout.BLOCK:
        # Block execution maps over locations with JAX.
        jnp = pytest.importorskip("jax.numpy")
        parameters = {
            name: ParameterValue(jnp.asarray(parameter.value), parameter.shape)
            for name, parameter in parameters.items()
        }
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=method,
            state_layout=layout,
            block_axis="loc" if layout is StateLayout.BLOCK else None,
        ),
    )

    result = engine.run(
        system,
        TIMES,
        {},
        parameters,
        model_state=system.model_state(axes),
    )

    np.testing.assert_allclose(_states(result), _reference(MORTALITY), atol=5e-4)


def test_prepared_pytree_aging_matches_matrix_exponential() -> None:
    """Prepared structured execution uses the same non-uniform operator."""
    system, axes = _aging_system()
    parameters = _parameters(axes, MORTALITY)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.RK4, state_layout=StateLayout.PYTREE
        ),
    )

    prepared = engine.prepare(
        system, TIMES, {}, parameters, model_state=system.model_state(axes)
    )

    result = prepared.run({}, parameters)
    np.testing.assert_allclose(_states(result), _reference(MORTALITY), atol=5e-4)


@pytest.mark.parametrize("method", [SolverMethod.DOPRI5, SolverMethod.IMEX_HEUN_TR])
def test_adaptive_aging_replays_its_frozen_schedule(method: SolverMethod) -> None:
    """Discovery meets the reference and replay reproduces it exactly."""
    system, axes = _aging_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=method, adaptive=True, rtol=1e-6, atol=1e-8),
    )
    model_state = system.model_state(axes)
    parameters = _parameters(axes, MORTALITY)

    discovered = engine.run_adaptive(
        system, TIMES, {}, parameters, model_state=model_state
    )
    replayed = engine.run_adaptive(
        system,
        TIMES,
        {},
        parameters,
        model_state=model_state,
        schedule=discovered.schedule,
    )

    np.testing.assert_allclose(
        _states(discovered.trajectory), _reference(MORTALITY), atol=1e-4
    )
    np.testing.assert_array_equal(replayed.trajectory, discovered.trajectory)

    moved = AGES.copy()
    moved[-1] = 4.0
    other, other_axes = _aging_system(ages=moved)
    with pytest.raises(ValueError, match="schedule"):
        engine.run_adaptive(
            other,
            TIMES,
            {},
            parameters,
            model_state=other.model_state(other_axes),
            schedule=discovered.schedule,
        )


def test_no_outflow_aging_conserves_width_weighted_population() -> None:
    """Without mortality or outflow, each location keeps its weighted total."""
    system, axes = _aging_system(bc="reflecting")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )

    result = engine.run(
        system,
        TIMES,
        {},
        _parameters(axes, 0.0),
        model_state=system.model_state(axes),
    )

    totals = _states(result) @ WIDTHS
    np.testing.assert_allclose(
        totals, np.broadcast_to(totals[0], totals.shape), rtol=1e-12
    )
    assert not np.allclose(_states(result)[-1], INITIAL)
