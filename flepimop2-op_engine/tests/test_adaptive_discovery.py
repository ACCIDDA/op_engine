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

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest
from op_engine import CoreSolver, ModelCore, core_solver
from op_engine.core_solver import AdaptiveConfig, DtControllerConfig, RunConfig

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
    core = ModelCore(2, 1, times)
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
