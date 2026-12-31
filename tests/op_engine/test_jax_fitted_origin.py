"""Shifted-origin convention, values and gradients from the published guide."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

if TYPE_CHECKING:
    from collections.abc import Iterator

GUIDE = Path(__file__).resolve().parents[2] / "docs/guides/fitted-origin.md"
BLOCKS = re.findall(r"```python\n(.*?)\n```", GUIDE.read_text(), re.DOTALL)
ORIGIN = 1.5


@pytest.fixture(scope="module")
def guide() -> Iterator[dict[str, Any]]:
    """Execute the engine blocks in one namespace, with JAX in float64.

    Yields:
        The guide's namespace.
    """
    jax = pytest.importorskip("jax")
    previous = jax.config.jax_enable_x64
    namespace: dict[str, Any] = {}
    for block in BLOCKS[:2]:
        exec(block, namespace)  # noqa: S102 -- trusted complete repository source
    jax.config.update("jax_enable_x64", True)  # noqa: FBT003
    yield namespace
    jax.config.update("jax_enable_x64", previous)


def _derivative(time: float, state: np.ndarray) -> np.ndarray:
    target, infected, virus = state
    infection = 8.0 * target * virus
    production = 20.0 * np.exp(-0.1 * time) * infected
    return np.asarray([-infection, infection - infected, production - 20.0 * virus])


def _reference(origin: float, time: float) -> np.ndarray:
    """Integrate the guide's model independently in calendar time.

    Returns:
        State at ``time`` when the initial state applies at ``origin``.
    """
    solution = solve_ivp(
        _derivative,
        (origin, time),
        [1.0, 0.0, 1e-3],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    return np.asarray(solution.y[:, -1])


def _reference_slope(origin: float, time: float) -> np.ndarray:
    """Differentiate the independent solution by centred differences.

    Returns:
        Derivative of the state at ``time`` with respect to ``origin``.
    """
    step = 1e-4
    later, earlier = _reference(origin + step, time), _reference(origin - step, time)
    return (later - earlier) / (2 * step)


def _check_convention(states: Any, gradient: Any, times: Any, tolerance: float) -> None:  # noqa: ANN401
    """Compare with an independent solution and its derivative in the origin."""
    values = np.asarray(states)[..., 0]
    slopes = np.asarray(gradient)[..., 0]
    np.testing.assert_array_equal(values[0], [1.0, 0.0, 1e-3])
    np.testing.assert_array_equal(slopes[0], 0.0)
    for index in range(1, len(times)):
        time = float(times[index])
        np.testing.assert_allclose(
            values[index], _reference(ORIGIN, time), rtol=0, atol=tolerance
        )
        np.testing.assert_allclose(
            slopes[index], _reference_slope(ORIGIN, time), rtol=0, atol=20 * tolerance
        )


def test_fixed_steps_follow_the_convention(guide: dict[str, Any]) -> None:
    """Values, flags and exact derivatives hold on both sides of the origin."""
    np.testing.assert_array_equal(guide["after_origin"], [False, True, True, True])
    _check_convention(guide["states"], guide["origin_gradient"], guide["times"], 1e-6)


def test_origin_gradient_matches_finite_differences(guide: dict[str, Any]) -> None:
    """Forward and reverse derivatives equal centred differences of the solve."""
    jax, solve = guide["jax"], guide["solve_from_origin"]
    times, fractions = guide["times"], guide["fractions"]

    def total(origin: Any) -> Any:  # noqa: ANN401
        states, observed = solve(origin, times, fractions)
        return (states[:, 2, 0] * observed).sum()

    step = 1e-5
    difference = (total(ORIGIN + step) - total(ORIGIN - step)) / (2 * step)
    assert float(jax.grad(total)(ORIGIN)) == pytest.approx(float(difference), rel=1e-7)
    assert float(jax.jacfwd(total)(ORIGIN)) == pytest.approx(
        float(difference), rel=1e-7
    )


def test_output_at_the_origin_is_the_initial_state(guide: dict[str, Any]) -> None:
    """The tie is flagged as observed and has the documented zero derivative."""
    jax, solve = guide["jax"], guide["solve_from_origin"]
    times, fractions = guide["times"], guide["fractions"]
    origin = float(times[1])
    states, observed = solve(origin, times, fractions)
    np.testing.assert_array_equal(observed, [False, True, True, True])
    np.testing.assert_array_equal(states[1], guide["initial"])
    gradient = jax.jacfwd(lambda tau: solve(tau, times, fractions)[0])(origin)
    np.testing.assert_array_equal(gradient[1], 0.0)


def test_every_output_before_the_origin(guide: dict[str, Any]) -> None:
    """A model that never starts returns finite placeholders and derivatives."""
    jax, solve = guide["jax"], guide["solve_from_origin"]
    times, fractions = guide["times"], guide["fractions"]
    states, observed = solve(10.0, times, fractions)
    assert not np.any(observed)
    np.testing.assert_array_equal(
        states, np.broadcast_to(guide["initial"], states.shape)
    )
    gradient = jax.grad(lambda tau: solve(tau, times, fractions)[0].sum())(10.0)
    assert float(gradient) == 0.0


def test_one_compiled_solve_serves_units_with_different_times(
    guide: dict[str, Any],
) -> None:
    """Batched origins and times equal separate solves."""
    jax, solve = guide["jax"], guide["solve_from_origin"]
    fractions = guide["fractions"]
    origins = np.asarray([0.2, 1.5, 3.5])
    times = np.asarray([
        [1.0, 2.0, 4.0, 5.0],
        [1.0, 3.0, 4.0, 6.0],
        [1.0, 2.0, 3.0, 7.0],
    ])
    batched, _ = jax.vmap(lambda tau, t: solve(tau, t, fractions))(origins, times)
    for index, origin in enumerate(origins):
        single, _ = solve(origin, jax.numpy.asarray(times[index]), fractions)
        np.testing.assert_allclose(batched[index], single, rtol=1e-12, atol=1e-15)


def test_recorded_fractions_move_with_the_origin(guide: dict[str, Any]) -> None:
    """A mesh recorded nearby keeps its accuracy and has the exact derivative."""
    times = np.asarray(guide["times"])
    replayed = np.asarray(guide["replayed"])[..., 0]
    for index, time in enumerate(times):
        np.testing.assert_allclose(
            replayed[index], _reference(0.6, float(time)), rtol=0, atol=1e-6
        )
    gradient = guide["jax"].jacfwd(
        lambda tau: guide["solve_from_origin"](
            tau, guide["times"], guide["recorded"], method="dopri5"
        )[0]
    )(0.6)
    np.testing.assert_allclose(
        gradient[-1, :, 0], _reference_slope(0.6, 6.0), rtol=0, atol=2e-5
    )


def test_diffrax_uses_the_same_convention(guide: dict[str, Any]) -> None:
    """Clamped save times reproduce the engine's values and derivatives."""
    pytest.importorskip("diffrax")
    exec(BLOCKS[2], guide)  # noqa: S102 -- trusted complete repository source
    _check_convention(
        guide["diffrax_states"], guide["diffrax_gradient"], guide["times"], 2e-6
    )
    jax, solve, times = guide["jax"], guide["diffrax_from_origin"], guide["times"]
    np.testing.assert_array_equal(solve(ORIGIN, times)[1], [False, True, True, True])
    origin = float(times[1])
    states, observed = solve(origin, times)
    np.testing.assert_array_equal(observed, [False, True, True, True])
    np.testing.assert_array_equal(states[1], guide["initial"])
    gradient = jax.jacrev(lambda tau: solve(tau, times)[0])(origin)
    np.testing.assert_array_equal(gradient[1], 0.0)
    assert np.any(np.asarray(gradient[2]) != 0.0)
