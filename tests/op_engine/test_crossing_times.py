"""Crossing times and derivatives against closed-form solutions."""

from __future__ import annotations

import math
import re
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pytest

from op_engine import first_crossing

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

ROOT = Path(__file__).resolve().parents[2]
CAPACITY, SEED = 2.0, 0.01


class _Backend(NamedTuple):
    name: str
    convert: Callable[[Any], Any]
    exp: Callable[[Any], Any]


@pytest.fixture(params=["numpy", "jax", "torch"])
def native(request: pytest.FixtureRequest) -> Iterator[_Backend]:
    """Supply each array library with float64 enabled.

    Yields:
        Name, array constructor and exponential function.
    """
    name = request.param
    with ExitStack() as stack:
        if name == "jax":
            jax = pytest.importorskip("jax")
            before = jax.config.jax_enable_x64
            jax.config.update("jax_enable_x64", True)  # noqa: FBT003
            stack.callback(jax.config.update, "jax_enable_x64", before)
            yield _Backend(name, jax.numpy.asarray, jax.numpy.exp)
        elif name == "torch":
            torch = pytest.importorskip("torch")
            yield _Backend(name, torch.as_tensor, torch.exp)
        else:
            yield _Backend(name, np.asarray, np.exp)


def _growth(native: _Backend, rate: Any, count: int, dtype: type = np.float64) -> Any:  # noqa: ANN401
    """Return times, a logistic curve that rises from 0.01 to 2, and its slope."""
    times = np.linspace(0.0, 10.0, count)
    grid = native.convert(times.astype(dtype))
    values = CAPACITY / (1 + (CAPACITY / SEED - 1) * native.exp(-rate * grid))
    return times, values, rate * values * (1 - values / CAPACITY)


def _exact(rate: float, level: float) -> float:
    return math.log((CAPACITY / SEED - 1) / (CAPACITY / level - 1)) / rate


LEVELS = (0.3, 0.77, 1.0, 1.41)


@pytest.mark.parametrize(("with_slopes", "order"), [(True, 4), (False, 2)])
def test_order_of_the_error(native: _Backend, order: int, *, with_slopes: bool) -> None:
    """Halving the interval divides the largest error by two to the order."""
    levels = np.linspace(0.3, 1.5, 400)
    exact = [_exact(1.1, level) for level in levels]
    errors = []
    for count in (41, 81, 161):
        times, *series = _growth(native, native.convert(np.asarray(1.1)), count)
        values, slopes = (
            native.convert(np.repeat(np.asarray(part)[:, None], 400, axis=1))
            for part in series
        )
        result = first_crossing(
            times,
            values,
            native.convert(levels),
            slopes=slopes if with_slopes else None,
        )
        assert np.asarray(result.crossed).all()
        errors.append(np.abs(np.asarray(result.time) - exact).max())
    for coarse, fine in pairwise(errors):
        assert math.log2(coarse / fine) == pytest.approx(order, abs=0.15)


@pytest.mark.parametrize(("dtype", "error"), [(np.float32, 3e-5), (np.float64, 1e-6)])
def test_falling_series_mirror_rising_ones(
    native: _Backend, dtype: type, error: float
) -> None:
    """Direction, dtype, slope and broadcasting of levels over series."""
    rate = native.convert(np.asarray(1.1, dtype=dtype))
    times, values, slopes = _growth(native, rate, 101, dtype)
    both = [
        native.convert(np.stack([np.asarray(part), 2 * np.asarray(part)], axis=-1))
        for part in (values, slopes)
    ]
    levels = native.convert(np.asarray([0.77, 2.82], dtype=dtype))
    exact = [_exact(1.1, 0.77), _exact(1.1, 1.41)]
    rising = first_crossing(times, both[0], levels, slopes=both[1])
    falling = first_crossing(
        times, -both[0], -levels, slopes=-both[1], direction="down"
    )
    for result, sign in ((rising, 1), (falling, -1)):
        assert result.time.dtype == both[0].dtype
        np.testing.assert_allclose(np.asarray(result.time), exact, atol=error)
        slope = [
            scale * 1.1 * level * (1 - level / CAPACITY)
            for scale, level in ((1, 0.77), (2, 1.41))
        ]
        np.testing.assert_allclose(
            np.asarray(result.slope), sign * np.asarray(slope), rtol=1e-4
        )
        assert np.asarray(result.crossed).all()
    wrong = first_crossing(times, both[0], levels, direction="down")
    assert not np.asarray(wrong.crossed).any()
    assert np.isnan(np.asarray(wrong.time)).all()
    assert np.isnan(np.asarray(wrong.slope)).all()


def test_the_first_crossing_is_found(native: _Backend) -> None:
    """Starting on or beyond the level is no crossing, reaching it at a node is."""
    times = np.arange(6.0)
    series = np.array([
        [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],  # the first of several
        [1.0, 2.0, -1.0, 3.0, 3.0, 3.0],  # starts above and returns
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0],  # starts at the level
        [-1.0, -1.0, 0.0, 1.0, 1.0, 1.0],  # reaches it at an output time
        [-1.0, -1.0, 0.0, -1.0, -1.0, -1.0],  # touches it there
        [-1.0, -1.0, -1.0, -1.0, -1.0, 0.0],  # at the end
        [-1.0, np.nan, 1.0, 1.0, 1.0, 1.0],  # not finite
    ]).T
    result = first_crossing(times, native.convert(series), 0.0)
    np.testing.assert_array_equal(
        np.asarray(result.time), [0.5, 2.25, np.nan, 2.0, 2.0, 5.0, np.nan]
    )
    np.testing.assert_array_equal(
        np.asarray(result.crossed), [True, True, False, True, True, True, False]
    )
    falling = first_crossing(times, native.convert(series), 0.0, direction="down")
    np.testing.assert_allclose(
        np.asarray(falling.time), [1.5, 1 + 2 / 3, *[np.nan] * 5]
    )


def test_uneven_times_and_more_dimensions(native: _Backend) -> None:
    """A cubic is reproduced exactly, so the interval length must be right."""
    times = np.array([0.0, 0.3, 1.0, 1.1, 2.5, 4.0])
    shift = np.array([[0.2, 0.9, 1.05], [1.7, 3.9, 9.0]])
    offset = times[:, None, None] - shift
    values, slopes = offset**3 + offset, 3 * offset**2 + 1
    result = first_crossing(
        times.tolist(), native.convert(values), 0.0, slopes=native.convert(slopes)
    )
    expected = np.where(shift < 4, shift, np.nan)
    np.testing.assert_allclose(np.asarray(result.time), expected, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(result.slope), np.where(shift < 4, 1.0, np.nan), atol=1e-12
    )


def test_small_slopes_keep_the_time_within_its_interval(native: _Backend) -> None:
    """The value comes from bisection, and not from a division by the slope."""
    times = np.array([0.0, 1.0, 2.0])
    values = native.convert(np.array([-1.0, -1e-30, 1e-30], dtype=np.float32))
    slopes = native.convert(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    result = first_crossing(times, values, 0.0, slopes=slopes)
    assert float(result.time) == pytest.approx(1.5)


def test_invalid_input_is_refused(native: _Backend) -> None:
    """Shapes, types and the direction."""
    values = native.convert(np.array([[0.0], [1.0]]))
    times = [0.0, 1.0]
    direction: Any = "left"
    with pytest.raises(ValueError, match="direction"):
        first_crossing(times, values, 0.5, direction=direction)
    for grid, series in ((times[:1], values[:1]), ([0.0, 1.0, 2.0], values)):
        with pytest.raises(ValueError, match="one leading row"):
            first_crossing(grid, series, 0.5)
    with pytest.raises(ValueError, match="shape of values"):
        first_crossing(times, values, 0.5, slopes=values[:, 0])
    with pytest.raises(TypeError, match="real floating"):
        first_crossing(times, native.convert(np.array([0, 1])), 0.5)


def _time(native: _Backend, rate: Any, level: Any) -> Any:  # noqa: ANN401
    times, values, slopes = _growth(native, rate, 201)
    return first_crossing(times, values, level, slopes=slopes).time


def test_jax_derivatives() -> None:
    """Forward, reverse, batched and second-order derivatives, all compiled."""
    jax = pytest.importorskip("jax")
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)  # noqa: FBT003
    try:
        native = _Backend("jax", jax.numpy.asarray, jax.numpy.exp)

        def found(point: Any) -> Any:  # noqa: ANN401
            return _time(native, point[0], point[1])

        def exact(point: Any) -> Any:  # noqa: ANN401
            odds = (CAPACITY / SEED - 1) / (CAPACITY / point[1] - 1)
            return jax.numpy.log(odds) / point[0]

        points = jax.numpy.array([[1.1, level] for level in LEVELS])
        for derivative, tolerance in (
            (jax.grad, 1e-4),
            (jax.jacfwd, 1e-4),
            (jax.hessian, 5e-3),
        ):
            np.testing.assert_allclose(
                jax.jit(jax.vmap(derivative(found)))(points),
                jax.vmap(derivative(exact))(points),
                atol=tolerance,
            )

        # A series without a crossing neither breaks nor changes the gradient.
        def bounded(rate: Any) -> Any:  # noqa: ANN401
            times, values, slopes = _growth(native, rate, 201)
            stack = jax.numpy.stack
            result = first_crossing(
                times,
                stack([values, values / 10], axis=1),
                1.0,
                slopes=stack([slopes, slopes / 10], axis=1),
            )
            return jax.numpy.where(result.crossed, result.time, 10.0).sum()

        np.testing.assert_allclose(
            jax.grad(bounded)(1.1),
            jax.grad(exact)(jax.numpy.array([1.1, 1.0]))[0],
            atol=1e-4,
        )
    finally:
        jax.config.update("jax_enable_x64", before)


@pytest.mark.parametrize("level", LEVELS)
def test_torch_derivatives(level: float) -> None:
    """Gradients and second derivatives of the eager graph."""
    torch = pytest.importorskip("torch")
    native = _Backend("torch", torch.as_tensor, torch.exp)
    point = torch.tensor([1.1, level], dtype=torch.float64, requires_grad=True)

    def exact(point: Any) -> Any:  # noqa: ANN401
        odds = (CAPACITY / SEED - 1) / (CAPACITY / point[1] - 1)
        return torch.log(odds) / point[0]

    def found(point: Any) -> Any:  # noqa: ANN401
        return _time(native, point[0], point[1])

    for order, tolerance in (("jacobian", 1e-4), ("hessian", 5e-3)):
        derivative = getattr(torch.autograd.functional, order)
        np.testing.assert_allclose(
            derivative(found, point), derivative(exact, point), atol=tolerance
        )


def test_crossing_guide_jax() -> None:
    """The documented epidemic agrees with an independent event solver."""
    jax = pytest.importorskip("jax")
    from scipy.integrate import solve_ivp  # noqa: PLC0415

    source = (ROOT / "docs/guides/crossing-times.md").read_text()
    values: dict[str, Any] = {}
    before = jax.config.jax_enable_x64
    try:
        for block in re.findall(r"```python\n(.*?)\n```", source, re.DOTALL):
            exec(block, values)  # noqa: S102 -- trusted repository source

        def duration(parameters: Any) -> np.ndarray[Any, Any]:  # noqa: ANN401
            transmission, recovery, seed = parameters

            def rhs(_time: float, state: Any) -> list[float]:  # noqa: ANN401
                infection = transmission * state[0] * state[1]
                return [-infection, infection - recovery * state[1]]

            solution = solve_ivp(
                rhs,
                (0, 120),
                [1 - seed, seed],
                events=lambda _time, state: state[1] - 0.05,
                method="DOP853",
                rtol=1e-12,
                atol=1e-13,
            )
            crossings: np.ndarray[Any, Any] = solution.t_events[0]
            return crossings

        center = np.asarray(values["parameters"])
        start, end = duration(center)
        assert float(values["start"].time) == pytest.approx(start, abs=1e-3)
        assert float(values["end"].time) == pytest.approx(end, abs=1e-3)
        assert f"from day {start:.1f} to day {end:.1f}" in source
        assert float(values["bounded"]) == float(values["start"].time)
        for index, step in enumerate(1e-2 * np.diag(center)):
            change = np.diff(duration(center + step)) - np.diff(duration(center - step))
            assert float(values["sensitivity"][index]) == pytest.approx(
                change[0] / (2 * step[index]), rel=2e-3, abs=1e-3 / center[index]
            )
    finally:
        jax.config.update("jax_enable_x64", before)


def test_jax_uses_a_compiled_loop() -> None:
    """Compiling an unrolled bisection takes hours in some transformations."""
    jax = pytest.importorskip("jax")

    def found(level: Any) -> Any:  # noqa: ANN401
        times = np.linspace(0.0, 1.0, 5)
        return first_crossing(times, jax.numpy.asarray(times), level).time

    program = jax.make_jaxpr(jax.vmap(jax.hessian(found)))(jax.numpy.ones(3))
    assert "scan[" in str(program)


def test_torch_derivatives_of_times_and_series() -> None:
    """No input loses its graph, and shifting the times shifts the crossing."""
    torch = pytest.importorskip("torch")
    times, values, slopes = (
        torch.tensor(part, dtype=torch.float64, requires_grad=True)
        for part in ([0.0, 1.0, 3.0], [-1.0, 1.0, 2.0], [2.0, 1.5, 0.5])
    )
    level = torch.tensor(0.3, requires_grad=True)  # another dtype
    result = first_crossing(times, values, level, slopes=slopes)
    result.time.backward()
    assert float(times.grad.sum()) == pytest.approx(1.0)
    assert float(level.grad) == pytest.approx(1 / float(result.slope.detach()))
    assert float(values.grad.sum()) == pytest.approx(-float(level.grad))
    assert bool((slopes.grad[:2] != 0).all())
