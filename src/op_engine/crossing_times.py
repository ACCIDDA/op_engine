"""First time at which a stored solution crosses a level, with derivatives."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

import numpy as np
from array_api_compat import device, is_jax_array, is_torch_array

from ._array import array_namespace

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ._typing import Array, Scalar


class CrossingTimes(NamedTuple):
    """First crossings, one for each series.

    Attributes:
        time: Crossing time, or NaN where ``crossed`` is false.
        crossed: Whether the level is crossed within the stored times.
        slope: Derivative of the series at the crossing, or NaN where ``crossed``
            is false. The derivative of ``time`` with respect to the level is its
            inverse, so a small slope means a sensitive time.
    """

    time: Array
    crossed: Array
    slope: Array


def _like(data: Any, value: Any) -> Any:  # noqa: ANN401
    """Convert a value to the dtype and device of the data, with its derivative.

    Returns:
        Array in the namespace of the data.
    """
    if is_torch_array(value):
        # torch.asarray would drop the derivative.
        return value.to(dtype=data.dtype, device=data.device)
    xp = array_namespace(data)
    if is_jax_array(data):
        # Traced arrays have no device, and JAX places constants itself.
        return xp.asarray(value, dtype=data.dtype)
    return xp.asarray(value, dtype=data.dtype, device=device(data))


def _constant(value: Any) -> Any:  # noqa: ANN401
    """Return the value without its derivative."""
    if is_torch_array(value):
        return value.detach()
    if is_jax_array(value):
        import jax  # noqa: PLC0415

        return jax.lax.stop_gradient(value)
    return value


def _repeat(step: Callable[[Any], Any], state: Any, count: int) -> Any:  # noqa: ANN401
    """Apply a step to constant arrays a fixed number of times.

    Returns:
        Arrays after the last step.
    """
    if is_jax_array(state[0]):
        import jax  # noqa: PLC0415

        # Compilation of the unrolled loop takes hours in some transformations.
        return jax.lax.fori_loop(0, count, lambda _index, value: step(value), state)
    for _ in range(count):
        state = step(state)
    return state


def _interpolate(nodes: list[Any], fraction: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Evaluate the cubic through two values and two slopes.

    Returns:
        Its value and its derivative.
    """
    start, end, start_slope, end_slope = nodes
    rise = end - start
    square = 3 * rise - 2 * start_slope - end_slope
    cube = start_slope + end_slope - 2 * rise
    return (
        start + fraction * (start_slope + fraction * (square + fraction * cube)),
        start_slope + fraction * (2 * square + 3 * fraction * cube),
    )


def _root(nodes: list[Any]) -> Any:  # noqa: ANN401
    """Find where the cubic leaves the negative values.

    Returns:
        Position between 0 and 1, with its derivatives up to second order.
    """
    xp = array_namespace(nodes[0])
    # Derivatives of a quotient contain the square of its divisor, which would be zero
    # in float32 for series of order 1e-20.
    size = xp.max(xp.abs(xp.stack([_constant(node) for node in nodes])), axis=0)
    nodes = [node / size for node in nodes]
    fixed = [_constant(node) for node in nodes]

    def halve(ends: Any) -> Any:  # noqa: ANN401
        low, high = ends
        middle = (low + high) / 2
        below = _interpolate(fixed, middle)[0] < 0
        return xp.where(below, middle, low), xp.where(below, high, middle)

    ends = (xp.zeros_like(fixed[0]), xp.ones_like(fixed[0]))
    count = 25 if xp.finfo(fixed[0].dtype).eps > 1e-10 else 54
    root = _constant(_repeat(halve, ends, count)[1])
    # Newton steps from the root have its derivatives, and two steps also those of
    # second order. The value stays that of the bisection.
    moved = root
    for _ in range(2):
        residual, rate = _interpolate(nodes, moved)
        usable = rate != 0
        step = residual / xp.where(usable, rate, xp.ones_like(rate))
        moved = xp.where(usable, moved - step, moved)
    return root + (moved - _constant(moved))


def _check_types(times: Any, values: Any, slopes: Any, direction: str) -> None:  # noqa: ANN401
    """Check everything except shapes.

    Raises:
        ValueError: If the direction is unknown or host times do not increase.
        TypeError: If values or slopes are not real floating arrays.
    """
    if direction not in {"up", "down"}:
        msg = f"direction must be 'up' or 'down', got {direction!r}"
        raise ValueError(msg)
    for name, array in (("values", values), ("slopes", slopes)):
        if array is not None and not array_namespace(array).isdtype(
            array.dtype, "real floating"
        ):
            msg = f"crossing {name} must have a real floating dtype"
            raise TypeError(msg)
    if isinstance(times, (list, tuple, np.ndarray)) and not (np.diff(times) > 0).all():
        msg = "times must be strictly increasing"
        raise ValueError(msg)


def first_crossing(  # noqa: PLR0914
    times: Array | Sequence[float] | np.ndarray,
    values: Array,
    level: Scalar,
    *,
    slopes: Array | None = None,
    direction: Literal["up", "down"] = "up",
) -> CrossingTimes:
    """Find when each series first crosses a level, without changing the solution.

    The crossing lies in the first interval between stored times at whose ends the
    series is on different sides of the level. There, the series is replaced by the
    cubic polynomial with the stored values and slopes, whose error is of order four
    in the interval length. Without slopes it is a straight line, with an error of
    order two. The error of the solution adds to this.

    Derivatives with respect to the values, slopes, level and times follow from the
    implicit function theorem, in forward and reverse mode, also of second order. They
    describe the first crossing found. They do not see that a parameter change can
    create an earlier crossing or remove this one.

    Args:
        times: Strictly increasing output times, with shape (times,). The order of JAX
            and PyTorch arrays is not checked.
        values: Stored series with shape (times, ...), such as a state or an
            observation. Two crossings between neighboring times are not seen, and of
            three any one can be found, so store enough times.
        level: Level to cross. A scalar, or an array that broadcasts to the shape of
            ``values`` without times.
        slopes: Time derivatives of ``values`` at the same times, from the right-hand
            side. Where the right-hand side jumps at an output time, the slope fits
            only one side, and a crossing next to it is less accurate.
        direction: ``"up"`` from below the level to the level or above, or ``"down"``
            from above the level to the level or below. A series that starts on the
            far side crosses only after it has returned.

    Returns:
        Crossing time, slope and whether there is a crossing. A series without one
        gives no derivative. At a slope of zero the derivative does not exist, and the
        returned one is zero or very large.
        The search ends at the first value or slope that is not finite, and a later
        crossing is not found, so check the solver's status first.

    Raises:
        ValueError: If shapes do not agree, there are fewer than two times, the
            direction is unknown, or ``times`` do not increase. Values or slopes that
            are not real floating arrays raise ``TypeError``.

    Examples:
        >>> import numpy as np
        >>> times = np.linspace(0.0, 4.0, 9)
        >>> decay = np.exp(-times)[:, None] * np.array([1.0, 0.01])
        >>> result = first_crossing(
        ...     times, decay, 0.1, slopes=-decay, direction="down"
        ... )
        >>> result.crossed.tolist()
        [True, False]
        >>> bool(abs(result.time[0] - np.log(10)) < 2e-4)
        True
    """
    _check_types(times, values, slopes, direction)
    xp = array_namespace(values)
    data: Any = values
    grid = _like(data, times)
    if data.ndim < 1 or data.shape[0] < 2 or grid.shape != data.shape[:1]:
        msg = "values must have one leading row for each of at least two times"
        raise ValueError(msg)
    if slopes is not None and slopes.shape != data.shape:
        msg = f"slopes must have the shape of values, {data.shape}"
        raise ValueError(msg)
    rates = None if slopes is None else _like(data, slopes)
    batch = data.shape[1:]
    sign = 1 if direction == "up" else -1
    height = sign * (data - xp.broadcast_to(_like(data, level), batch))

    integer = xp.int32 if is_jax_array(data) else xp.int64
    finite = xp.isfinite(height)
    if rates is not None:
        finite &= xp.isfinite(rates)
    failed = xp.cumulative_sum(xp.astype(~finite, integer), axis=0) > 0
    crossings = (height[:-1, ...] < 0) & (height[1:, ...] >= 0) & ~failed[1:, ...]
    crossed = xp.any(crossings, axis=0)
    # The number of intervals before the first crossing.
    started = xp.cumulative_sum(xp.astype(crossings, integer), axis=0) > 0
    index = xp.sum(xp.astype(~started, integer), axis=0)
    index = xp.where(crossed, index, xp.zeros_like(index))

    def at(array: Any, rows: Any, otherwise: float) -> Any:  # noqa: ANN401
        # Without a crossing, a value that is not finite would spoil the derivatives
        # that all series share.
        found = xp.take_along_axis(array, rows[None, ...], axis=0)[0, ...]
        return xp.where(crossed, found, xp.full_like(found, otherwise))

    flat = xp.reshape(index, (-1,))
    start_time = xp.reshape(xp.take(grid, flat, axis=0), batch)
    width = xp.reshape(xp.take(grid, flat + 1, axis=0), batch) - start_time
    nodes = [at(height, index, -1.0), at(height, index + 1, 1.0)]
    if rates is None:
        nodes += [nodes[1] - nodes[0]] * 2
    else:
        nodes += [sign * width * at(rates, rows, 1.0) for rows in (index, index + 1)]

    fraction = _root(nodes)
    slope = sign * _interpolate(nodes, fraction)[1] / width
    missing = xp.full_like(width, xp.nan)
    return CrossingTimes(
        cast("Array", xp.where(crossed, start_time + width * fraction, missing)),
        cast("Array", crossed),
        cast("Array", xp.where(crossed, slope, missing)),
    )


__all__ = ["CrossingTimes", "first_crossing"]
