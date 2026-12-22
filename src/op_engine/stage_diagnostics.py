"""Native validity records for functional fixed explicit steps.

These checks inspect evaluated Runge--Kutta stages and the accepted endpoint.
They do not inspect the continuous trajectory between evaluations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, NamedTuple, cast

if TYPE_CHECKING:
    from ._typing import Array


@dataclass(frozen=True, slots=True)
class FixedStageCheckConfig:
    """Component lower bounds for an opt-in functional fixed-step check.

    Bounds address the leading state axis and apply to each batch member.
    Every stage state and RHS is checked for finiteness even with no bounds.
    Bounds are inclusive and never change the state or solver step.
    Indices and bounds are static host scalars satisfying Python's
    ``numbers.Integral`` and ``numbers.Real`` protocols, respectively;
    traced array thresholds are not supported.

    Attributes:
        lower_bounds: Unique leading-state-axis index and inclusive bound pairs.

    Examples:
        >>> FixedStageCheckConfig(lower_bounds=((0, 0.0),)).lower_bounds
        ((0, 0.0),)
    """

    lower_bounds: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        """Normalize immutable, finite and uniquely indexed bounds.

        Raises:
            TypeError: If bounds are not real-valued index/threshold pairs.
            ValueError: If indices repeat or a bound is outside its domain.
        """
        if not isinstance(self.lower_bounds, tuple):
            msg = "lower_bounds must be a tuple of (state index, bound) pairs"
            raise TypeError(msg)
        normalized: list[tuple[int, float]] = []
        for item in self.lower_bounds:
            if not isinstance(item, tuple) or len(item) != 2:
                msg = "Each lower bound must be an (index, bound) tuple"
                raise TypeError(msg)
            index, bound = item
            if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
                msg = "Lower-bound state indices must be nonnegative integers"
                raise ValueError(msg)
            if isinstance(bound, bool) or not isinstance(bound, Real):
                msg = "Lower bounds must be finite real numbers"
                raise TypeError(msg)
            value = float(bound)
            if not math.isfinite(value):
                msg = "Lower bounds must be finite real numbers"
                raise ValueError(msg)
            normalized.append((int(index), value))
        if len({index for index, _ in normalized}) != len(normalized):
            msg = "Lower-bound state indices must be unique"
            raise ValueError(msg)
        object.__setattr__(self, "lower_bounds", tuple(normalized))


class FixedStageDiagnostics(NamedTuple):
    """Native per-member flags for all evaluated stages and accepted state.

    Attributes:
        stage_states_finite: Every evaluated stage state is finite.
        stage_rhs_finite: Every evaluated stage RHS, including reused FSAL, is finite.
        stage_lower_bounds_met: Every evaluated stage state meets declared bounds.
        accepted_state_finite: The accepted endpoint is finite.
        accepted_lower_bounds_met: The accepted endpoint meets declared bounds.
    """

    stage_states_finite: Array
    stage_rhs_finite: Array
    stage_lower_bounds_met: Array
    accepted_state_finite: Array
    accepted_lower_bounds_met: Array

    @property
    def valid(self) -> Array:
        """Conjoin all native flags without extracting a host Boolean."""
        return cast(
            "Array",
            (
                cast("Any", self.stage_states_finite)
                & self.stage_rhs_finite
                & self.stage_lower_bounds_met
                & self.accepted_state_finite
                & self.accepted_lower_bounds_met
            ),
        )


class CheckedFixedStep(NamedTuple):
    """Unchanged numerical step outputs with separate native validity flags.

    Attributes:
        state: Accepted numerical endpoint, unchanged from the ordinary step.
        first_stage: Optional FSAL derivative for the next step.
        diagnostics: Native per-batch flags for evaluated stages and endpoint.
    """

    state: Array
    first_stage: Array | None
    diagnostics: FixedStageDiagnostics
