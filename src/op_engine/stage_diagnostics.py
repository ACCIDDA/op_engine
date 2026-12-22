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
    """Component bounds for an opt-in functional fixed-step check.

    Bounds address the leading state axis and apply to each batch member.
    Every stage state and RHS is checked for finiteness even with no bounds.
    State bounds are inclusive; RHS bounds are strict. Neither changes the step.
    Indices and bounds are static host scalars satisfying Python's
    ``numbers.Integral`` and ``numbers.Real`` protocols, respectively;
    traced array thresholds are not supported.

    Attributes:
        lower_bounds: Unique leading-state-axis index and inclusive bound pairs.
        rhs_strict_lower_bounds: Unique leading-RHS-axis index and open bound pairs.

    Examples:
        >>> FixedStageCheckConfig(lower_bounds=((0, 0.0),)).lower_bounds
        ((0, 0.0),)
    """

    lower_bounds: tuple[tuple[int, float], ...] = ()
    rhs_strict_lower_bounds: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        """Normalize immutable, finite and uniquely indexed bounds.

        Raises:
            TypeError: If bounds are not real-valued index/threshold pairs.
            ValueError: If indices repeat or a bound is outside its domain.
        """
        for field_name, kind in (
            ("lower_bounds", "state"),
            ("rhs_strict_lower_bounds", "RHS"),
        ):
            pairs = getattr(self, field_name)
            if not isinstance(pairs, tuple):
                msg = f"{field_name} must be a tuple of (index, bound) pairs"
                raise TypeError(msg)
            normalized: list[tuple[int, float]] = []
            for item in pairs:
                if not isinstance(item, tuple) or len(item) != 2:
                    msg = f"Each {kind} lower bound must be an (index, bound) tuple"
                    raise TypeError(msg)
                index, bound = item
                if (
                    isinstance(index, bool)
                    or not isinstance(index, Integral)
                    or index < 0
                ):
                    msg = f"Lower-bound {kind} indices must be nonnegative integers"
                    raise ValueError(msg)
                if isinstance(bound, bool) or not isinstance(bound, Real):
                    msg = f"{kind} lower bounds must be finite real numbers"
                    raise TypeError(msg)
                value = float(bound)
                if not math.isfinite(value):
                    msg = f"{kind} lower bounds must be finite real numbers"
                    raise ValueError(msg)
                normalized.append((int(index), value))
            if len({index for index, _ in normalized}) != len(normalized):
                msg = f"Lower-bound {kind} indices must be unique"
                raise ValueError(msg)
            object.__setattr__(self, field_name, tuple(normalized))


class FixedStageDiagnostics(NamedTuple):
    """Native per-member flags for all evaluated stages and accepted state.

    Attributes:
        stage_states_finite: Every evaluated stage state is finite.
        stage_rhs_finite: Every evaluated stage RHS, including reused FSAL, is finite.
        stage_lower_bounds_met: Every evaluated stage state meets declared bounds.
        accepted_state_finite: The accepted endpoint is finite.
        accepted_lower_bounds_met: The accepted endpoint meets declared bounds.
        stage_rhs_domain_met: Every evaluated stage RHS meets strict bounds.
    """

    stage_states_finite: Array
    stage_rhs_finite: Array
    stage_lower_bounds_met: Array
    accepted_state_finite: Array
    accepted_lower_bounds_met: Array
    stage_rhs_domain_met: Array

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
                & self.stage_rhs_domain_met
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
