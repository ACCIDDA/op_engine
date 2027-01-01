# op_engine/src/op_engine/core_solver.py
"""Deterministic time stepping for structured dynamics and field/operator systems.

This solver advances a :class:`op_engine.model_core.ModelCore` instance over its
configured time grid. In the updated semantics, ModelCore.time_grid is treated
as *output times*: the times at which the user wants a stored solution state.

Between consecutive output times, the solver may take either:
- one or more fixed steps bounded by ``RunConfig.fixed_max_step``
  (adaptive=False), or
- multiple internal adaptive substeps that land exactly on t_{i+1} (adaptive=True).

Supported methods (keyword `method=`):
    - "euler":        Explicit Euler (order 1), adaptive via step-doubling.
    - "heun":         Explicit Heun / RK2 (order 2), embedded Euler estimator.
    - "rk4":          Classic explicit Runge--Kutta (order 4).
    - "dopri5":       Dormand--Prince 5(4), embedded adaptive estimator.
    - "imex-euler":   IMEX Euler: explicit Euler on F(t,y), implicit Euler on A.
                      Adaptive via step-doubling (IMEX step-doubling).
    - "imex-heun-tr": IMEX Heun-Trapezoidal: Heun on F, trapezoidal/CN on A.
                      Adaptive via step-doubling of the complete split step.
    - "imex-trbdf2":  IMEX TR-BDF2 (order 2), adaptive via step-doubling.
    - "imex-ark3":    ARS(4,4,3) additive Runge--Kutta with embedded order 2.
    - "implicit-euler": One-linearization Euler approximation (order 1).
    - "trapezoidal": One-linearization trapezoidal approximation (order 2).
    - "bdf2":        One-linearization BDF2 approximation (order 2).
    - "ros2":        L-stable Rosenbrock-W 2(1).
    - "sdirk2":      L-stable Alexander SDIRK2 with full nonlinear stages.

IMEX structure:
    We assume a split system:
        y' = A(t,y) y + F(t,y)
    where F is provided by rhs_func(t, y), and A is represented by linear operators
    applied along a single tensor axis. Operators may be:
        - None (no supplied implicit split operator), or
        - provided as tuples (predictor?, L, R), or
        - provided as factories depending on dt, stage-scale, and context.

Operator application:
    Operators act along a configured axis (default "state"). All other axes are
    batched. The solve form is:
        L @ y_next = R @ x
    optionally with a preprocessing predictor:
        x_tilde = predictor @ x

Non-uniform dt:
    - Explicit methods naturally support non-uniform dt.
    - Implicit/IMEX methods require operator factories whenever dt varies across
      steps (non-uniform output grid or adaptive stepping), because L/R depend on dt.

Performance hygiene:
    - NumPy paths retain preallocated scratch arrays and in-place operations.
    - Immutable namespaces use functional stepping operations.
    - Dense implicit solves use Array-API linalg; sparse adapters cache factors.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, fields
from functools import wraps
from itertools import pairwise
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    cast,
)

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import (
    csc_array,
    csc_matrix,
    csr_array,
    csr_matrix,
    identity,
    issparse,
)

from ._additive_runge_kutta import (
    ADDITIVE_RUNGE_KUTTA_TABLEAUS,
    AdditiveRungeKuttaTableau,
    evaluate_additive_runge_kutta,
)
from ._array import array_namespace as _namespace_of
from ._forcing import _ForcingSchedule
from ._multistep import (
    BDF2,
    MultistepHistory,
    evaluate_linearly_implicit_bdf,
    select_multistep_tableau,
)
from ._rosenbrock import ROSENBROCK_W_TABLEAUS, RosenbrockWTableau
from ._rosenbrock import evaluate_rosenbrock_w as evaluate_rosenbrock_w_tableau
from ._runge_kutta import (
    EXPLICIT_TABLEAUS,
    ExplicitRungeKuttaTableau,
    evaluate_explicit_runge_kutta,
)
from ._sdirk import (
    SDIRK2_ALEXANDER,
    SdirkStepAttempt,
    attempt_sdirk_step,
    evaluate_sdirk_step,
)
from ._typing import Array, Scalar
from .impulses import StateImpulse, _ImpulseSchedule
from .linear_operator import ActionOperator, ApplicableOperator
from .loop_ops import LoopAdapter, get_loop_adapter
from .matrix_ops import (
    StageOperatorContext,
    _is_registered_operator,
    build_implicit_euler_operators,
    build_trapezoidal_operators,
    implicit_solve,
)
from .newton_krylov import NewtonKrylovSolver
from .nonlinear_solver import (
    DenseNewtonSolver,
    NewtonConfig,
    NonlinearConvergenceError,
    NonlinearSolveDiagnostics,
    NonlinearSolver,
    NonlinearSolveResult,
)
from .stage_diagnostics import (
    CheckedFixedStep,
    FixedStageCheckConfig,
    FixedStageDiagnostics,
)
from .state_diagnostics import (
    OutputStateCheckConfig,
    OutputStateDiagnostics,
    _OutputStateMonitor,
)

if TYPE_CHECKING:
    from .model_core import ModelCore


# =============================================================================
# Errors / messages
# =============================================================================

_OPERATORS_ERROR_MSG = "operators must be a 2-tuple (L,R) or 3-tuple (predictor,L,R)"
_RHS_SHAPE_ERROR_MSG = "rhs shape {actual} does not match expected {expected}"
_OPERATOR_AXIS_LEN_ERROR_MSG = (
    "Operator axis length {axis_len} does not match operator size {op_size}"
)
_UNKNOWN_METHOD_ERROR_MSG = "Unknown method: {method}"
_MISSING_OPERATORS_ERROR_MSG = "Method '{method}' requires operators (or factories)"
_FACTORY_REQUIRED_ERROR_MSG = (
    "Method '{method}' with variable dt requires a StageOperatorFactory (callable) "
    "for operators; static tuples are invalid because L/R depend on dt."
)
_TOO_MANY_REJECTS_ERROR_MSG = "Too many rejected steps while advancing to output time"
_DT_UNDERFLOW_ERROR_MSG = "dt fell below dt_min while advancing to output time"
_MAX_STEPS_ERROR_MSG = "Exceeded max_steps while advancing to output time"
_TIME_GRID_INCREASING_ERROR_MSG = "time_grid must be strictly increasing"
_GAMMA_RANGE_ERROR_MSG = "For imex-trbdf2, gamma must be in (0, 1)"
_INTERNAL_ERROR_OP_AXIS_MSG = "Internal error: operator axis not resolved"
_INTERNAL_ERROR_GAMMA_MSG = "Internal error: gamma was not resolved for imex-trbdf2"
_INTERNAL_ERROR_ERR_OUT_MSG = "Internal error: err_out is required for this step"
_UNSUPPORTED_OPERATOR_TYPE_MSG = (
    "Unsupported operator type for current backend. "
    "Expected numpy.ndarray, a two-dimensional SciPy CSR/CSC matrix/array, "
    "or a registered operator."
)
_NUMPY_ARRAY_ERROR_MSG = "This solver path requires a NumPy ndarray; got {type_name}."
_SCHEDULE_TIME_GRID_ERROR_MSG = (
    "Adaptive schedule output_times must match the ModelCore time_grid"
)
_FIXED_MAX_STEP_ERROR_MSG = "fixed_max_step must be finite and positive when provided"
_FIXED_STEP_MODE_ERROR_MSG = (
    "fixed_max_step is supported only for fixed-step explicit methods"
)
_MAX_FIXED_STEPS_PER_INTERVAL = 1_000_000


# =============================================================================
# Type aliases / protocols
# =============================================================================

RHSFunction = Callable[..., Array]
JacobianFunction = Callable[..., "OperatorLike"]
FullRhsJacobianFunction = Callable[[float, Array], Array]
FullRhsJvpFunction = Callable[[float, Array, Array], Array]
MethodName = Literal[
    "euler",
    "heun",
    "rk4",
    "dopri5",
    "imex-euler",
    "imex-heun-tr",
    "imex-trbdf2",
    "imex-ark3",
    "implicit-euler",
    "trapezoidal",
    "bdf2",
    "ros2",
    "sdirk2",
]

_METHOD_ALIASES: dict[str, MethodName] = {
    "cn": "trapezoidal",
    "crank-nicolson": "trapezoidal",
    "trap": "trapezoidal",
    "rosenbrock": "ros2",
    "rosenbrock-w": "ros2",
    "dormand-prince": "dopri5",
    "dormand-prince-5(4)": "dopri5",
    "rk45": "dopri5",
    "runge-kutta-4": "rk4",
    "sdirk": "sdirk2",
    "alexander-sdirk2": "sdirk2",
    "imex-ars443": "imex-ark3",
    "ars443": "imex-ark3",
}
_ALLOWED_METHODS: tuple[MethodName, ...] = (
    "euler",
    "heun",
    "rk4",
    "dopri5",
    "imex-euler",
    "imex-heun-tr",
    "imex-trbdf2",
    "imex-ark3",
    "implicit-euler",
    "trapezoidal",
    "bdf2",
    "ros2",
    "sdirk2",
)
_EXPLICIT_METHODS = frozenset({"euler", "heun", "rk4", "dopri5"})
# Controller orders of the methods whose RHS callback is the complete derivative.
_CONTROLLER_ORDERS: Mapping[str, int] = {
    "euler": 1,
    "heun": 1,
    "rk4": 4,
    "dopri5": 4,
    "implicit-euler": 1,
    "trapezoidal": 2,
    "bdf2": 2,
    "ros2": 1,
    "sdirk2": 2,
}


_ScanCarry: TypeAlias = tuple[Array, Array | None]
# The step returns the new state, or ``(state, record)`` with ``has_record``.
_ScanStep: TypeAlias = Callable[
    [_ScanCarry, tuple[Scalar, Scalar]], tuple[_ScanCarry, Any]
]


def _join_records(xp: Any, first: Any, remaining: Any) -> Any:  # noqa: ANN401
    """Append stacked step records to the first, flattening the step axis.

    Both trees hold arrays, ``None`` and nested named tuples.

    Returns:
        Record whose leading axes run over all steps, as in an unrolled run.
    """
    if first is None:
        return None
    if isinstance(first, tuple):
        pairs = zip(first, remaining, strict=True)
        return cast("Any", type(first))(*(_join_records(xp, *pair) for pair in pairs))
    # ``xp`` comes from the state: remat can return constant fields as NumPy arrays.
    return xp.concat((xp.reshape(first, (-1,)), xp.reshape(remaining, (-1,))), axis=0)


def _scan_output_rows(  # noqa: PLR0913, PLR0914
    adapter: LoopAdapter,
    step: _ScanStep,
    initial: Array,
    mesh: tuple[Sequence[float], Sequence[float]],
    output_indices: Sequence[int],
    *,
    has_record: bool = False,
) -> tuple[Array, Any]:
    """Scan a static mesh, returning the initial and output-boundary states.

    The first step runs outside the scan so an FSAL cache has an array
    structure. With ``adapter.update`` the carry holds one row per output and
    every step overwrites its output interval's row, so the interval's last
    step remains. State-sized forward storage then depends on the save grid;
    the time, size and slot inputs stay O(N). Other adapters stack and gather
    steps.

    With ``has_record``, ``step`` also returns a small record that is kept for
    every step.

    Returns:
        Trajectory with the initial state followed by one row per output, and
        the joined step records or ``None``.
    """

    def split(output: Any) -> tuple[Array, Any]:  # noqa: ANN401
        return output if has_record else (output, None)

    xp = _namespace_of(initial)
    times = xp.asarray(mesh[0], dtype=initial.dtype)
    steps = xp.asarray(mesh[1], dtype=initial.dtype)
    n_steps = len(mesh[1])
    carry, output = step((initial, None), (times[0], steps[0]))
    first, record = split(output)
    head = xp.expand_dims(initial, axis=0)
    if adapter.update is None:
        tail = xp.expand_dims(first, axis=0)
        if n_steps > 1:
            _final, stacked = adapter.scan(step, carry, (times[1:], steps[1:]))
            remaining, records = split(stacked)
            tail = xp.concat((tail, remaining), axis=0)
            record = _join_records(xp, record, records)
        outputs = tail[xp.asarray(output_indices, dtype=xp.int32)]
        return cast("Array", xp.concat((head, outputs), axis=0)), record
    update = adapter.update
    # Step i belongs to the first output whose final step index is >= i.
    slots = xp.asarray(
        np.searchsorted(output_indices, np.arange(n_steps)), dtype=xp.int32
    )
    # Rows take the stepped state's dtype; the initial row promotes as before.
    rows = xp.zeros_like(
        xp.broadcast_to(
            xp.expand_dims(first, axis=0), (len(output_indices), *first.shape)
        )
    )
    rows = update(rows, slots[0], first)

    def overwrite(
        state: tuple[_ScanCarry, Array], item: tuple[Scalar, Scalar, Array]
    ) -> tuple[tuple[_ScanCarry, Array], Any]:
        inner, buffer = state
        time, dt, slot = item
        inner, output = step(inner, (time, dt))
        row, step_record = split(output)
        return (inner, update(buffer, slot, row)), step_record

    if n_steps > 1:
        (_final, rows), records = adapter.scan(
            overwrite, (carry, rows), (times[1:], steps[1:], slots[1:])
        )
        record = _join_records(xp, record, records)
    return cast("Array", xp.concat((head, rows), axis=0)), record


def _normalize_method(method: str) -> MethodName:
    """Normalize and validate a user-provided method string.

    Returns:
        Canonical method name.

    Raises:
        ValueError: If the method is unknown.
    """
    method_norm = str(method).strip().lower()
    method_norm = _METHOD_ALIASES.get(method_norm, cast("MethodName", method_norm))
    if method_norm not in _ALLOWED_METHODS:
        raise ValueError(_UNKNOWN_METHOD_ERROR_MSG.format(method=method))
    return method_norm


class OperatorLike(Protocol):
    """Minimal operator interface required by CoreSolver.

    Implementations are expected to behave like 2D linear operators suitable for
    implicit_solve(L, R, rhs2d). Only shape is required for validation.
    """

    @property
    def shape(self) -> tuple[int, ...]:
        """Operator shape."""
        ...


class PredictorLike(Protocol):
    """Minimal predictor interface required by CoreSolver.

    The predictor is an optional preprocessing operator applied as:
        rhs2d = predictor @ rhs2d
    """

    def __matmul__(self, other: Array) -> Array:
        """Apply the predictor to a 2D array."""
        ...


CoreOperators2 = tuple[OperatorLike, OperatorLike]
CoreOperators3 = tuple[PredictorLike, OperatorLike, OperatorLike]
CoreOperators = CoreOperators2 | CoreOperators3
StageOperatorFactory = Callable[[float, float, StageOperatorContext], CoreOperators]

# What the current (NumPy/SciPy) implicit_solve backend actually accepts.
ScipyOperator: TypeAlias = (
    NDArray[np.floating]
    | csr_matrix
    | csc_matrix
    | csr_array
    | csc_array
    | ApplicableOperator
)


# =============================================================================
# Configuration dataclasses
# =============================================================================


@dataclass(slots=True, frozen=True)
class DtControllerConfig:
    """Configuration for adaptive timestep control.

    Attributes:
        dt_min: Minimum allowed dt.
        dt_max: Maximum allowed dt.
        safety: Safety factor applied to dt updates.
        fac_min: Minimum multiplicative change factor.
        fac_max: Maximum multiplicative change factor.
    """

    dt_min: float = 0.0
    dt_max: float = float("inf")
    safety: float = 0.9
    fac_min: float = 0.2
    fac_max: float = 5.0

    def __post_init__(self) -> None:
        """Validate static timestep-controller parameters.

        Raises:
            ValueError: If any controller parameter is outside its valid range.
        """
        if not np.isfinite(self.dt_min) or self.dt_min < 0.0:
            msg = "dt_min must be finite and non-negative"
            raise ValueError(msg)
        if np.isnan(self.dt_max) or self.dt_max <= 0.0:
            msg = "dt_max must be positive and not NaN"
            raise ValueError(msg)
        if self.dt_max < self.dt_min:
            msg = "dt_max must be greater than or equal to dt_min"
            raise ValueError(msg)
        if not np.isfinite(self.safety) or self.safety <= 0.0:
            msg = "safety must be finite and positive"
            raise ValueError(msg)
        if not np.isfinite(self.fac_min) or self.fac_min <= 0.0:
            msg = "fac_min must be finite and positive"
            raise ValueError(msg)
        if not np.isfinite(self.fac_max) or self.fac_max <= 0.0:
            msg = "fac_max must be finite and positive"
            raise ValueError(msg)
        if self.fac_max < self.fac_min:
            msg = "fac_max must be greater than or equal to fac_min"
            raise ValueError(msg)


@dataclass(slots=True, frozen=True)
class AdaptiveConfig:
    """Configuration for adaptive stepping.

    Attributes:
        rtol: Relative tolerance.
        atol: Absolute tolerance (scalar or array-like).
        dt_init: Optional first step size of the run. If ``None``, it is
            estimated from the right-hand side with ``initial_step_size``.
            IMEX methods, whose right-hand side omits the operator, start from
            the first output interval instead. Later intervals continue from
            the controller's last proposal.
        max_reject: Maximum number of rejected attempts per accepted step.
        max_steps: Maximum number of internal substeps per output interval.
    """

    rtol: float = 1e-6
    atol: float | Array = 1e-9
    dt_init: float | None = None
    max_reject: int = 25
    max_steps: int = 1_000_000

    def __post_init__(self) -> None:
        """Validate static adaptive-step parameters without coercing arrays.

        Raises:
            ValueError: If any static adaptive parameter is invalid.
        """
        if not np.isfinite(self.rtol) or self.rtol < 0.0:
            msg = "rtol must be finite and non-negative"
            raise ValueError(msg)

        if isinstance(self.atol, (float, int, np.floating, np.integer)):
            if not np.isfinite(self.atol) or self.atol < 0.0:
                msg = "scalar atol must be finite and non-negative"
                raise ValueError(msg)
        elif isinstance(self.atol, np.ndarray) and (
            not np.all(np.isfinite(self.atol)) or np.any(self.atol < 0.0)
        ):
            msg = "NumPy atol values must be finite and non-negative"
            raise ValueError(msg)

        if self.dt_init is not None and (
            not np.isfinite(self.dt_init) or self.dt_init <= 0.0
        ):
            msg = "dt_init must be finite and positive when provided"
            raise ValueError(msg)
        if (
            not isinstance(self.max_reject, Integral)
            or isinstance(self.max_reject, bool)
            or self.max_reject < 1
        ):
            msg = "max_reject must be a positive integer"
            raise ValueError(msg)
        if (
            not isinstance(self.max_steps, Integral)
            or isinstance(self.max_steps, bool)
            or self.max_steps < 1
        ):
            msg = "max_steps must be a positive integer"
            raise ValueError(msg)


class AdaptiveScheduleProvenance(NamedTuple):
    """Static compatibility fields and descriptive adaptive-discovery metadata.

    Backend, dtype, discovery controls, and reference regime are descriptive.
    Replay checks method, state layout, relevant operator/kernel settings, and
    the caller's structural model identity. Callback semantics are not inferred.
    """

    method: str
    state_shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    operator_axis: int | None
    gamma: float | None
    nonlinear_signature: tuple[str, ...]
    discovery_settings: tuple[tuple[str, str], ...]
    array_namespace: str
    dtype: str
    model_id: str | None
    reference_regime: str | None
    forcing_breakpoints: tuple[float, ...] = ()
    impulse_signature: tuple[tuple[float, str | None], ...] = ()


def _discovery_work_counts(
    counts: Sequence[int] | None, interval_count: int, *, label: str
) -> tuple[int, ...] | None:
    """Normalize optional per-interval discovery work counts.

    Returns:
        Integer counts, or ``None`` when counts were not recorded.

    Raises:
        TypeError: If a count is not an integer.
        ValueError: If a count is negative or the number of counts differs
            from the number of output intervals.
    """
    if counts is None:
        return None
    values = tuple(counts)
    if any(
        not isinstance(count, Integral) or isinstance(count, bool) for count in values
    ):
        msg = f"{label} must contain integers"
        raise TypeError(msg)
    if any(count < 0 for count in values):
        msg = f"{label} must be non-negative"
        raise ValueError(msg)
    if len(values) != interval_count:
        msg = f"{label} must contain one count per output interval"
        raise ValueError(msg)
    return tuple(int(count) for count in values)


@dataclass(slots=True, frozen=True)
class AdaptiveStepSchedule:
    """Accepted step sizes for replaying one adaptive solve.

    The schedule records controller decisions, not array values. Replaying it
    therefore uses the same numerical kernels and active Array-API namespace as
    a live solve while keeping loop lengths and step sizes static.

    Attributes:
        output_times: Output grid used to create the schedule.
        step_sizes: Accepted internal step sizes for each output interval.
        provenance: Optional producing method/layout/configuration metadata.
            None retains manually constructed/legacy mesh compatibility.
        rejected_attempts: Optional rejected step attempts for each output
            interval, recorded by live adaptive discovery. None means the
            count was not recorded. Replay ignores this descriptive field,
            and it does not take part in equality or hashing.
        rhs_evaluations: Optional solver-issued RHS callback invocations per
            output interval during discovery, including startup probes and
            rejected attempts. IMEX counts only its explicit RHS callback.
            Derivative/operator callbacks are excluded. None means unrecorded
            or outside the qualified eager counting boundary. Replay retains
            producing-discovery counts; they are not replay work or identity.
    """

    output_times: tuple[float, ...]
    step_sizes: tuple[tuple[float, ...], ...]
    provenance: AdaptiveScheduleProvenance | None = None
    rejected_attempts: tuple[int, ...] | None = field(default=None, compare=False)
    rhs_evaluations: tuple[int, ...] | None = field(default=None, compare=False)

    @property
    def attempted_steps(self) -> tuple[int, ...] | None:
        """Accepted plus rejected step attempts per output interval, if recorded."""
        if self.rejected_attempts is None:
            return None
        return tuple(
            len(steps) + rejected
            for steps, rejected in zip(
                self.step_sizes, self.rejected_attempts, strict=True
            )
        )

    def __setstate__(self, state: Sequence[object]) -> None:
        """Restore pickled state, defaulting fields absent from older records."""
        names = (
            "output_times",
            "step_sizes",
            "provenance",
            "rejected_attempts",
            "rhs_evaluations",
        )
        values = (*tuple(state), *(None,) * (len(names) - len(state)))
        for name, value in zip(names, values, strict=True):
            object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        """Normalize and validate the recorded mesh.

        Raises:
            TypeError: If provenance or discovery work counts have the wrong
                type.
            ValueError: If times, step sizes or discovery work counts do not
                define a valid mesh record.
        """
        if self.provenance is not None and not isinstance(
            self.provenance, AdaptiveScheduleProvenance
        ):
            msg = "schedule provenance must be an AdaptiveScheduleProvenance or None"
            raise TypeError(msg)
        output_times = tuple(float(value) for value in self.output_times)
        step_sizes = tuple(
            tuple(float(step_size) for step_size in interval)
            for interval in self.step_sizes
        )
        object.__setattr__(self, "output_times", output_times)
        object.__setattr__(self, "step_sizes", step_sizes)
        object.__setattr__(
            self,
            "rejected_attempts",
            _discovery_work_counts(
                self.rejected_attempts, len(step_sizes), label="rejected_attempts"
            ),
        )

        object.__setattr__(
            self,
            "rhs_evaluations",
            _discovery_work_counts(
                self.rhs_evaluations, len(step_sizes), label="rhs_evaluations"
            ),
        )

        if not output_times:
            msg = "Adaptive schedule must contain at least one output time"
            raise ValueError(msg)
        if any(not math.isfinite(value) for value in output_times):
            msg = "Adaptive schedule output times must be finite"
            raise ValueError(msg)
        if any(end <= start for start, end in pairwise(output_times)):
            msg = "Adaptive schedule output times must be strictly increasing"
            raise ValueError(msg)
        if len(step_sizes) != len(output_times) - 1:
            msg = "Adaptive schedule must contain one step group per output interval"
            raise ValueError(msg)

        for interval_index, interval_steps in enumerate(step_sizes):
            if not interval_steps:
                msg = "Adaptive schedule step groups must not be empty"
                raise ValueError(msg)
            if any(
                not math.isfinite(step_size) or step_size <= 0.0
                for step_size in interval_steps
            ):
                msg = "Adaptive schedule step sizes must be finite and positive"
                raise ValueError(msg)

            interval = output_times[interval_index + 1] - output_times[interval_index]
            if not math.isclose(
                math.fsum(interval_steps),
                interval,
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                msg = "Adaptive schedule steps must sum to each output interval"
                raise ValueError(msg)


def fixed_step_sizes(
    t0: float,
    t1: float,
    max_step: float | None,
    *,
    forcing_breakpoints: tuple[float, ...] = (),
) -> tuple[float, ...]:
    """Partition one output interval into deterministic fixed steps.

    The first steps use ``max_step`` and the final step absorbs the remainder,
    so the partition lands on ``t1`` without changing the stored output grid.

    Args:
        t0: Output interval start.
        t1: Output interval end.
        max_step: Maximum internal step, or ``None`` for one full interval step.
        forcing_breakpoints: Additional mandatory internal boundaries.

    Returns:
        Positive internal step sizes that sum to ``t1 - t0``.

    Raises:
        ValueError: If the interval or maximum step is invalid, or if the
            partition would be unreasonably large.
    """
    start = float(t0)
    end = float(t1)
    if not math.isfinite(start) or not math.isfinite(end) or end <= start:
        raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)

    if forcing_breakpoints:
        endpoints = _ForcingSchedule(forcing_breakpoints).segments(start, end)
        return tuple(
            dt
            for left, right in pairwise(endpoints)
            for dt in fixed_step_sizes(left, right, max_step)
        )
    interval = end - start
    if max_step is None:
        return (interval,)
    step_limit = float(max_step)
    if not math.isfinite(step_limit) or step_limit <= 0.0:
        raise ValueError(_FIXED_MAX_STEP_ERROR_MSG)
    if step_limit >= interval:
        return (interval,)

    ratio = interval / step_limit
    if not math.isfinite(ratio) or ratio > _MAX_FIXED_STEPS_PER_INTERVAL:
        msg = (
            "fixed_max_step requires more than "
            f"{_MAX_FIXED_STEPS_PER_INTERVAL} steps in one output interval"
        )
        raise ValueError(msg)

    tolerance = 16.0 * np.finfo(float).eps * max(1.0, abs(ratio))
    step_count = max(1, math.ceil(ratio - tolerance))
    if step_count == 1:
        return (interval,)

    final_step = interval - step_limit * (step_count - 1)
    if final_step <= 0.0:
        # A ratio within rounding tolerance of an integer may make the direct
        # subtraction non-positive. Keep the same count and absorb roundoff in
        # the final step instead of adding a spurious tiny step.
        final_step = step_limit + final_step
        step_count -= 1
    return (step_limit,) * (step_count - 1) + (final_step,)


class NonlinearWorkDiagnostics(NamedTuple):
    """Ragged eager inner-solve evidence using only namespace-preserving arrays.

    ``solves_per_stage`` maps linear solves to flattened stages;
    ``columns_per_solve`` maps residual/threshold/convergence entries to those
    solves. Iteration counts are per solve. Termination, JVP and backtracking
    counts are per stage. Zero termination means unspecified (the dense
    default). Tolerances and L2 residuals use the integration diagnostic dtype;
    the checked inner convergence flag was computed before this conversion.
    """

    solves_per_stage: Array
    columns_per_solve: Array
    converged: Array
    iterations: Array
    residual_norm: Array
    tolerance: Array
    termination: Array
    jvp_evaluations: Array
    backtracks: Array


def _newton_acceptance_signature(config: NewtonConfig) -> tuple[str, ...]:
    """Non-default Newton acceptance controls for schedule provenance.

    Default controls add nothing, so schedules recorded before these controls
    existed keep replaying.

    Returns:
        Named non-default ``convergence``/``early_exit`` entries.
    """
    signature: tuple[str, ...] = ()
    if config.convergence != "residual":
        signature += (f"convergence={config.convergence}",)
    if config.early_exit:
        signature += ("early_exit=True",)
    return signature


def _newton_krylov_config_signature(config: NewtonConfig) -> str:
    """Return the pre-#357 ``repr`` form, naming only non-default acceptance.

    ``early_exit`` is always true for Newton--Krylov and is omitted. Scaled
    globalization names its merit contract; residual-mode signatures retain
    their historical serialization.

    Returns:
        Dataclass-style representation of the numerical configuration.
    """
    entries = ", ".join(
        f"{item.name}={getattr(config, item.name)!r}"
        for item in fields(config)
        if item.repr
        and item.name != "early_exit"
        and (item.name != "convergence" or config.convergence != "residual")
    )
    if config.convergence == "scaled":
        entries += ", globalization='frozen-scaled-rms-v1'"
    return f"{type(config).__qualname__}({entries})"


def _collect_nonlinear_work(
    reference: Array, stages: Sequence[NonlinearSolveDiagnostics]
) -> NonlinearWorkDiagnostics:
    """Collect optional inner evidence without host decisions on native arrays.

    Returns:
        Array-only work record, with empty inner fields for the dense default.
    """
    xp = _namespace_of(reference)
    linear = tuple(solve for stage in stages for solve in stage.linear_solves)

    def integers(values: tuple[int, ...]) -> Array:
        return cast("Array", xp.asarray(values, dtype=xp.int32))

    return NonlinearWorkDiagnostics(
        solves_per_stage=integers(tuple(len(s.linear_solves) for s in stages)),
        columns_per_solve=integers(tuple(s.converged.size for s in linear)),
        converged=cast(
            "Array",
            xp.asarray(
                tuple(value for solve in linear for value in solve.converged),
                dtype=xp.bool,
            ),
        ),
        iterations=integers(tuple(s.iterations for s in linear)),
        residual_norm=cast(
            "Array",
            xp.asarray(
                tuple(value for solve in linear for value in solve.residual_norm),
                dtype=reference.dtype,
            ),
        ),
        tolerance=cast(
            "Array",
            xp.asarray(
                tuple(value for solve in linear for value in solve.tolerance),
                dtype=reference.dtype,
            ),
        ),
        termination=integers(tuple(s.termination for s in stages)),
        jvp_evaluations=integers(tuple(s.jvp_evaluations for s in stages)),
        backtracks=integers(tuple(s.backtracks for s in stages)),
    )


class NonlinearIntegrationDiagnostics(NamedTuple):
    """Array-valued nonlinear diagnostics for one integration or replay.

    Every array is in the state array's namespace, so the record can cross a
    compiled JAX boundary. ``stages_per_step`` maps flattened stage fields back
    to attempted steps. Rejected adaptive attempts remain present with
    ``step_accepted=False``. ``scaled_residual_norm`` is per stage like
    ``residual_norm``. It is ``None`` when no stage used scaled convergence and
    ``nan`` for unscaled stages when only some did.
    """

    converged: Array
    step_converged: Array
    step_accepted: Array
    step_sizes: Array
    stages_per_step: Array
    stage_converged: Array
    iterations: Array
    residual_evaluations: Array
    jacobian_evaluations: Array
    initial_residual_norm: Array
    residual_norm: Array
    step_norm: Array
    work: NonlinearWorkDiagnostics | None = None
    scaled_residual_norm: Array | None = None

    def require_converged(self) -> NonlinearIntegrationDiagnostics:
        """Return valid diagnostics or invalidate a failed compiled replay.

        Returns:
            This unchanged diagnostic record.

        Raises:
            NonlinearIntegrationConvergenceError: If an accepted or replayed
                step contains a failed nonlinear stage.
        """
        if not bool(self.converged.item()):
            raise NonlinearIntegrationConvergenceError(self)
        return self


class NonlinearIntegrationConvergenceError(RuntimeError):
    """Raised after validating failed array-valued integration diagnostics."""

    def __init__(self, diagnostics: NonlinearIntegrationDiagnostics) -> None:
        """Store diagnostics for the invalid integration or frozen mesh."""
        self.diagnostics = diagnostics
        failed = np.logical_and(
            np.asarray(diagnostics.step_accepted),
            np.logical_not(np.asarray(diagnostics.step_converged)),
        )
        super().__init__(
            f"{int(np.count_nonzero(failed))} accepted nonlinear step(s) "
            "did not converge"
        )


@dataclass(slots=True, frozen=True)
class _NonlinearAttemptRecord:
    """Internal mapping from one step attempt to its stage diagnostics."""

    dt: float
    accepted: bool
    converged: Array
    stage_diagnostics: tuple[NonlinearSolveDiagnostics, ...]


def _collect_scaled_residuals(
    reference: Array, stages: Sequence[NonlinearSolveDiagnostics]
) -> Array | None:
    """Stack per-stage scaled norms, or return ``None`` when no stage has one.

    Returns:
        One value per stage, with ``nan`` for stages without a scaled norm.
    """
    norms = tuple(stage.scaled_residual_norm for stage in stages)
    if all(norm is None for norm in norms):
        return None
    xp = _namespace_of(reference)
    missing = xp.asarray(float("nan"), dtype=reference.dtype)
    return cast(
        "Array", xp.stack(tuple(missing if norm is None else norm for norm in norms))
    )


def _collect_nonlinear_diagnostics(
    reference: Array,
    records: Sequence[_NonlinearAttemptRecord],
    *,
    complete: bool,
) -> NonlinearIntegrationDiagnostics:
    """Flatten attempted-step diagnostics in ``reference``'s namespace.

    Returns:
        Compiled-safe integration diagnostics.
    """
    xp = _namespace_of(reference)
    if not records:
        empty_float = cast("Array", xp.asarray((), dtype=reference.dtype))
        empty_bool = cast("Array", xp.asarray((), dtype=xp.bool))
        empty_int = cast("Array", xp.asarray((), dtype=xp.int32))
        return NonlinearIntegrationDiagnostics(
            converged=cast("Array", xp.asarray(complete, dtype=xp.bool)),
            step_converged=empty_bool,
            step_accepted=empty_bool,
            step_sizes=empty_float,
            stages_per_step=empty_int,
            stage_converged=empty_bool,
            iterations=empty_int,
            residual_evaluations=empty_int,
            jacobian_evaluations=empty_int,
            initial_residual_norm=empty_float,
            residual_norm=empty_float,
            step_norm=empty_float,
            work=_collect_nonlinear_work(reference, ()),
        )

    step_converged = cast(
        "Array",
        xp.stack(tuple(record.converged for record in records)),
    )
    step_accepted = cast(
        "Array",
        xp.asarray(tuple(record.accepted for record in records), dtype=xp.bool),
    )
    step_valid = xp.logical_or(xp.logical_not(step_accepted), step_converged)
    converged = cast(
        "Array",
        xp.logical_and(
            xp.asarray(complete, dtype=xp.bool),
            xp.all(step_valid),
        ),
    )
    stage_diagnostics = tuple(
        diagnostics for record in records for diagnostics in record.stage_diagnostics
    )

    return NonlinearIntegrationDiagnostics(
        converged=converged,
        step_converged=step_converged,
        step_accepted=step_accepted,
        step_sizes=cast(
            "Array",
            xp.asarray(tuple(record.dt for record in records), dtype=reference.dtype),
        ),
        stages_per_step=cast(
            "Array",
            xp.asarray(
                tuple(len(record.stage_diagnostics) for record in records),
                dtype=xp.int32,
            ),
        ),
        stage_converged=cast(
            "Array",
            xp.stack(tuple(item.converged for item in stage_diagnostics)),
        ),
        iterations=cast(
            "Array",
            xp.asarray(
                tuple(item.iterations for item in stage_diagnostics),
                dtype=xp.int32,
            ),
        ),
        residual_evaluations=cast(
            "Array",
            xp.asarray(
                tuple(item.residual_evaluations for item in stage_diagnostics),
                dtype=xp.int32,
            ),
        ),
        jacobian_evaluations=cast(
            "Array",
            xp.asarray(
                tuple(item.jacobian_evaluations for item in stage_diagnostics),
                dtype=xp.int32,
            ),
        ),
        initial_residual_norm=cast(
            "Array",
            xp.stack(tuple(item.initial_residual_norm for item in stage_diagnostics)),
        ),
        residual_norm=cast(
            "Array",
            xp.stack(tuple(item.residual_norm for item in stage_diagnostics)),
        ),
        step_norm=cast(
            "Array",
            xp.stack(tuple(item.step_norm for item in stage_diagnostics)),
        ),
        work=_collect_nonlinear_work(reference, stage_diagnostics),
        scaled_residual_norm=_collect_scaled_residuals(reference, stage_diagnostics),
    )


@dataclass(slots=True, frozen=True)
class OperatorSpecs:
    """Operator specifications for implicit/IMEX methods.

    Attributes:
        default: Default operator spec (tuple or factory) used by IMEX Euler/Heun-TR
            and as a fallback for TR/BDF2 stages.
        tr: Operator spec for trapezoidal stage of TR-BDF2 (optional).
        bdf2: Operator spec for BDF2 stage of TR-BDF2 (optional).
    """

    default: CoreOperators | StageOperatorFactory | None = None
    tr: CoreOperators | StageOperatorFactory | None = None
    bdf2: CoreOperators | StageOperatorFactory | None = None


@dataclass(slots=True, frozen=True)
class NonlinearMethodConfig:
    """Configuration for fully nonlinear integration methods.

    Derivatives act on the entire RHS state, including cross-axis coupling.
    They are deliberately separate from :attr:`RunConfig.jacobian`, whose
    operators act only along ``CoreSolver.operator_axis`` for linearly implicit
    methods. Supply at least one derivative form and a solver that supports it.
    The default dense solver requires ``rhs_jacobian``.

    Attributes:
        rhs_jacobian: Dense full-system Jacobian with shape
            ``(state.size, state.size)``.
        solver: Backend-neutral nonlinear solver implementation.
        rhs_jvp: Optional full RHS derivative action ``(t, state, direction)``
            returning the state shape, dtype and namespace. No dense Jacobian
            is inferred from this callback.
    """

    rhs_jacobian: FullRhsJacobianFunction | None = None
    solver: NonlinearSolver = field(default_factory=DenseNewtonSolver)
    rhs_jvp: FullRhsJvpFunction | None = None

    def __post_init__(self) -> None:
        """Validate the method boundary without selecting an array backend.

        Raises:
            TypeError: If a callback or nonlinear solver is invalid, or neither
                derivative form is supplied.
        """
        for name, callback in (
            ("rhs_jacobian", self.rhs_jacobian),
            ("rhs_jvp", self.rhs_jvp),
        ):
            if callback is not None and not callable(callback):
                msg = f"{name} must be callable"
                raise TypeError(msg)
        if self.rhs_jacobian is None and self.rhs_jvp is None:
            msg = "Supply at least one of rhs_jacobian or rhs_jvp"
            raise TypeError(msg)
        if not isinstance(self.solver, NonlinearSolver):
            msg = "solver must implement the NonlinearSolver protocol"
            raise TypeError(msg)


@dataclass(slots=True, frozen=True)
class RunConfig:
    """Configuration for CoreSolver.run.

    Attributes:
        method: Method name.
        adaptive: Whether to use adaptive substepping between output times.
        strict: If True, invalid configurations raise; otherwise warnings and
            method downshifts may occur.
        dt_controller: Parameters for dt controller when adaptive=True.
        adaptive_cfg: Parameters controlling error tolerances and limits.
        operators: Operator specifications for implicit/IMEX methods.
        jacobian: Optional Jacobian function for linearly implicit methods.
        nonlinear: Full-system Jacobian and backend-neutral nonlinear solver.
        gamma: Optional TR-BDF2 gamma (if None, uses default).
        fixed_max_step: Maximum explicit fixed-step size between output times.
            ``None`` retains one step per output interval.
        fixed_loop: Iteration strategy for fixed explicit solves. ``unroll``
            retains eager loops; ``auto`` selects an available namespace
            adapter; ``scan`` requires one. Output times and step counts are
            static, while states and RHS parameters may be traced.
        fixed_checkpoint: Rematerialize the fixed scan body during reverse
            mode. Used only when ``fixed_loop`` selects an adapter.
        state_checks: Optional checks for nonnegative/monotone states at
            requested outputs. Records per-subgroup flags without modifying
            states; internal substeps and stages are not checked.
        replay_loop: Iteration strategy for frozen adaptive replay. ``unroll``
            retains eager loops; ``auto`` uses an available namespace adapter;
            ``scan`` requires one. SDIRK2 diagnostics retain eager replay.
        replay_checkpoint: Rematerialize the scan body during reverse mode.
            Used only when replay selects an adapter.
        replay_model_id: Optional static structural model label, checked during
            replay. Keep fitted parameter values out of this identity.
        replay_reference_regime: Optional descriptive label for the nominal
            parameter/initial-state regime used to discover a mesh.
        forcing_breakpoints: Finite, strictly increasing known jumps in a
            right-continuous RHS. Explicit methods split internal steps here
            and evaluate incoming endpoint stages from the left. Other
            deterministic methods reject nonempty declarations.
        impulses: Static state replacements, applied in (initial, final] time.
            Initial state is already post-event; saved event outputs are post-map.
            Explicit eager loops only; adaptive runs require replay_model_id.
        replay_require_provenance: Reject manually constructed/legacy meshes
            without provenance when True. False preserves compatibility.
    """

    method: str = "heun"
    adaptive: bool = False
    strict: bool = True
    dt_controller: DtControllerConfig = DtControllerConfig()
    adaptive_cfg: AdaptiveConfig = AdaptiveConfig()
    operators: OperatorSpecs = OperatorSpecs()
    jacobian: JacobianFunction | None = None
    nonlinear: NonlinearMethodConfig | None = None
    gamma: float | None = None
    fixed_max_step: float | None = None
    replay_loop: Literal["auto", "scan", "unroll"] = "unroll"
    replay_checkpoint: bool = False
    replay_model_id: str | None = None
    replay_reference_regime: str | None = None
    replay_require_provenance: bool = False
    forcing_breakpoints: tuple[float, ...] = ()
    fixed_loop: Literal["auto", "scan", "unroll"] = "unroll"
    fixed_checkpoint: bool = False
    state_checks: OutputStateCheckConfig | None = None
    impulses: tuple[StateImpulse, ...] = ()

    def __post_init__(self) -> None:
        """Normalize the method and validate context-free configuration.

        Raises:
            TypeError: If a nested configuration has the wrong type.
            ValueError: If the method or TR-BDF2 gamma is invalid.
        """
        method = _normalize_method(self.method)
        object.__setattr__(self, "method", method)

        self._validate_replay_options()
        self._validate_forcing_options(method)
        self._validate_fixed_options()
        self._validate_state_options()
        self._validate_impulse_options(method)

        if self.fixed_max_step is not None:
            fixed_max_step = float(self.fixed_max_step)
            if not np.isfinite(fixed_max_step) or fixed_max_step <= 0.0:
                raise ValueError(_FIXED_MAX_STEP_ERROR_MSG)
            object.__setattr__(self, "fixed_max_step", fixed_max_step)
            if self.adaptive or method not in _EXPLICIT_METHODS:
                raise ValueError(_FIXED_STEP_MODE_ERROR_MSG)

        if not isinstance(self.dt_controller, DtControllerConfig):
            msg = "dt_controller must be a DtControllerConfig"
            raise TypeError(msg)
        if not isinstance(self.adaptive_cfg, AdaptiveConfig):
            msg = "adaptive_cfg must be an AdaptiveConfig"
            raise TypeError(msg)
        if not isinstance(self.operators, OperatorSpecs):
            msg = "operators must be an OperatorSpecs"
            raise TypeError(msg)
        if self.nonlinear is not None and not isinstance(
            self.nonlinear, NonlinearMethodConfig
        ):
            msg = "nonlinear must be a NonlinearMethodConfig"
            raise TypeError(msg)

        if method == "imex-trbdf2" and self.gamma is not None:
            gamma = float(self.gamma)
            if not np.isfinite(gamma) or not (0.0 < gamma < 1.0):
                raise ValueError(_GAMMA_RANGE_ERROR_MSG)

    def _validate_impulse_options(self, method: str) -> None:
        """Reject paths without state-map/cache policies before numerical work.

        Raises:
            ValueError: Schedule, method, loop, or replay identity is unsupported.
        """
        schedule = _ImpulseSchedule(self.impulses)
        object.__setattr__(self, "impulses", schedule.events)  # noqa: PLC2801
        if not schedule.events:
            return
        if method not in _EXPLICIT_METHODS:
            msg = "State impulses require an explicit method"
            raise ValueError(msg)
        if (
            self.fixed_loop == "scan"
            or self.replay_loop == "scan"
            or self.fixed_checkpoint
            or self.replay_checkpoint
        ):
            msg = "State impulses require eager unrolled loops without checkpointing"
            raise ValueError(msg)
        if self.adaptive and self.replay_model_id is None:
            msg = "Adaptive impulses require replay_model_id identifying map semantics"
            raise ValueError(msg)

    def _validate_state_options(self) -> None:
        """Validate the opt-in output-state diagnostic configuration.

        Raises:
            TypeError: If state_checks has the wrong configuration type.
        """
        if self.state_checks is not None and not isinstance(
            self.state_checks, OutputStateCheckConfig
        ):
            msg = "state_checks must be an OutputStateCheckConfig or None"
            raise TypeError(msg)

    def _validate_fixed_options(self) -> None:
        """Validate fixed-step iteration options.

        Raises:
            TypeError: If the checkpoint flag is not boolean.
            ValueError: If the strategy is unknown or the run is adaptive.
        """
        if self.fixed_loop not in {"auto", "scan", "unroll"}:
            msg = "fixed_loop must be 'auto', 'scan', or 'unroll'"
            raise ValueError(msg)
        if not isinstance(self.fixed_checkpoint, bool):
            msg = "fixed_checkpoint must be boolean"
            raise TypeError(msg)
        if self.fixed_loop != "unroll" and self.adaptive:
            msg = "fixed_loop requires fixed steps (adaptive=False)"
            raise ValueError(msg)

    def _validate_forcing_options(self, method: str) -> None:
        """Snapshot declared jumps and reject unsupported deterministic methods.

        Raises:
            ValueError: If the schedule or method is unsupported.
        """
        forcing = _ForcingSchedule(self.forcing_breakpoints)
        object.__setattr__(self, "forcing_breakpoints", forcing.breakpoints)  # noqa: PLC2801
        if forcing.breakpoints and method not in _EXPLICIT_METHODS:
            msg = "Deterministic forcing_breakpoints require an explicit method"
            raise ValueError(msg)

    def _validate_replay_options(self) -> None:
        """Validate namespace-loop options independently of the chosen method.

        Raises:
            TypeError: If a replay flag or static label has the wrong type.
            ValueError: If the loop strategy is unknown.
        """
        if self.replay_loop not in {"auto", "scan", "unroll"}:
            msg = "replay_loop must be 'auto', 'scan', or 'unroll'"
            raise ValueError(msg)
        if not isinstance(self.replay_checkpoint, bool):
            msg = "replay_checkpoint must be boolean"
            raise TypeError(msg)
        if not isinstance(self.replay_require_provenance, bool):
            msg = "replay_require_provenance must be boolean"
            raise TypeError(msg)
        for name in ("replay_model_id", "replay_reference_regime"):
            label = getattr(self, name)
            if label is not None:
                if not isinstance(label, str) or not label.strip():
                    msg = f"{name} must be a non-empty static string or None"
                    raise TypeError(msg)
                object.__setattr__(self, name, label.strip())  # noqa: PLC2801


@dataclass(slots=True, frozen=True)
class RunPlan:
    """Resolved execution plan derived from RunConfig.

    This is the internal, validated form used by the stepping loops.

    Attributes:
        method: Final method after any strict=False downshifts.
        gamma: TR-BDF2 gamma, or None for non-TR-BDF2 methods.
        op_default: Operator spec for IMEX Euler/Heun-TR.
        op_tr: TR-stage operator spec for TR-BDF2.
        op_bdf2: BDF2-stage operator spec for TR-BDF2.
        jacobian: Optional Jacobian function for linearly implicit methods.
        nonlinear: Configuration for fully nonlinear methods.
    """

    method: MethodName
    gamma: float | None
    op_default: CoreOperators | StageOperatorFactory | None
    op_tr: CoreOperators | StageOperatorFactory | None
    op_bdf2: CoreOperators | StageOperatorFactory | None
    jacobian: JacobianFunction | None
    nonlinear: NonlinearMethodConfig | None = None


@dataclass(slots=True)
class StepIO:
    """Bundle of per-step state for stepping kernels.

    Attributes:
        t: Current time.
        dt: Step size.
        y: Current state array (input).
        out: Output state array (written in-place).
        err_out: Error estimate array (written in-place) for adaptive methods.
        history: Older accepted states for multistep methods, newest first.
    """

    t: float
    dt: float
    y: NDArray[np.floating]
    out: NDArray[np.floating]
    err_out: NDArray[np.floating] | None = None
    history: tuple[NDArray[np.floating], ...] = ()


@dataclass(slots=True, frozen=True)
class ExplicitStepResult:
    """Result and reusable stages from one explicit adaptive attempt.

    Attributes:
        state: Accepted-order candidate state.
        error: Local error estimate.
        controller_order: Order supplied to the existing step-size controller.
        first_stage: Derivative at the attempted step's initial state.
        last_stage: Derivative reusable by an FSAL method after acceptance.
    """

    state: Array
    error: Array
    controller_order: int
    first_stage: Array
    last_stage: Array | None


def scaled_error_norm(  # noqa: PLR0913
    error: Array,
    reference: Array,
    previous: Array,
    *,
    rtol: float,
    atol: float | Array,
    reduction: Literal["rms", "max"] = "rms",
) -> Array:
    """Return a backend-native scaled local-error norm.

    Unlike the host controller wrapper used by :class:`CoreSolver`, this
    function never extracts a Python scalar. Provider integrations can
    therefore compose it with backend loop primitives such as
    ``jax.lax.while_loop`` while retaining the core solver's error semantics.

    Returns:
        Scalar array in ``error``'s namespace. Non-finite norms are mapped to
        positive infinity so compiled controllers reject the attempted step.

    Raises:
        ValueError: If ``reduction`` is not ``"rms"`` or ``"max"``.
    """
    xp = _namespace_of(error)
    scale = xp.maximum(xp.abs(reference), xp.abs(previous))
    scale = xp.multiply(scale, rtol)
    if isinstance(atol, (float, int, np.floating)):
        scale = xp.add(scale, float(atol))
    else:
        atol_array = xp.asarray(atol, dtype=error.dtype)
        scale = xp.add(scale, atol_array)

    ratio = xp.divide(error, scale)
    if reduction == "rms":
        squared = xp.multiply(ratio, ratio)
        norm = cast("Array", xp.sqrt(xp.mean(squared)))
    elif reduction == "max":
        norm = cast("Array", xp.max(xp.abs(ratio)))
    else:
        msg = f"Unknown scaled-error reduction: {reduction!r}"
        raise ValueError(msg)
    infinity = xp.asarray(float("inf"), dtype=norm.dtype)
    return cast("Array", xp.where(xp.isfinite(norm), norm, infinity))


def propose_step_size(
    step_size: Scalar,
    error_norm: Array,
    order: int,
    *,
    config: DtControllerConfig,
) -> Array:
    """Return the next adaptive step size without host scalar extraction.

    Returns:
        Scalar array in ``error_norm``'s namespace, clamped to the configured
        controller bounds.
    """
    xp = _namespace_of(error_norm)
    error_value = xp.asarray(error_norm)
    positive = xp.greater(error_value, 0.0)
    safe_error = xp.where(positive, error_value, xp.ones_like(error_value))
    exponent = -1.0 / float(order + 1)
    scaled = xp.multiply(config.safety, xp.pow(safe_error, exponent))
    factor = xp.where(positive, scaled, config.fac_max)
    factor = xp.maximum(factor, config.fac_min)
    factor = xp.minimum(factor, config.fac_max)
    proposed = xp.multiply(xp.asarray(step_size, dtype=error_value.dtype), factor)
    proposed = xp.maximum(proposed, config.dt_min)
    return cast("Array", xp.minimum(proposed, config.dt_max))


def initial_step_size(  # noqa: PLR0913
    rhs: Callable[[Scalar, Array], Array],
    time: Scalar,
    state: Array,
    *,
    order: int,
    max_step: Scalar,
    rtol: float,
    atol: float | Array,
    first_stage: Array | None = None,
    reduction: Literal["rms", "max"] = "rms",
) -> Array:
    """Estimate a first adaptive step without host scalar extraction.

    This is the starting-step algorithm of Hairer, Norsett and Wanner, *Solving
    Ordinary Differential Equations I*, section II.4, with two changes. The
    fallback probe for a negligible state or derivative is ``1e-6 * max_step``
    instead of an absolute time, and a constant state gives 100 times the probe.
    It evaluates ``rhs`` once at ``time``, unless ``first_stage`` supplies that
    value, and once after a small Euler step of at most ``max_step``. Do not
    differentiate the result; its norms have no derivative at zero.

    Args:
        rhs: Complete right-hand side of the system.
        time: Initial time.
        state: Initial state.
        order: Order used by the step controller.
        max_step: Largest allowed result, such as the distance to the first
            output time or forcing jump.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        first_stage: Optional ``rhs(time, state)``.
        reduction: Error-norm reduction, as in ``scaled_error_norm``.

    Returns:
        Positive scalar array in ``state``'s namespace, at most ``max_step``.
        Non-finite derivatives give ``max_step``, leaving the failure to the
        step controller.
    """
    xp = _namespace_of(state)
    limit = xp.asarray(max_step, dtype=state.dtype)

    def norm(value: Array) -> Array:
        return scaled_error_norm(
            value, state, state, rtol=rtol, atol=atol, reduction=reduction
        )

    slope = rhs(time, state) if first_stage is None else first_stage
    size, speed = norm(state), norm(slope)
    small = xp.logical_or(xp.less(size, 1e-5), xp.less(speed, 1e-5))
    ratio = xp.divide(size, xp.where(small, xp.ones_like(speed), speed))
    probe = xp.where(small, 1e-6 * limit, 0.01 * ratio)
    # Finite tolerances can still give an infinite norm, such as 0 / 0.
    probe = xp.where(xp.isfinite(probe), probe, limit)
    probe = xp.minimum(xp.astype(probe, state.dtype), limit)
    ahead = rhs(
        xp.add(xp.asarray(time, dtype=state.dtype), probe),
        cast("Array", xp.add(state, xp.multiply(probe, slope))),
    )
    curvature = xp.divide(norm(cast("Array", xp.subtract(ahead, slope))), probe)
    rate = xp.maximum(speed, curvature)
    flat = xp.less_equal(rate, 1e-15)
    estimate = xp.where(
        flat,
        100.0 * probe,
        xp.pow(0.01 / xp.where(flat, xp.ones_like(rate), rate), 1.0 / (order + 1)),
    )
    chosen = xp.minimum(100.0 * probe, estimate)
    valid = xp.logical_and(xp.isfinite(chosen), xp.greater(chosen, 0.0))
    return cast(
        "Array",
        xp.where(valid, xp.minimum(xp.astype(chosen, state.dtype), limit), limit),
    )


class NonFiniteStepError(RuntimeError):
    """Raised when an adaptive run stops at a step that is still non-finite.

    Attributes:
        time: Time at which the failing step starts.
        step_size: Size of the last attempted step.
        components: Flattened state indices that were non-finite.
    """

    def __init__(self, time: float, step_size: float, components: Array) -> None:
        """Describe the failing step and its non-finite components."""
        self.time = time
        self.step_size = step_size
        self.components = tuple(int(item) for item in np.asarray(components))
        shown = ", ".join(str(item) for item in self.components[:5])
        if len(self.components) > 5:
            shown += ", ..."
        super().__init__(
            f"Adaptive step from t={time!r} is non-finite at step size "
            f"{step_size!r} in state component(s) {shown}"
        )


@dataclass(slots=True)
class _StepController:
    """Step-size state of one live adaptive run.

    ``proposal`` persists across output intervals. Only the attempted ``dt`` is
    shortened to reach an output time, forcing jump or impulse.
    """

    adaptive: AdaptiveConfig
    limits: DtControllerConfig
    proposal: float
    dt: float = 0.0
    accepted: list[float] = field(default_factory=list)
    rejected: int = 0
    _attempt_rejects: int = 0
    _shortened: bool = False

    def start_interval(self) -> None:
        """Begin recording a new output interval."""
        self.accepted = []
        self.rejected = 0
        self._attempt_rejects = 0

    def next_size(self, time: float, remaining: float) -> float:
        """Return the next attempted step from ``time``, at most ``remaining``.

        A step that stops short is rounded down to the resolution of the time
        coordinate, so that accepted steps add up to the output interval. A
        step too short to move the time is refused.

        Raises:
            RuntimeError: If a budget is exhausted or no positive clock
                increment fits within the proposed step.
        """
        if not self._attempt_rejects and len(self.accepted) >= self.adaptive.max_steps:
            raise RuntimeError(_MAX_STEPS_ERROR_MSG)
        if self._attempt_rejects >= self.adaptive.max_reject:
            raise RuntimeError(_TOO_MANY_REJECTS_ERROR_MSG)
        self._shortened = remaining < self.proposal
        self.dt = min(self.proposal, remaining)
        if self.dt < remaining:
            end = time + self.dt
            if end - time > self.dt:
                # Round down: a retry must stay shorter than the rejected step.
                end = math.nextafter(end, -math.inf)
            if end <= time:
                msg = "Adaptive step cannot advance the floating-point time coordinate"
                raise RuntimeError(msg)
            self.dt = end - time
        return self.dt

    def accept(self, error_norm: float, order: int) -> None:
        """Record the attempted step and propose its successor."""
        proposed = self._propose(error_norm, order)
        if self._shortened:
            # A step shortened to land on a time is no evidence against the
            # longer one already proposed.
            proposed = max(proposed, self.proposal)
        self.proposal = proposed
        self.accepted.append(self.dt)
        self.rejected += self._attempt_rejects
        self._attempt_rejects = 0

    def reject(
        self,
        time: float,
        error_norm: float,
        order: int,
        non_finite: Array | None = None,
    ) -> None:
        """Shorten the step after an error-norm or non-finite rejection."""
        self._shrink(time, self._propose(error_norm, order), non_finite)

    def reject_nonconvergence(
        self, time: float, non_finite: Array | None = None
    ) -> None:
        """Shorten the step after a failed nonlinear stage."""
        self._shrink(time, self.dt * min(0.5, self.limits.fac_min), non_finite)

    def _propose(self, error_norm: float, order: int) -> float:
        proposed = propose_step_size(
            np.asarray(self.dt), np.asarray(error_norm), order, config=self.limits
        )
        return float(proposed.item())

    def _shrink(self, time: float, proposed: float, non_finite: Array | None) -> None:
        self._attempt_rejects += 1
        underflow = proposed <= self.limits.dt_min and self.limits.dt_min > 0.0
        if non_finite is not None and (
            underflow
            or self._attempt_rejects >= self.adaptive.max_reject
            or proposed < math.nextafter(time, math.inf) - time
        ):
            raise NonFiniteStepError(time, self.dt, non_finite)
        if underflow:
            raise RuntimeError(_DT_UNDERFLOW_ERROR_MSG)
        self.proposal = proposed


class _LinearizedStepFunction(Protocol):
    """Shared signature for NumPy/SciPy linearized step implementations."""

    def __call__(
        self,
        solver: CoreSolver,
        rhs_func: RHSFunction,
        /,
        *,
        step: StepIO,
        jacobian: JacobianFunction,
        estimate_error: bool = True,
    ) -> int:
        """Attempt one step and return its method order."""


@dataclass(slots=True)
class ImplicitStageParams:
    """Bundle of parameters for one implicit operator application.

    Attributes:
        spec: Operator spec (tuple or factory) or None for identity.
        dt: Full-step dt for operator factory context.
        scale: Stage scaling factor for dt-dependent operators.
        t_stage: Stage time.
        y_stage: Stage state proxy for operator factories.
        stage: Stage label (e.g., "be", "tr", "bdf2").
        x: Input array to map.
        out: Output array (written in-place).
    """

    spec: CoreOperators | StageOperatorFactory | None
    dt: float
    scale: float
    t_stage: float
    y_stage: NDArray[np.floating]
    stage: str
    x: NDArray[np.floating]
    out: NDArray[np.floating]


@dataclass(slots=True)
class ImexEulerOnceParams:
    """Bundle of parameters for one IMEX Euler step (non-doubling).

    Attributes:
        t: Current time.
        y: Current state.
        dt: Step size.
        op_spec: Operator spec for implicit stage.
        out: Output state array (written in-place).
    """

    t: float
    y: NDArray[np.floating]
    dt: float
    op_spec: CoreOperators | StageOperatorFactory | None
    out: NDArray[np.floating]


@dataclass(slots=True)
class Trbdf2OnceParams:
    """Bundle of parameters for one TR-BDF2 step (non-doubling).

    Attributes:
        t: Current time.
        y: Current state.
        dt: Step size.
        operators_tr: TR stage operator spec.
        operators_bdf2: BDF2 stage operator spec.
        gamma: TR-BDF2 gamma.
        out: Output state array (written in-place).
    """

    t: float
    y: NDArray[np.floating]
    dt: float
    operators_tr: CoreOperators | StageOperatorFactory | None
    operators_bdf2: CoreOperators | StageOperatorFactory | None
    gamma: float
    out: NDArray[np.floating]


# =============================================================================
# CoreSolver
# =============================================================================


@dataclass(slots=True)
class _RhsWork:
    """One eager discovery's scalar counters and completed interval totals."""

    total: int = 0
    previous: int = 0
    intervals: list[int] = field(default_factory=list)


def _counted_rhs(rhs: RHSFunction, work: _RhsWork) -> RHSFunction:
    """Wrap solver-issued calls without inspecting native values.

    Returns:
        Callback with the original metadata and unchanged arguments/results.
    """

    @wraps(rhs)
    def counted(*args: Any, **kwargs: Any) -> Array:  # noqa: ANN401
        work.total += 1
        return rhs(*args, **kwargs)

    return counted


class CoreSolver:
    """Semi-implicit solver operating on a ModelCore time/state grid."""

    def __init__(
        self,
        core: ModelCore,
        operators: CoreOperators | StageOperatorFactory | None = None,
        *,
        operator_axis: str | int = "state",
    ) -> None:
        """Initialize CoreSolver.

        Args:
            core: ModelCore instance to solve.
            operators: Default operator spec (tuple or factory) for implicit stages.
            operator_axis: Axis along which operators act (name or index).
        """
        self.core = core
        self.dtype = core.dtype
        self.state_shape = core.state_shape
        self.state_ndim = len(self.state_shape)

        # Operator axis resolution
        self._op_axis = operator_axis
        self._op_axis_idx: int | None = None
        self._op_axis_len: int | None = None

        # Default operator spec (tuple or factory or None)
        self._default_operator_spec: CoreOperators | StageOperatorFactory | None = (
            operators
        )

        # Preallocate buffers (full tensor shape)
        self._rhs_buffer: NDArray[np.floating] = np.zeros(
            self.state_shape,
            dtype=self.dtype,
        )
        self._next_state_buffer: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)

        # Shared stepping buffers
        self._f_n: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._f_pred: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._state_pred: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)

        # Adaptive buffers
        self._y_full: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._y_half: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._y_two_half: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._y_low: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._err: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)

        # Working state buffers (avoid allocating per substep)
        self._y_curr: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._y_try: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)

        # TR-BDF2 additional buffers
        self._y_stage1: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._f_stage1: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._f_extrap: NDArray[np.floating] = np.zeros_like(self._rhs_buffer)
        self._sparse_identity: csr_matrix | None = None

        self._rhs_work: _RhsWork | None = None
        self._last_adaptive_schedule: AdaptiveStepSchedule | None = None
        self._last_nonlinear_diagnostics: NonlinearIntegrationDiagnostics | None = None
        # Attempts of the SDIRK run in progress, collected when it ends or is read.
        self._nonlinear_attempts: (
            tuple[Array, Sequence[_NonlinearAttemptRecord]] | None
        ) = None
        self._state_monitor: _OutputStateMonitor | None = None

        # Validate operator sizes if default spec is a static tuple
        if operators is not None and not callable(operators):
            _predictor, left_op, right_op = self._normalize_ops_tuple(operators)
            if left_op is not None and right_op is not None:
                self._resolve_operator_axis()
                self._validate_operator_sizes(left_op, right_op)

    @property
    def last_adaptive_schedule(self) -> AdaptiveStepSchedule | None:
        """Return the schedule recorded or replayed by the latest adaptive run."""
        return self._last_adaptive_schedule

    @property
    def last_nonlinear_diagnostics(
        self,
    ) -> NonlinearIntegrationDiagnostics | None:
        """Return nonlinear diagnostics from the latest SDIRK run or replay.

        During a live run, or after one that raised, the record covers the
        attempts made so far with ``converged`` false.
        """
        if self._nonlinear_attempts is not None:
            # Not stored: a callback may read this inside its own transformation.
            reference, records = self._nonlinear_attempts
            if records:
                return _collect_nonlinear_diagnostics(
                    reference, records, complete=False
                )
        return self._last_nonlinear_diagnostics

    @property
    def last_state_diagnostics(self) -> OutputStateDiagnostics | None:
        """Return output-state checks from the latest run/replay, if enabled."""
        return self._state_monitor.result if self._state_monitor is not None else None

    def _start_state_diagnostics(self, config: RunConfig) -> None:
        """Reset checks and inspect the initial state when requested."""
        self._state_monitor = None
        if config.state_checks is not None:
            self._state_monitor = _OutputStateMonitor(
                config.state_checks,
                self.core.get_current_state(),
                int(self.core.n_timesteps),
            )

    def _advance_output_state(self, state: Array) -> None:
        """Commit one output and collect optional output-only diagnostics."""
        self.core.advance_timestep(state)
        if self._state_monitor is not None:
            self._state_monitor.observe(self.core.get_current_state())
        if self._rhs_work is not None:
            self._rhs_work.intervals.append(
                self._rhs_work.total - self._rhs_work.previous
            )
            self._rhs_work.previous = self._rhs_work.total

    def _count_discovery_rhs(
        self, rhs: RHSFunction, *, plan: RunPlan, adaptive: bool
    ) -> RHSFunction:
        """Select the eager callback boundary whose calls can be counted.

        Returns:
            Wrapped callback, or the original outside the counting scope.
        """
        if not adaptive:
            return rhs
        if plan.method == "sdirk2" and type(
            self._require_nonlinear_plan(plan).solver
        ) not in {DenseNewtonSolver, NewtonKrylovSolver}:
            return rhs
        self._rhs_work = _RhsWork()
        return _counted_rhs(rhs, self._rhs_work)

    def _finish_rhs_work(self) -> tuple[int, ...] | None:
        """Release the work record after completing discovery.

        Returns:
            Completed per-interval counts, or None outside the counting scope.
        """
        work, self._rhs_work = self._rhs_work, None
        return tuple(work.intervals) if work is not None else None

    def _apply_output_trajectory(self, trajectory: Array) -> None:
        """Adopt a complete trajectory and reduce diagnostics without Python loops."""
        self.core.apply_trajectory(trajectory)
        if self._state_monitor is not None:
            self._state_monitor.replace_trajectory(
                _namespace_of(trajectory).asarray(
                    trajectory, dtype=self.core.get_current_state().dtype
                )
            )

    def _schedule_provenance(
        self, config: RunConfig, plan: RunPlan
    ) -> AdaptiveScheduleProvenance:
        """Capture static metadata without inspecting fitted array values.

        Returns:
            Producing compatibility fields and descriptive discovery settings.
        """
        state = self.core.get_current_state()
        adaptive = config.adaptive_cfg
        atol = adaptive.atol
        atol_description = (
            str(atol)
            if isinstance(atol, (float, int, np.floating, np.integer))
            else f"array shape={atol.shape}, dtype={atol.dtype}"
        )
        settings = (
            ("rtol", str(adaptive.rtol)),
            ("atol", atol_description),
            ("dt_init", str(adaptive.dt_init)),
            ("max_reject", str(adaptive.max_reject)),
            ("max_steps", str(adaptive.max_steps)),
            *(
                (name, str(getattr(config.dt_controller, name)))
                for name in (
                    "dt_min",
                    "dt_max",
                    "safety",
                    "fac_min",
                    "fac_max",
                )
            ),
        )
        if plan.method == "imex-heun-tr":
            settings += (
                ("error_estimator", "step-doubling: full-step error"),
                ("error_estimator_partitions", "explicit,implicit"),
                ("error_estimator_order", "3"),
            )
        nonlinear: tuple[str, ...] = ()
        if plan.method == "sdirk2" and plan.nonlinear is not None:
            solver = plan.nonlinear.solver
            nonlinear = (f"{type(solver).__module__}.{type(solver).__qualname__}",)
            if isinstance(solver, DenseNewtonSolver):
                nonlinear += tuple(
                    str(getattr(solver.config, name))
                    for name in ("max_iterations", "rtol", "atol", "damping")
                ) + _newton_acceptance_signature(solver.config)
            elif isinstance(solver, NewtonKrylovSolver):
                nonlinear += (
                    _newton_krylov_config_signature(solver.config),
                    f"{type(solver.linear_solver).__module__}.{type(solver.linear_solver).__qualname__}",
                    str(getattr(solver.linear_solver, "restart", None)),
                    str(solver.preconditioner_factory is not None),
                )
        operator_axis = (
            None
            if plan.method in _EXPLICIT_METHODS or plan.method == "sdirk2"
            else self.core.axis_index(self._op_axis)
        )
        return AdaptiveScheduleProvenance(
            plan.method,
            self.state_shape,
            self.core.axis_names,
            operator_axis,
            plan.gamma,
            nonlinear,
            settings,
            _namespace_of(state).__name__,
            str(state.dtype),
            config.replay_model_id,
            config.replay_reference_regime,
            config.forcing_breakpoints,
            tuple((event.time, event.name) for event in config.impulses),
        )

    def _validate_schedule_provenance(
        self, schedule: AdaptiveStepSchedule, config: RunConfig, plan: RunPlan
    ) -> None:
        """Reject known structural incompatibility before any replay step.

        Raises:
            ValueError: If required provenance is absent or a checked field differs.
        """
        recorded = schedule.provenance
        if recorded is None:
            if config.replay_require_provenance or config.impulses:
                msg = "Adaptive schedule has no provenance; discover a verified mesh"
                raise ValueError(msg)
            return
        active = self._schedule_provenance(config, plan)
        for name in (
            "method",
            "state_shape",
            "axis_names",
            "operator_axis",
            "gamma",
            "nonlinear_signature",
            "model_id",
            "forcing_breakpoints",
            "impulse_signature",
        ):
            if getattr(recorded, name) != getattr(active, name):
                msg = (
                    f"Adaptive schedule provenance {name} mismatch: "
                    f"recorded {getattr(recorded, name)!r}, "
                    f"configured {getattr(active, name)!r}; discover a fresh mesh"
                )
                raise ValueError(msg)

    # ------------------------------------------------------------------
    # Axis / operator helpers
    # ------------------------------------------------------------------

    def _resolve_operator_axis(self) -> None:
        """Resolve operator axis index/length lazily."""
        if self._op_axis_idx is None or self._op_axis_len is None:
            self._op_axis_idx = self.core.axis_index(self._op_axis)
            self._op_axis_len = int(self.state_shape[self._op_axis_idx])

    def _require_op_axis_len(self) -> int:
        """Return resolved operator axis length.

        Raises:
            RuntimeError: If axis length is not available after resolution.
        """
        self._resolve_operator_axis()
        if self._op_axis_len is None:
            raise RuntimeError(_INTERNAL_ERROR_OP_AXIS_MSG)
        return int(self._op_axis_len)

    def _validate_operator_sizes(
        self,
        left_op: OperatorLike,
        right_op: OperatorLike,
    ) -> None:
        """Validate operator sizes against configured operator axis.

        Args:
            left_op: Left operator.
            right_op: Right operator.

        Raises:
            ValueError: If operator sizes do not match the configured axis length.
        """
        axis_len = self._require_op_axis_len()

        left_n = int(left_op.shape[0])
        right_n = int(right_op.shape[0])

        if left_n != axis_len:
            raise ValueError(
                _OPERATOR_AXIS_LEN_ERROR_MSG.format(
                    axis_len=axis_len,
                    op_size=left_n,
                )
            )
        if right_n != axis_len:
            raise ValueError(
                _OPERATOR_AXIS_LEN_ERROR_MSG.format(
                    axis_len=axis_len,
                    op_size=right_n,
                )
            )

    @staticmethod
    def _as_scipy_operator(op: OperatorLike) -> ScipyOperator:
        """Convert an OperatorLike to a backend-supported operator type.

        NumPy and two-dimensional SciPy CSR/CSC operators retain their paths.
        Registered eager operators pass through without coercion; pair selection
        and original residual checks happen in implicit_solve.

        Args:
            op: Operator-like object.

        Returns:
            Operator as a supported SciPy/NumPy operator type.

        Raises:
            TypeError: If op is not a supported operator type for this backend.
            ValueError: If a SciPy sparse operator is not two-dimensional.
        """
        if isinstance(op, np.ndarray):
            return cast("NDArray[np.floating]", op)

        if isinstance(op, (csr_matrix, csc_matrix, csr_array, csc_array)):
            if op.ndim != 2:
                msg = "SciPy sparse operators must be two-dimensional"
                raise ValueError(msg)
            return op

        if _is_registered_operator(op):
            return cast("ApplicableOperator", op)

        raise TypeError(_UNSUPPORTED_OPERATOR_TYPE_MSG)

    @staticmethod
    def _as_scipy_matrix(
        op: OperatorLike,
    ) -> NDArray[np.floating] | csr_matrix | csc_matrix | csr_array | csc_array:
        """Require an assembled Jacobian for matrix-building numerical methods.

        Returns:
            Existing assembled NumPy or two-dimensional SciPy CSR/CSC operator.

        Raises:
            TypeError: If an action would be used as an assembled Jacobian.
            ValueError: If a SciPy sparse operator is not two-dimensional.
        """
        if isinstance(op, np.ndarray):
            return cast("NDArray[np.floating]", op)
        if isinstance(op, (csr_matrix, csc_matrix, csr_array, csc_array)):
            if op.ndim != 2:
                msg = "SciPy sparse operators must be two-dimensional"
                raise ValueError(msg)
            return op
        msg = (
            "Jacobian-driven matrix builders require an assembled NumPy "
            "or 2D CSR/CSC operator"
        )
        raise TypeError(msg)

    def _reshape_for_solve(
        self,
        rhs: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], tuple[int, ...]]:
        """
        Reshape a full state tensor into 2D (axis_len, batch).

        Args:
            rhs: Full tensor input array.

        Returns:
            rhs2d: 2D reshaped array for implicit_solve.
            original_shape: Original full tensor shape.
        """
        self._resolve_operator_axis()
        rhs2d, original_shape, _ = self.core.reshape_for_axis_solve(rhs, self._op_axis)
        return rhs2d, original_shape

    def _unreshape_after_solve(
        self,
        out2d: NDArray[np.floating],
        original_shape: tuple[int, ...],
    ) -> NDArray[np.floating]:
        """
        Inverse of _reshape_for_solve.

        Args:
            out2d: 2D output array from implicit_solve.
            original_shape: Original full tensor shape.

        Returns:
            Full tensor output array.
        """
        return self.core.unreshape_from_axis_solve(out2d, original_shape, self._op_axis)

    def _apply_operator_solve_with_ops(
        self,
        x: NDArray[np.floating],
        *,
        predictor: PredictorLike | None,
        left_op: OperatorLike | None,
        right_op: OperatorLike | None,
        out: NDArray[np.floating],
    ) -> None:
        """Compute out = S(x) where S is defined by (predictor, left_op, right_op).

        If left_op/right_op are None, this degenerates to out = x (copy).

        Args:
            x: Input state-like tensor.
            predictor: Optional predictor operator.
            left_op: Left implicit operator.
            right_op: Right implicit operator.
            out: Output array to write.
        """
        if left_op is None or right_op is None:
            np.copyto(out, x)
            return

        self._validate_operator_sizes(left_op, right_op)
        x2d, original_shape = self._reshape_for_solve(x)

        if predictor is not None:
            x2d = np.asarray(predictor @ x2d, dtype=self.dtype)

        left_s = self._as_scipy_operator(left_op)
        right_s = self._as_scipy_operator(right_op)

        out2d = np.asarray(implicit_solve(left_s, right_s, x2d), dtype=self.dtype)
        out_arr = self._unreshape_after_solve(out2d, original_shape)
        np.copyto(out, out_arr)

    def _apply_operator_matmul(
        self,
        op: OperatorLike,
        x: NDArray[np.floating],
        out: NDArray[np.floating],
    ) -> None:
        """Compute out = op @ x along the operator axis.

        Args:
            op: Operator acting along the configured axis.
            x: Input state-like tensor.
            out: Output array to write.
        """
        self._validate_operator_sizes(op, op)  # single-op: left=right
        x2d, original_shape = self._reshape_for_solve(x)
        op_s = self._as_scipy_operator(op)
        y2d = op_s @ x2d
        y_arr = self._unreshape_after_solve(
            np.asarray(y2d, dtype=self.dtype), original_shape
        )
        np.copyto(out, y_arr)

    @staticmethod
    def _normalize_ops_tuple(
        ops: CoreOperators,
    ) -> tuple[PredictorLike | None, OperatorLike | None, OperatorLike | None]:
        """
        Normalize a 2- or 3-tuple operator spec to (predictor, L, R).

        Args:
            ops: Operator spec tuple.

        Returns:
            Tuple of (predictor, L, R) operators.

        Raises:
            ValueError: If ops is not a 2- or 3-tuple.
        """
        if len(ops) == 2:
            left_op, right_op = ops
            return None, left_op, right_op
        if len(ops) == 3:
            predictor, left_op, right_op = ops
            return predictor, left_op, right_op
        raise ValueError(_OPERATORS_ERROR_MSG)

    def _resolve_stage_operators(
        self,
        spec: CoreOperators | StageOperatorFactory | None,
        *,
        dt: float,
        scale: float,
        ctx: StageOperatorContext,
    ) -> tuple[PredictorLike | None, OperatorLike | None, OperatorLike | None]:
        """
        Resolve a stage operator spec (tuple or factory) to (predictor, L, R).

        Args:
            spec: Operator spec (tuple or factory) or None for identity.
            dt: Full-step dt for operator factory context.
            scale: Stage scaling factor for dt-dependent operators.
            ctx: Stage operator context.

        Returns:
            Tuple of (predictor, L, R) operators, or (None, None, None) if spec is None.
        """
        if spec is None:
            return None, None, None

        resolved: CoreOperators = spec(dt, scale, ctx) if callable(spec) else spec
        return self._normalize_ops_tuple(resolved)

    def _identity_operator(self) -> NDArray[np.floating]:
        """Return a dense identity operator sized to the operator axis."""
        n = self._require_op_axis_len()
        return np.eye(n, dtype=self.dtype)

    def _apply_implicit(self, params: ImplicitStageParams) -> None:
        """Resolve operators from params.spec and apply implicit mapping.

        Args:
            params: Implicit stage bundle.
        """
        if params.spec is None:
            np.copyto(params.out, params.x)
            return

        ctx = StageOperatorContext(
            t=float(params.t_stage),
            y=params.y_stage,
            stage=params.stage,
        )
        predictor, left_op, right_op = self._resolve_stage_operators(
            params.spec,
            dt=params.dt,
            scale=params.scale,
            ctx=ctx,
        )
        self._apply_operator_solve_with_ops(
            params.x,
            predictor=predictor,
            left_op=left_op,
            right_op=right_op,
            out=params.out,
        )

    def _apply_additive_implicit(  # noqa: PLR0913
        self,
        spec: CoreOperators | StageOperatorFactory | None,
        *,
        dt: float,
        scale: float,
        t_stage: float,
        y_stage: NDArray[np.floating],
        stage: str,
        base: NDArray[np.floating],
        addition: NDArray[np.floating],
        out: NDArray[np.floating],
    ) -> None:
        """Solve ``L y = R base + addition`` for an additive IMEX stage.

        Unlike :meth:`_apply_implicit`, the right operator applies only to
        the prior state. This is required by additive trapezoidal formulas;
        applying ``R`` to an explicit increment introduces an order-two
        cross term that is not part of the target differential equation.

        Raises:
            RuntimeError: If the base and addition state shapes differ.
        """
        if spec is None:
            np.add(base, addition, out=out)
            return

        ctx = StageOperatorContext(
            t=float(t_stage),
            y=y_stage,
            stage=stage,
        )
        predictor, left_op, right_op = self._resolve_stage_operators(
            spec,
            dt=dt,
            scale=scale,
            ctx=ctx,
        )
        if left_op is None or right_op is None:
            np.add(base, addition, out=out)
            return

        self._validate_operator_sizes(left_op, right_op)
        base_2d, original_shape = self._reshape_for_solve(base)
        addition_2d, addition_shape = self._reshape_for_solve(addition)
        if addition_shape != original_shape:
            msg = "additive implicit stage shapes must match"
            raise RuntimeError(msg)
        if predictor is not None:
            base_2d = np.asarray(predictor @ base_2d, dtype=self.dtype)
            addition_2d = np.asarray(predictor @ addition_2d, dtype=self.dtype)

        left_s = self._as_scipy_operator(left_op)
        right_s = self._as_scipy_operator(right_op)
        rhs_2d = np.asarray(right_s @ base_2d, dtype=self.dtype) + addition_2d
        if issparse(left_s):
            if self._sparse_identity is None:
                self._sparse_identity = identity(
                    left_s.shape[0],
                    dtype=self.dtype,
                    format="csr",
                )
            identity_op: ScipyOperator = self._sparse_identity
        else:
            identity_op = self._identity_operator()
        out_2d = np.asarray(
            implicit_solve(left_s, identity_op, rhs_2d),
            dtype=self.dtype,
        )
        np.copyto(out, self._unreshape_after_solve(out_2d, original_shape))

    def _reshape_array_for_solve(
        self,
        value: Array,
    ) -> tuple[Array, tuple[int, ...], tuple[int, ...]]:
        """Move the operator axis first and flatten the remaining axes.

        Returns:
            Two-dimensional value, original shape, and forward permutation.

        Raises:
            RuntimeError: If the configured operator axis cannot be resolved.
        """
        self._resolve_operator_axis()
        if self._op_axis_idx is None:
            raise RuntimeError(_INTERNAL_ERROR_OP_AXIS_MSG)

        xp = _namespace_of(value)
        original_shape = value.shape
        axes = (
            self._op_axis_idx,
            *(
                index
                for index in range(len(original_shape))
                if index != self._op_axis_idx
            ),
        )
        moved = xp.permute_dims(value, axes)
        reshaped = xp.reshape(moved, (original_shape[self._op_axis_idx], -1))
        return cast("Array", reshaped), original_shape, axes

    @staticmethod
    def _unreshape_array_after_solve(
        value: Array,
        original_shape: tuple[int, ...],
        axes: tuple[int, ...],
    ) -> Array:
        """Undo :meth:`_reshape_array_for_solve` in the active namespace.

        Returns:
            State tensor with ``original_shape``.
        """
        xp = _namespace_of(value)
        moved_shape = (
            original_shape[axes[0]],
            *(original_shape[index] for index in axes[1:]),
        )
        moved = xp.reshape(value, moved_shape)
        inverse = tuple(axes.index(index) for index in range(len(axes)))
        return cast("Array", xp.permute_dims(moved, inverse))

    @staticmethod
    def _operator_array(op: object, reference: Array) -> Array:
        """Convert a dense-capable operator to ``reference``'s namespace.

        Returns:
            Dense operator array in the reference namespace.

        Raises:
            TypeError: If an action/registered operator would be densified.
        """
        if issparse(op) and not isinstance(reference, np.ndarray):
            msg = "SciPy sparse operators require NumPy states"
            raise TypeError(msg)
        if isinstance(op, ActionOperator) or (
            not isinstance(
                op, (np.ndarray, csr_matrix, csc_matrix, csr_array, csc_array)
            )
            and _is_registered_operator(op)
        ):
            msg = "action operators cannot be converted to dense arrays"
            raise TypeError(msg)
        xp = _namespace_of(reference)
        toarray = getattr(op, "toarray", None)
        value = toarray() if callable(toarray) else op
        return cast("Array", xp.asarray(value, dtype=reference.dtype))

    def _apply_operator_matmul_array(self, op: OperatorLike, x: Array) -> Array:
        """Apply an operator along the configured axis without host coercion.

        Returns:
            Operator product in ``x``'s namespace.
        """
        self._validate_operator_sizes(op, op)
        xp = _namespace_of(x)
        x2d, original_shape, axes = self._reshape_array_for_solve(x)
        if isinstance(op, ActionOperator):
            y2d = op @ x2d
        else:
            op_array = self._operator_array(op, x)
            y2d = cast("Array", xp.matmul(op_array, x2d))
        return self._unreshape_array_after_solve(y2d, original_shape, axes)

    def _apply_predictor_array(
        self,
        predictor: PredictorLike,
        value: Array,
    ) -> Array:
        """Apply the deliberately shape-free predictor protocol to an array.

        Returns:
            Predictor product with the original state shape restored.
        """
        xp = _namespace_of(value)
        value_2d, original_shape, axes = self._reshape_array_for_solve(value)
        predictor_array = self._operator_array(predictor, value)
        result_2d = cast("Array", xp.matmul(predictor_array, value_2d))
        return self._unreshape_array_after_solve(
            result_2d,
            original_shape,
            axes,
        )

    def _apply_operator_solve_array(
        self,
        x: Array,
        *,
        predictor: PredictorLike | None,
        left_op: OperatorLike | None,
        right_op: OperatorLike | None,
    ) -> Array:
        """Apply an implicit mapping in ``x``'s namespace.

        Returns:
            Mapped state tensor.
        """
        if left_op is None or right_op is None:
            return x

        self._validate_operator_sizes(left_op, right_op)
        xp = _namespace_of(x)
        x2d, original_shape, axes = self._reshape_array_for_solve(x)
        if predictor is not None:
            predictor_array = self._operator_array(predictor, x)
            x2d = cast("Array", xp.matmul(predictor_array, x2d))

        out2d = implicit_solve(left_op, right_op, x2d)
        return self._unreshape_array_after_solve(out2d, original_shape, axes)

    def _apply_implicit_array(  # noqa: PLR0913
        self,
        spec: CoreOperators | StageOperatorFactory | None,
        *,
        dt: float,
        scale: float,
        t_stage: float,
        y_stage: Array,
        stage: str,
        x: Array,
    ) -> Array:
        """Resolve and apply an implicit stage without mutable scratch arrays.

        Returns:
            Stage result in ``x``'s namespace.
        """
        if spec is None:
            return x

        ctx = StageOperatorContext(t=t_stage, y=y_stage, stage=stage)
        predictor, left_op, right_op = self._resolve_stage_operators(
            spec,
            dt=dt,
            scale=scale,
            ctx=ctx,
        )
        return self._apply_operator_solve_array(
            x,
            predictor=predictor,
            left_op=left_op,
            right_op=right_op,
        )

    def _apply_additive_implicit_array(  # noqa: PLR0913
        self,
        spec: CoreOperators | StageOperatorFactory | None,
        *,
        dt: float,
        scale: float,
        t_stage: float,
        y_stage: Array,
        stage: str,
        base: Array,
        addition: Array,
    ) -> Array:
        """Solve ``L y = R base + addition`` in the active namespace.

        Returns:
            The additive implicit stage result.
        """
        xp = _namespace_of(base)
        if spec is None:
            return cast("Array", xp.add(base, addition))

        ctx = StageOperatorContext(t=t_stage, y=y_stage, stage=stage)
        predictor, left_op, right_op = self._resolve_stage_operators(
            spec,
            dt=dt,
            scale=scale,
            ctx=ctx,
        )
        if left_op is None or right_op is None:
            return cast("Array", xp.add(base, addition))

        base_input = base
        addition_input = addition
        if predictor is not None:
            base_input = self._apply_predictor_array(predictor, base)
            addition_input = self._apply_predictor_array(
                predictor,
                addition,
            )
        implicit_rhs = cast(
            "Array",
            xp.add(
                self._apply_operator_matmul_array(right_op, base_input),
                addition_input,
            ),
        )
        return self._apply_operator_solve_array(
            implicit_rhs,
            predictor=None,
            left_op=left_op,
            right_op=self._identity_array(base),
        )

    def _identity_array(self, reference: Array) -> Array:
        """Return an operator-axis identity in ``reference``'s namespace."""
        xp = _namespace_of(reference)
        return cast(
            "Array",
            xp.eye(self._require_op_axis_len(), dtype=reference.dtype),
        )

    def _build_dense_stage_operators(
        self,
        base_op: OperatorLike,
        reference: Array,
        *,
        dt_scale: float,
        trapezoidal: bool,
    ) -> tuple[Array, Array]:
        """Build implicit Euler or trapezoidal dense operators natively.

        Returns:
            Left and right stage operators.
        """
        xp = _namespace_of(reference)
        base = self._operator_array(base_op, reference)
        identity_op = self._identity_array(reference)
        scale = 0.5 * dt_scale if trapezoidal else dt_scale
        scaled = xp.multiply(base, scale)
        left_op = cast("Array", xp.subtract(identity_op, scaled))
        right_op = (
            cast("Array", xp.add(identity_op, scaled)) if trapezoidal else identity_op
        )
        return left_op, right_op

    def _linearized_residual_array(
        self,
        rhs_func: RHSFunction,
        jacobian: JacobianFunction,
        *,
        t: float,
        y: Array,
    ) -> tuple[OperatorLike, Array]:
        """Return a Jacobian and ``f(t, y) - J @ y`` natively.

        Returns:
            Jacobian operator and linearization residual.
        """
        xp = _namespace_of(y)
        rhs = self._rhs_array(rhs_func, t, y)
        jac = jacobian(t, y)
        jac_y = self._apply_operator_matmul_array(jac, y)
        residual = cast("Array", xp.subtract(rhs, jac_y))
        return jac, residual

    def _imex_euler_array_once(
        self,
        rhs_func: RHSFunction,
        *,
        t: float,
        dt: float,
        y: Array,
        op_spec: CoreOperators | StageOperatorFactory | None,
    ) -> Array:
        """Take one functional IMEX Euler step.

        Returns:
            Next state in ``y``'s namespace.
        """
        xp = _namespace_of(y)
        rhs = self._rhs_array(rhs_func, t, y)
        explicit = cast("Array", xp.add(y, xp.multiply(rhs, dt)))
        return self._apply_implicit_array(
            op_spec,
            dt=dt,
            scale=1.0,
            t_stage=t + dt,
            y_stage=y,
            stage="be",
            x=explicit,
        )

    def _imex_trbdf2_array_once(  # noqa: PLR0913, PLR0914
        self,
        rhs_func: RHSFunction,
        *,
        t: float,
        dt: float,
        y: Array,
        operators_tr: CoreOperators | StageOperatorFactory | None,
        operators_bdf2: CoreOperators | StageOperatorFactory | None,
        gamma: float,
    ) -> Array:
        """Take one functional IMEX TR-BDF2 step.

        Returns:
            Next state in ``y``'s namespace.
        """
        xp = _namespace_of(y)
        denom = 2.0 - gamma
        d = (1.0 - gamma) / denom
        a_y1 = 1.0 / (gamma * denom)
        b_yn = -((1.0 - gamma) ** 2) / (gamma * denom)

        f_n = self._rhs_array(rhs_func, t, y)
        dt1 = gamma * dt
        t1 = t + dt1
        state_pred = cast("Array", xp.add(y, xp.multiply(f_n, dt1)))
        f_pred = self._rhs_array(rhs_func, t1, state_pred)
        average_rhs = xp.multiply(xp.add(f_n, f_pred), 0.5 * dt1)
        stage_rhs = cast("Array", xp.add(y, average_rhs))
        y_stage1 = self._apply_implicit_array(
            operators_tr,
            dt=dt,
            scale=gamma,
            t_stage=t1,
            y_stage=state_pred,
            stage="tr",
            x=stage_rhs,
        )

        f_stage1 = self._rhs_array(rhs_func, t1, y_stage1)
        extrapolated = xp.add(
            xp.multiply(f_stage1, 1.0 / gamma),
            xp.multiply(f_n, -((1.0 - gamma) / gamma)),
        )
        final_rhs = xp.add(
            xp.add(
                xp.multiply(y_stage1, a_y1),
                xp.multiply(y, b_yn),
            ),
            xp.multiply(extrapolated, d * dt),
        )
        return self._apply_implicit_array(
            operators_bdf2,
            dt=dt,
            scale=d,
            t_stage=t + dt,
            y_stage=y_stage1,
            stage="bdf2",
            x=cast("Array", final_rhs),
        )

    def _implicit_euler_array_once(
        self,
        rhs_func: RHSFunction,
        jacobian: JacobianFunction,
        *,
        t: float,
        dt: float,
        y: Array,
    ) -> Array:
        """Take one linearly implicit Euler step natively.

        Returns:
            Next state in ``y``'s namespace.
        """
        xp = _namespace_of(y)
        jac, residual = self._linearized_residual_array(
            rhs_func,
            jacobian,
            t=t,
            y=y,
        )
        left_op, right_op = self._build_dense_stage_operators(
            jac,
            y,
            dt_scale=dt,
            trapezoidal=False,
        )
        solve_rhs = cast("Array", xp.add(y, xp.multiply(residual, dt)))
        return self._apply_operator_solve_array(
            solve_rhs,
            predictor=None,
            left_op=left_op,
            right_op=right_op,
        )

    def _evaluate_additive_runge_kutta_array(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        tableau: AdditiveRungeKuttaTableau,
        op_factory: StageOperatorFactory,
        t: float,
        dt: float,
        y: Array,
    ) -> tuple[Array, Array]:
        """Evaluate one paired explicit/DIRK tableau functionally.

        The factory must build an implicit-Euler left operator
        ``I - dt * scale * A``. Its right operator is intentionally ignored:
        additive DIRK stages solve the left system against an assembled stage
        base rather than applying a complete one-step propagator.

        Returns:
            High- and embedded-order states in ``y``'s namespace.
        """

        def solve_stage(
            stage_index: int,
            stage_time: float,
            stage_scale: float,
            stage_base: Array,
        ) -> Array:
            ctx = StageOperatorContext(
                t=stage_time,
                y=stage_base,
                stage=f"ark3-{stage_index}",
                extra={
                    "tableau": tableau.name,
                    "stage_index": stage_index,
                    "stage_scale": stage_scale,
                },
            )
            predictor, left_op, _right_op = self._resolve_stage_operators(
                op_factory,
                dt=dt,
                scale=stage_scale,
                ctx=ctx,
            )
            if predictor is not None:
                msg = "Additive Runge-Kutta stage factories cannot use a predictor"
                raise ValueError(msg)
            return self._apply_operator_solve_array(
                stage_base,
                predictor=None,
                left_op=left_op,
                right_op=self._identity_array(stage_base),
            )

        result = evaluate_additive_runge_kutta(
            tableau=tableau,
            t=t,
            dt=dt,
            y=y,
            explicit_rhs=lambda stage_time, stage_state: self._rhs_array(
                rhs_func,
                stage_time,
                stage_state,
            ),
            solve_implicit_stage=solve_stage,
            weighted_state=self._weighted_rk_state,
        )
        return result.state, result.embedded_state

    @staticmethod
    def _weighted_array_state(
        base: Array,
        base_weight: float,
        weights: tuple[float, ...],
        stages: Sequence[Array],
    ) -> Array:
        """Return a weighted state/stage sum in ``base``'s namespace."""
        xp = _namespace_of(base)
        result = cast("Array", xp.multiply(base, base_weight))
        for weight, stage in zip(weights, stages, strict=True):
            # A weight that includes a scanned step size is an array.
            if not isinstance(weight, float) or weight != 0.0:
                result = cast(
                    "Array",
                    xp.add(result, xp.multiply(stage, weight)),
                )
        return result

    def _evaluate_rosenbrock_w_array(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        jacobian: JacobianFunction,
        *,
        tableau: RosenbrockWTableau,
        t: float,
        dt: float,
        y: Array,
    ) -> tuple[Array, Array]:
        """Evaluate one dense Rosenbrock-W tableau in ``y``'s namespace.

        Returns:
            Accepted and embedded states.
        """
        jac = jacobian(t, y)
        left_op, right_op = self._build_dense_stage_operators(
            jac,
            y,
            dt_scale=tableau.gamma * dt,
            trapezoidal=False,
        )

        def solve(stage_rhs: Array) -> Array:
            return self._apply_operator_solve_array(
                stage_rhs,
                predictor=None,
                left_op=left_op,
                right_op=right_op,
            )

        return evaluate_rosenbrock_w_tableau(
            tableau=tableau,
            t=t,
            dt=dt,
            y=y,
            rhs=lambda stage_time, stage_state: self._rhs_array(
                rhs_func,
                stage_time,
                stage_state,
            ),
            solve=solve,
            weighted_sum=self._weighted_array_state,
        )

    def _imex_heun_tr_array_once(
        self,
        rhs_func: RHSFunction,
        *,
        op_spec: CoreOperators | StageOperatorFactory | None,
        t: float,
        dt: float,
        y: Array,
    ) -> Array:
        """Take one complete Heun--trapezoidal step without estimating error.

        Returns:
            Full-step state in the input namespace.
        """
        xp = _namespace_of(y)
        f_n = self._rhs_array(rhs_func, t, y)
        low_increment = cast("Array", xp.multiply(f_n, dt))
        state_pred = cast("Array", xp.add(y, low_increment))
        y_low = self._apply_additive_implicit_array(
            op_spec,
            dt=dt,
            scale=1.0,
            t_stage=t + dt,
            y_stage=state_pred,
            stage="tr-predictor",
            base=y,
            addition=low_increment,
        )
        f_pred = self._rhs_array(rhs_func, t + dt, y_low)
        high_increment = cast("Array", xp.multiply(xp.add(f_n, f_pred), 0.5 * dt))
        return self._apply_additive_implicit_array(
            op_spec,
            dt=dt,
            scale=1.0,
            t_stage=t + dt,
            y_stage=y_low,
            stage="tr",
            base=y,
            addition=high_increment,
        )

    def _attempt_imex_heun_tr_array_step(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        op_spec: CoreOperators | StageOperatorFactory | None,
        t: float,
        dt: float,
        y: Array,
        estimate_error: bool,
    ) -> tuple[Array, Array]:
        """Estimate the full-step error from complete split-step refinement.

        Returns:
            Full-step state and cubic local error estimate (zero when unused).
        """
        xp = _namespace_of(y)
        y_high = self._imex_heun_tr_array_once(
            rhs_func, op_spec=op_spec, t=t, dt=dt, y=y
        )
        if not estimate_error:
            return y_high, cast("Array", xp.zeros_like(y_high))
        y_half = self._imex_heun_tr_array_once(
            rhs_func, op_spec=op_spec, t=t, dt=0.5 * dt, y=y
        )
        y_two_half = self._imex_heun_tr_array_once(
            rhs_func, op_spec=op_spec, t=t + 0.5 * dt, dt=0.5 * dt, y=y_half
        )
        # The accepted state is the full step: its leading local error is
        # 4/3 of the refinement difference, rather than the fine-step 1/3.
        error = cast("Array", xp.multiply(xp.subtract(y_two_half, y_high), 4.0 / 3.0))
        return y_high, error

    def _attempt_array_implicit_step(  # noqa: C901, PLR0911, PLR0912, PLR0913, PLR0914, PLR0915
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        t: float,
        dt: float,
        y: Array,
        history: tuple[Array, ...] = (),
        estimate_error: bool = True,
    ) -> tuple[Array, Array, int]:
        """Attempt any implicit/IMEX method with functional array operations.

        Returns:
            Candidate state, error estimate, and method order.

        Raises:
            RuntimeError: If the resolved plan is internally inconsistent.
        """
        xp = _namespace_of(y)

        if plan.method == "imex-ark3":
            if not callable(plan.op_default):
                msg = "Internal error: additive Runge-Kutta factory is missing"
                raise RuntimeError(msg)
            additive_tableau = ADDITIVE_RUNGE_KUTTA_TABLEAUS[plan.method]
            high, embedded = self._evaluate_additive_runge_kutta_array(
                rhs_func,
                tableau=additive_tableau,
                op_factory=plan.op_default,
                t=t,
                dt=dt,
                y=y,
            )
            return (
                high,
                cast("Array", xp.subtract(high, embedded)),
                additive_tableau.embedded_order,
            )

        if plan.method == "imex-euler":
            # Only the error estimate uses the full step; the accepted state is the
            # two-half-step result.
            y_full = None
            if estimate_error:
                y_full = self._imex_euler_array_once(
                    rhs_func,
                    t=t,
                    dt=dt,
                    y=y,
                    op_spec=plan.op_default,
                )
            y_half = self._imex_euler_array_once(
                rhs_func,
                t=t,
                dt=0.5 * dt,
                y=y,
                op_spec=plan.op_default,
            )
            y_two_half = self._imex_euler_array_once(
                rhs_func,
                t=t + 0.5 * dt,
                dt=0.5 * dt,
                y=y_half,
                op_spec=plan.op_default,
            )
            if y_full is None:
                return y_two_half, cast("Array", xp.zeros_like(y_two_half)), 1
            error = cast("Array", xp.subtract(y_two_half, y_full))
            return y_two_half, error, 1

        if plan.method == "imex-heun-tr":
            y_high, error = self._attempt_imex_heun_tr_array_step(
                rhs_func,
                op_spec=plan.op_default,
                t=t,
                dt=dt,
                y=y,
                estimate_error=estimate_error,
            )
            return y_high, error, 2

        if plan.method == "imex-trbdf2":
            if plan.gamma is None:
                raise RuntimeError(_INTERNAL_ERROR_GAMMA_MSG)
            # Only the error estimate uses the full step; the accepted state is the
            # two-half-step result.
            y_full = None
            if estimate_error:
                y_full = self._imex_trbdf2_array_once(
                    rhs_func,
                    t=t,
                    dt=dt,
                    y=y,
                    operators_tr=plan.op_tr,
                    operators_bdf2=plan.op_bdf2,
                    gamma=plan.gamma,
                )
            y_half = self._imex_trbdf2_array_once(
                rhs_func,
                t=t,
                dt=0.5 * dt,
                y=y,
                operators_tr=plan.op_tr,
                operators_bdf2=plan.op_bdf2,
                gamma=plan.gamma,
            )
            y_two_half = self._imex_trbdf2_array_once(
                rhs_func,
                t=t + 0.5 * dt,
                dt=0.5 * dt,
                y=y_half,
                operators_tr=plan.op_tr,
                operators_bdf2=plan.op_bdf2,
                gamma=plan.gamma,
            )
            if y_full is None:
                return y_two_half, cast("Array", xp.zeros_like(y_two_half)), 2
            return y_two_half, cast("Array", xp.subtract(y_two_half, y_full)), 2

        if plan.jacobian is None:
            raise RuntimeError(_INTERNAL_ERROR_OP_AXIS_MSG)

        if plan.method == "implicit-euler":
            # Only the error estimate uses the full step; the accepted state is the
            # two-half-step result.
            y_full = None
            if estimate_error:
                y_full = self._implicit_euler_array_once(
                    rhs_func,
                    plan.jacobian,
                    t=t,
                    dt=dt,
                    y=y,
                )
            y_half = self._implicit_euler_array_once(
                rhs_func,
                plan.jacobian,
                t=t,
                dt=0.5 * dt,
                y=y,
            )
            y_two_half = self._implicit_euler_array_once(
                rhs_func,
                plan.jacobian,
                t=t + 0.5 * dt,
                dt=0.5 * dt,
                y=y_half,
            )
            if y_full is None:
                return y_two_half, cast("Array", xp.zeros_like(y_two_half)), 1
            return y_two_half, cast("Array", xp.subtract(y_two_half, y_full)), 1

        if plan.method == "trapezoidal":
            jac, residual = self._linearized_residual_array(
                rhs_func,
                plan.jacobian,
                t=t,
                y=y,
            )
            left_op, right_op = self._build_dense_stage_operators(
                jac,
                y,
                dt_scale=dt,
                trapezoidal=True,
            )
            mapped = self._apply_operator_matmul_array(right_op, y)
            solve_rhs = cast("Array", xp.add(mapped, xp.multiply(residual, dt)))
            y_high = self._apply_operator_solve_array(
                solve_rhs,
                predictor=None,
                left_op=left_op,
                right_op=self._identity_array(y),
            )
            if not estimate_error:
                return y_high, cast("Array", xp.zeros_like(y_high)), 2
            y_low = self._implicit_euler_array_once(
                rhs_func,
                plan.jacobian,
                t=t,
                dt=dt,
                y=y,
            )
            return y_high, cast("Array", xp.subtract(y_high, y_low)), 2

        if plan.method == "bdf2":
            bdf_tableau = select_multistep_tableau(BDF2, len(history))
            jac, residual = self._linearized_residual_array(
                rhs_func,
                plan.jacobian,
                t=t,
                y=y,
            )
            jac_array = self._operator_array(jac, y)
            identity_op = self._identity_array(y)

            def solve(alpha_zero: float, dt_beta: float, solve_rhs: Array) -> Array:
                left_op = cast(
                    "Array",
                    xp.subtract(
                        xp.multiply(identity_op, alpha_zero),
                        xp.multiply(jac_array, dt_beta),
                    ),
                )
                return self._apply_operator_solve_array(
                    solve_rhs,
                    predictor=None,
                    left_op=left_op,
                    right_op=identity_op,
                )

            known_states = (y, *history[: bdf_tableau.stored_state_history])
            y_high = evaluate_linearly_implicit_bdf(
                tableau=bdf_tableau,
                dt=dt,
                known_states=known_states,
                residual=residual,
                solve=solve,
                weighted_sum=self._weighted_array_state,
            )
            if not estimate_error or bdf_tableau.order == 1:
                return (
                    y_high,
                    cast("Array", xp.zeros_like(y_high)),
                    bdf_tableau.order,
                )
            y_low = self._implicit_euler_array_once(
                rhs_func,
                plan.jacobian,
                t=t,
                dt=dt,
                y=y,
            )
            return (
                y_high,
                cast("Array", xp.subtract(y_high, y_low)),
                bdf_tableau.order,
            )

        if plan.method == "ros2":
            tableau = ROSENBROCK_W_TABLEAUS[plan.method]
            y_high, y_low = self._evaluate_rosenbrock_w_array(
                rhs_func,
                plan.jacobian,
                tableau=tableau,
                t=t,
                dt=dt,
                y=y,
            )
            error = cast("Array", xp.subtract(y_high, y_low))
            return y_high, error, tableau.controller_order

        raise RuntimeError(_UNKNOWN_METHOD_ERROR_MSG.format(method=plan.method))

    # ------------------------------------------------------------------
    # RHS evaluation helper (shape + dtype enforcement)
    # ------------------------------------------------------------------

    def _rhs_array(self, rhs_func: RHSFunction, t: Scalar, y: Array) -> Array:
        """Evaluate an RHS without converting it out of ``y``'s namespace.

        Args:
            rhs_func: RHS function F(t, y).
            t: Time.
            y: State array whose namespace owns this evaluation.

        Returns:
            RHS array in the same numerical ecosystem as ``y``.

        Raises:
            TypeError: If the RHS result is not an Array-API array.
            ValueError: If the RHS result has an unexpected shape.
        """
        xp = _namespace_of(y)
        # Preserve traced scalar times. Coercing here with ``float`` would
        # concretize JAX tracers and prevent callers from placing fixed steps
        # inside backend-native loop primitives such as ``jax.lax.scan``.
        result = rhs_func(t, y)
        result_xp = _namespace_of(result)
        if result_xp is not xp:
            msg = (
                "rhs_func must preserve the input array namespace; "
                f"got {result_xp!r}, expected {xp!r}."
            )
            raise TypeError(msg)
        if result.shape != self.state_shape:
            raise ValueError(
                _RHS_SHAPE_ERROR_MSG.format(
                    actual=result.shape,
                    expected=self.state_shape,
                )
            )
        return result

    def _rhs_into(
        self,
        out: NDArray[np.floating],
        rhs_func: RHSFunction,
        t: float,
        y: NDArray[np.floating],
    ) -> None:
        """Evaluate RHS into out with shape enforcement.

        Args:
            out: Output buffer to write into.
            rhs_func: RHS function F(t, y).
            t: Time.
            y: State.

        Raises:
            ValueError: If RHS returns an array with an unexpected shape.
        """
        f = np.asarray(rhs_func(float(t), y), dtype=self.dtype)
        if f.shape != self.state_shape:
            raise ValueError(
                _RHS_SHAPE_ERROR_MSG.format(
                    actual=f.shape,
                    expected=self.state_shape,
                )
            )
        np.copyto(out, f)

    def _compute_linearized_residual(
        self,
        rhs_func: RHSFunction,
        jacobian: JacobianFunction,
        t: float,
        y: NDArray[np.floating],
    ) -> OperatorLike:
        """Compute J(t, y) and residual r = f - J y for linearized solves.

        Writes residual into ``self._f_extrap``.

        Returns:
            Jacobian operator J(t, y).
        """
        self._rhs_into(self._f_n, rhs_func, t, y)
        jac = jacobian(float(t), y)
        self._apply_operator_matmul(jac, y, self._f_pred)
        np.subtract(self._f_n, self._f_pred, out=self._f_extrap)
        return jac

    # ------------------------------------------------------------------
    # dt variability checks / operator spec validation
    # ------------------------------------------------------------------

    def _output_dt_is_uniform(self) -> bool:
        """Return True if the output time grid has uniform dt."""
        if self.core.n_timesteps <= 2:
            return True
        dtg = np.asarray(self.core.dt_grid, dtype=float)
        if dtg.size == 0:
            return True
        return bool(np.allclose(dtg, dtg[0]))

    def _require_factory_if_variable_dt(
        self,
        method: str,
        *,
        adaptive: bool,
        spec: CoreOperators | StageOperatorFactory | None,
        strict: bool,
    ) -> None:
        """Enforce operator factory requirement under variable dt.

        Args:
            method: Method name.
            adaptive: Whether adaptive stepping is enabled.
            spec: Operator spec to validate.
            strict: If True, raise; else warn.

        Raises:
            ValueError: If variable dt requires a factory but a static tuple is given.
        """
        variable_dt = adaptive or (not self._output_dt_is_uniform())
        if not variable_dt or spec is None or callable(spec):
            return

        if strict:
            raise ValueError(_FACTORY_REQUIRED_ERROR_MSG.format(method=method))
        warnings.warn(
            _FACTORY_REQUIRED_ERROR_MSG.format(method=method),
            RuntimeWarning,
            stacklevel=2,
        )

    @staticmethod
    def _require_jacobian(
        method: MethodName,
        jacobian: JacobianFunction | None,
    ) -> JacobianFunction:
        """Ensure a Jacobian is provided for linearly implicit methods.

        Args:
            method: Method name.
            jacobian: Optional Jacobian function.

        Returns:
            Jacobian function.

        Raises:
            ValueError: If Jacobian is missing.
        """
        if jacobian is None:
            msg = (
                f"Method '{method}' requires a jacobian(t, y) callable; none provided."
            )
            raise ValueError(msg)
        return jacobian

    @staticmethod
    def _resolve_gamma(method: MethodName, gamma: float | None) -> float | None:
        """
        Resolve TR-BDF2 gamma parameter.

        Args:
            method: Method name.
            gamma: User-provided gamma (or None for default).

        Returns:
            Resolved gamma for TR-BDF2, or None for non-TR-BDF2 methods.

        Raises:
            ValueError: If gamma is out of range for TR-BDF2.
        """
        if method != "imex-trbdf2":
            return None
        if gamma is None:
            gamma = float(2.0 - np.sqrt(2.0))
        gamma_f = float(gamma)
        if not (0.0 < gamma_f < 1.0):
            raise ValueError(_GAMMA_RANGE_ERROR_MSG)
        return gamma_f

    # ------------------------------------------------------------------
    # Minimal helper split to reduce _resolve_run_plan complexity (C901)
    # ------------------------------------------------------------------
    @staticmethod
    def _plan_for_explicit(
        method_in: MethodName,
        op_default: CoreOperators | StageOperatorFactory | None,
        *,
        strict: bool,
    ) -> RunPlan:
        """Build a RunPlan for explicit methods.

        Args:
            method_in: Explicit method name.
            op_default: Default operator spec (ignored for explicit methods).
            strict: If True, warn when operators are provided.

        Returns:
            RunPlan for the explicit method.
        """
        if op_default is not None:
            msg = (
                f"Method '{method_in}' is explicit; provided operators ignored. "
                "Use an 'imex-*' method for an implicit operator."
            )
            if strict:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        return RunPlan(
            method=method_in,
            gamma=None,
            op_default=None,
            op_tr=None,
            op_bdf2=None,
            jacobian=None,
        )

    def _plan_for_imex_single(
        self,
        method_in: MethodName,
        op_default: CoreOperators | StageOperatorFactory | None,
        *,
        strict: bool,
        adaptive: bool,
    ) -> RunPlan:
        """Build a RunPlan for IMEX Euler / IMEX Heun-TR.

        Args:
            method_in: Method ("imex-euler" or "imex-heun-tr").
            op_default: Default operator spec.
            strict: If True, invalid configuration raises.
            adaptive: Whether adaptive stepping is enabled.

        Returns:
            RunPlan for IMEX method, or an explicit fallback if strict=False and
            operators are missing.

        Raises:
            ValueError: If required operators are missing.
        """
        if op_default is None:
            if strict:
                raise ValueError(_MISSING_OPERATORS_ERROR_MSG.format(method=method_in))
            warnings.warn(
                (
                    f"{_MISSING_OPERATORS_ERROR_MSG.format(method=method_in)}; "
                    "falling back to explicit method."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            fallback: MethodName = "euler" if method_in == "imex-euler" else "heun"
            return RunPlan(
                method=fallback,
                gamma=None,
                op_default=None,
                op_tr=None,
                op_bdf2=None,
                jacobian=None,
            )

        self._require_factory_if_variable_dt(
            method_in,
            adaptive=adaptive,
            spec=op_default,
            strict=strict,
        )
        return RunPlan(
            method=method_in,
            gamma=None,
            op_default=op_default,
            op_tr=None,
            op_bdf2=None,
            jacobian=None,
        )

    def _plan_for_trbdf2(
        self,
        method_in: MethodName,
        *,
        gamma: float | None,
        operators: OperatorSpecs,
        strict: bool,
        adaptive: bool,
    ) -> RunPlan:
        """Build a RunPlan for IMEX TR-BDF2.

        Args:
            method_in: Method (must be "imex-trbdf2").
            gamma: TR-BDF2 gamma (resolved earlier).
            operators: Operator specifications for TR-BDF2. If stage-specific specs are
                not provided, they fall back to operators.default.
            strict: If True, invalid configuration raises.
            adaptive: Whether adaptive stepping is enabled.

        Returns:
            RunPlan for TR-BDF2, or a Heun fallback if strict=False and operators are
            missing.

        Raises:
            RuntimeError: If method_in is not "imex-trbdf2".
            ValueError: If required operators are missing.
        """
        if method_in != "imex-trbdf2":
            raise RuntimeError(_UNKNOWN_METHOD_ERROR_MSG.format(method=method_in))

        op_default = operators.default
        op_tr = operators.tr
        op_bdf2 = operators.bdf2

        op_tr_eff = op_tr if op_tr is not None else op_default
        op_bdf2_eff = op_bdf2 if op_bdf2 is not None else op_default

        if op_tr_eff is None and op_bdf2_eff is None:
            if strict:
                raise ValueError(_MISSING_OPERATORS_ERROR_MSG.format(method=method_in))
            warnings.warn(
                (
                    f"{_MISSING_OPERATORS_ERROR_MSG.format(method=method_in)}; "
                    "falling back to explicit Heun."
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            return RunPlan(
                method="heun",
                gamma=None,
                op_default=None,
                op_tr=None,
                op_bdf2=None,
                jacobian=None,
            )

        self._require_factory_if_variable_dt(
            method_in,
            adaptive=adaptive,
            spec=op_tr_eff,
            strict=strict,
        )
        self._require_factory_if_variable_dt(
            method_in,
            adaptive=adaptive,
            spec=op_bdf2_eff,
            strict=strict,
        )
        if gamma is None:
            raise RuntimeError(_INTERNAL_ERROR_GAMMA_MSG)

        return RunPlan(
            method="imex-trbdf2",
            gamma=gamma,
            op_default=None,
            op_tr=op_tr_eff,
            op_bdf2=op_bdf2_eff,
            jacobian=None,
        )

    @staticmethod
    def _plan_for_additive_runge_kutta(
        method_in: MethodName,
        op_default: CoreOperators | StageOperatorFactory | None,
    ) -> RunPlan:
        """Build a plan for a paired additive Runge--Kutta method.

        Every DIRK stage has its own coefficient and context, so a callable
        stage factory is required even on a uniform fixed-step grid.

        Returns:
            A resolved additive Runge--Kutta plan.

        Raises:
            TypeError: If the implicit stage operator specification is static.
            ValueError: If the implicit stage factory is missing.
        """
        if op_default is None:
            raise ValueError(_MISSING_OPERATORS_ERROR_MSG.format(method=method_in))
        if not callable(op_default):
            msg = (
                f"Method '{method_in}' requires a StageOperatorFactory because "
                "its DIRK stages have distinct times and coefficients"
            )
            raise TypeError(msg)
        return RunPlan(
            method=method_in,
            gamma=None,
            op_default=op_default,
            op_tr=None,
            op_bdf2=None,
            jacobian=None,
        )

    def _resolve_run_plan(self, cfg: RunConfig) -> RunPlan:
        """Resolve method/operators into an executable plan.

        Args:
            cfg: Run configuration.

        Returns:
            Resolved plan.

        Raises:
            ValueError: If invalid parameters are provided.
        """
        method_in = _normalize_method(cfg.method)
        gamma = self._resolve_gamma(method_in, cfg.gamma)

        op_default = (
            cfg.operators.default
            if cfg.operators.default is not None
            else self._default_operator_spec
        )
        op_tr = cfg.operators.tr
        op_bdf2 = cfg.operators.bdf2
        jacobian = cfg.jacobian

        strict = bool(cfg.strict)
        adaptive = bool(cfg.adaptive)

        if method_in in _EXPLICIT_METHODS:
            return self._plan_for_explicit(method_in, op_default, strict=strict)

        if method_in in {"imex-euler", "imex-heun-tr"}:
            return self._plan_for_imex_single(
                method_in,
                op_default,
                strict=strict,
                adaptive=adaptive,
            )

        if method_in == "imex-ark3":
            return self._plan_for_additive_runge_kutta(method_in, op_default)

        if method_in in {"implicit-euler", "trapezoidal", "bdf2", "ros2"}:
            jac_required = self._require_jacobian(method_in, jacobian)

            if method_in == "bdf2":
                if adaptive:
                    msg = "Method 'bdf2' currently supports adaptive=False"
                    raise ValueError(msg)
                if not self._output_dt_is_uniform():
                    msg = "Method 'bdf2' currently requires a uniform output time grid"
                    raise ValueError(msg)

            return RunPlan(
                method=method_in,
                gamma=None,
                op_default=None,
                op_tr=None,
                op_bdf2=None,
                jacobian=jac_required,
            )

        if method_in == "sdirk2":
            if cfg.nonlinear is None:
                msg = (
                    "Method 'sdirk2' requires NonlinearMethodConfig with "
                    "rhs_jacobian or rhs_jvp and a compatible nonlinear solver"
                )
                raise ValueError(msg)
            return RunPlan(
                method=method_in,
                gamma=None,
                op_default=None,
                op_tr=None,
                op_bdf2=None,
                jacobian=None,
                nonlinear=cfg.nonlinear,
            )

        operators_trbdf2 = OperatorSpecs(
            default=op_default,
            tr=op_tr,
            bdf2=op_bdf2,
        )
        return self._plan_for_trbdf2(
            method_in,
            gamma=gamma,
            operators=operators_trbdf2,
            strict=strict,
            adaptive=adaptive,
        )

    # ------------------------------------------------------------------
    # Error norm + dt controller
    # ------------------------------------------------------------------

    @staticmethod
    def _error_norm(
        err: Array,
        y_ref: Array,
        y_prev: Array,
        *,
        rtol: float,
        atol: float | Array,
    ) -> float:
        """
        Compute RMS scaled error norm.

        Args:
            err: Error array.
            y_ref: Reference solution array.
            y_prev: Previous solution array.
            rtol: Relative tolerance.
            atol: Absolute tolerance.

        Returns:
            RMS scaled error norm.
        """
        # The step controller reports non-finite attempts, without NumPy warnings.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            norm = scaled_error_norm(err, y_ref, y_prev, rtol=rtol, atol=atol)
        value = float(norm.item())
        if (
            not np.isfinite(value)
            and CoreSolver._non_finite_components(err, y_ref, y_prev) is None
        ):
            # Finite inputs mean a bad scale, such as 0 / 0 when atol is zero.
            # Repeat the calculation so that NumPy says so.
            scaled_error_norm(err, y_ref, y_prev, rtol=rtol, atol=atol)
        return value

    @staticmethod
    def _non_finite_components(*arrays: Array) -> Array | None:
        """Return flattened indices that are non-finite in any array, if any."""
        xp = _namespace_of(arrays[0])
        bad = xp.zeros(arrays[0].shape, dtype=xp.bool)
        for array in arrays:
            bad = xp.logical_or(bad, xp.logical_not(xp.isfinite(array)))
        if not bool(xp.any(bad).item()):
            return None
        return cast("Array", xp.nonzero(xp.reshape(bad, (-1,)))[0])

    def _reject_step(  # noqa: PLR0913
        self,
        control: _StepController,
        *,
        time: float,
        state: Array,
        candidate: Array,
        error: Array,
        error_norm: float,
        order: int,
        first_stage: Array | None = None,
    ) -> None:
        """Reject one attempt, separating overflow from ordinary error.

        Raises:
            NonFiniteStepError: If the state or derivative at ``time`` is already
                non-finite, so that no shorter step can succeed.
        """
        non_finite = None
        if not np.isfinite(error_norm):
            start = (state,) if first_stage is None else (state, first_stage)
            hopeless = self._non_finite_components(*start)
            if hopeless is not None:
                raise NonFiniteStepError(time, control.dt, hopeless)
            non_finite = self._non_finite_components(candidate, error)
        control.reject(time, error_norm, order, non_finite)

    def _start_step_controller(
        self,
        rhs_func: RHSFunction,
        *,
        method: MethodName,
        config: RunConfig,
    ) -> tuple[_StepController, Array | None]:
        """Choose the first step of a live adaptive run.

        Returns:
            Controller for the whole run and, when reusable, the derivative at
            the initial state.

        Raises:
            ValueError: If the first output interval is not increasing.
        """
        adaptive, limits = config.adaptive_cfg, config.dt_controller
        time_grid = np.asarray(self.core.time_grid, dtype=float)
        if len(time_grid) < 2:
            return _StepController(adaptive, limits, limits.dt_max), None
        t0 = float(time_grid[0])
        if float(time_grid[1]) <= t0:
            raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)
        first_stage: Array | None = None
        if adaptive.dt_init is not None:
            first = float(adaptive.dt_init)
        elif method not in _CONTROLLER_ORDERS:
            first = float(time_grid[1]) - t0
        else:
            state = self.core.get_current_state()
            boundaries = _ImpulseSchedule(config.impulses).boundaries(
                config.forcing_breakpoints
            )
            rhs = _ForcingSchedule(config.forcing_breakpoints).rhs_for_step(
                rhs_func, t0, state
            )
            first_stage = self._rhs_array(rhs, t0, state)
            user_errors = np.geterr()

            def host_time_rhs(time: Scalar, value: Array) -> Array:
                # Pass a Python time, as ordinary steps do, and keep the
                # caller's NumPy error settings inside the caller's function.
                moment = float(cast("Any", time).item())
                with np.errstate(**user_errors):
                    return self._rhs_array(rhs, moment, value)

            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                estimate = initial_step_size(
                    host_time_rhs,
                    t0,
                    state,
                    order=_CONTROLLER_ORDERS[method],
                    max_step=min(float(time_grid[1]), boundaries.next_after(t0)) - t0,
                    rtol=adaptive.rtol,
                    atol=adaptive.atol,
                    first_stage=first_stage,
                )
            first = max(float(estimate.item()), limits.dt_min)
            if config.forcing_breakpoints:
                first_stage = None
        return _StepController(adaptive, limits, min(first, limits.dt_max)), first_stage

    # ------------------------------------------------------------------
    # One-step kernels (write into provided out arrays)
    # ------------------------------------------------------------------

    def _step_explicit_euler_once(
        self,
        rhs_func: RHSFunction,
        *,
        t: Scalar,
        dt: Scalar,
        y: Array,
    ) -> Array:
        """Return one explicit Euler step in ``y``'s namespace."""
        xp = _namespace_of(y)
        f_n = self._rhs_array(rhs_func, t, y)
        return cast("Array", xp.add(y, xp.multiply(f_n, dt)))

    def _step_explicit_euler_doubling(
        self,
        rhs_func: RHSFunction,
        *,
        t: float,
        dt: float,
        y: Array,
        first_stage: Array | None = None,
    ) -> ExplicitStepResult:
        """Return an Euler step and doubling error in ``y``'s namespace."""
        xp = _namespace_of(y)
        f_n = (
            first_stage if first_stage is not None else self._rhs_array(rhs_func, t, y)
        )
        y_full = cast("Array", xp.add(y, xp.multiply(f_n, dt)))
        y_half = cast("Array", xp.add(y, xp.multiply(f_n, 0.5 * dt)))
        f_half = self._rhs_array(rhs_func, t + 0.5 * dt, y_half)
        y_two_half = cast(
            "Array",
            xp.add(y_half, xp.multiply(f_half, 0.5 * dt)),
        )
        error = cast("Array", xp.subtract(y_two_half, y_full))
        return ExplicitStepResult(y_two_half, error, 1, f_n, None)

    @staticmethod
    def _weighted_rk_state(
        y: Array,
        dt: Scalar,
        weights: tuple[float, ...],
        stages: Sequence[Array],
    ) -> Array:
        """Return ``y + dt * sum(weights[i] * stages[i])`` natively."""
        xp = _namespace_of(y)
        result = y
        for weight, stage in zip(weights, stages, strict=True):
            if weight != 0.0:
                result = cast(
                    "Array",
                    xp.add(
                        result,
                        xp.multiply(stage, cast("Any", dt) * weight),
                    ),
                )
        return result

    def _evaluate_explicit_rk(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        tableau: ExplicitRungeKuttaTableau,
        t: Scalar,
        dt: Scalar,
        y: Array,
        first_stage: Array | None = None,
        compute_embedded: bool = True,
        stage_observer: Callable[[Array, Array], None] | None = None,
    ) -> tuple[Array, Array | None, Array, Array | None]:
        """Evaluate one explicit tableau with optional first-stage reuse.

        Returns:
            High-order state, optional embedded state, first stage, and an
            optional FSAL stage for the next accepted step.
        """
        return evaluate_explicit_runge_kutta(
            tableau,
            t=t,
            dt=dt,
            y=y,
            rhs=lambda stage_time, stage_state: self._rhs_array(
                rhs_func,
                stage_time,
                stage_state,
            ),
            weighted_sum=self._weighted_rk_state,
            first_stage=first_stage,
            compute_embedded=compute_embedded,
            stage_observer=stage_observer,
        )

    def _attempt_explicit_step(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        method: MethodName,
        t: float,
        dt: float,
        y: Array,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
    ) -> ExplicitStepResult:
        """Dispatch one functional explicit step.

        Returns:
            Candidate state, error estimate, controller order, and reusable
            derivative stages.

        Raises:
            RuntimeError: If called with a non-explicit method.
        """
        if forcing_breakpoints:
            rhs_func = _ForcingSchedule(forcing_breakpoints).rhs_for_step(
                rhs_func, t, y
            )
            first_stage = None
        if method == "euler":
            return self._step_explicit_euler_doubling(
                rhs_func,
                t=t,
                dt=dt,
                y=y,
                first_stage=first_stage,
            )
        tableau = EXPLICIT_TABLEAUS.get(method)
        if tableau is None:
            raise RuntimeError(_UNKNOWN_METHOD_ERROR_MSG.format(method=method))

        high, embedded, stage_zero, last_stage = self._evaluate_explicit_rk(
            rhs_func,
            tableau=tableau,
            t=t,
            dt=dt,
            y=y,
            first_stage=first_stage,
        )
        xp = _namespace_of(y)
        if embedded is not None:
            if tableau.embedded_order is None:
                raise RuntimeError(_INTERNAL_ERROR_ERR_OUT_MSG)
            error = cast("Array", xp.subtract(high, embedded))
            return ExplicitStepResult(
                high,
                error,
                tableau.embedded_order,
                stage_zero,
                last_stage,
            )

        half, _embedded, _half_first, _half_last = self._evaluate_explicit_rk(
            rhs_func,
            tableau=tableau,
            t=t,
            dt=0.5 * dt,
            y=y,
            first_stage=stage_zero,
        )
        two_half, _embedded, _half_first, _half_last = self._evaluate_explicit_rk(
            rhs_func,
            tableau=tableau,
            t=t + 0.5 * dt,
            dt=0.5 * dt,
            y=half,
        )
        error_scale = 1.0 / (2.0**tableau.order - 1.0)
        error = cast(
            "Array",
            xp.multiply(xp.subtract(two_half, high), error_scale),
        )
        return ExplicitStepResult(
            two_half,
            error,
            tableau.order,
            stage_zero,
            None,
        )

    def _step_explicit_fixed(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        method: MethodName,
        t: Scalar,
        dt: Scalar,
        y: Array,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
    ) -> tuple[Array, Array | None]:
        """Take one fixed explicit step without adaptive-only error work.

        Returns:
            Next state and an optional FSAL stage for the following step.

        Raises:
            RuntimeError: If called with a non-explicit method.
        """
        if forcing_breakpoints:
            rhs_func = _ForcingSchedule(forcing_breakpoints).rhs_for_step(
                rhs_func, t, y
            )
            first_stage = None
        if method == "euler":
            return self._step_explicit_euler_once(
                rhs_func,
                t=t,
                dt=dt,
                y=y,
            ), None
        tableau = EXPLICIT_TABLEAUS.get(method)
        if tableau is None:
            raise RuntimeError(_UNKNOWN_METHOD_ERROR_MSG.format(method=method))
        high, _embedded, _stage_zero, last_stage = self._evaluate_explicit_rk(
            rhs_func,
            tableau=tableau,
            t=t,
            dt=dt,
            y=y,
            first_stage=first_stage,
            compute_embedded=False,
        )
        return high, last_stage

    def adaptive_explicit_step(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        method: str,
        t: Scalar,
        dt: Scalar,
        y: Array,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
    ) -> ExplicitStepResult:
        """Attempt one explicit step and return its local-error estimate.

        This functional boundary does not mutate :class:`ModelCore` history
        and does not extract host scalars. Provider integrations can compose
        it with backend-native adaptive controller loops.

        Args:
            rhs_func: Function computing the explicit RHS F(t, y).
            method: Explicit solver method name.
            t: Step start time as a Python float or backend-native scalar.
            dt: Step size as a Python float or backend-native scalar.
            y: State at the step start.
            first_stage: Optional cached derivative at ``(t, y)``.
            forcing_breakpoints: Static known jumps. The caller must clip the
                step at the next jump. RHS times use native one-sided neighbors;
                declared forcing disables first-stage reuse.

        Returns:
            Candidate state, local error estimate, controller order, and
            reusable derivative stages.

        Raises:
            ValueError: If ``method`` is not an explicit method.
        """
        normalized_method = _normalize_method(method)
        if normalized_method not in _EXPLICIT_METHODS:
            msg = f"Method '{method}' is not an explicit solver method"
            raise ValueError(msg)
        return self._attempt_explicit_step(
            rhs_func,
            method=normalized_method,
            t=cast("float", t),
            dt=cast("float", dt),
            y=y,
            first_stage=first_stage,
            forcing_breakpoints=forcing_breakpoints,
        )

    def fixed_explicit_step(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        method: str,
        t: Scalar,
        dt: Scalar,
        y: Array,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
    ) -> tuple[Array, Array | None]:
        """Take one functional fixed step with an explicit method.

        This boundary does not mutate :class:`ModelCore` history, so callers
        can compose it with backend-native loop primitives and apply the
        completed trajectory once. It is the supported public step kernel
        for external drivers such as ``jax.lax.scan``; the method and state
        shape are static, while ``t``, ``dt``, ``y``, and RHS parameters may
        be traced. RHS results must preserve the configured state shape and
        the namespace of ``y``.

        Args:
            rhs_func: Function computing the explicit RHS F(t, y).
            method: Explicit solver method name.
            t: Step start time as a Python float or backend-native scalar.
            dt: Step size as a Python float or backend-native scalar.
            y: State at the step start.
            first_stage: Optional derivative at ``(t, y)``. Dormand--Prince
                returns this cache for the next step; reuse it only when
                time, state, and RHS parameters are unchanged at that start.
            forcing_breakpoints: Static known jumps. The caller must clip the
                step at the next jump. RHS times use native one-sided neighbors;
                declared forcing disables first-stage reuse.

        Returns:
            Next state and an FSAL derivative for Dormand--Prince, or
            ``None`` for other explicit methods. Seed a scan's FSAL carry
            with one step outside the scan so its structure stays fixed.

        Raises:
            ValueError: If ``method`` is not an explicit method.
        """
        normalized_method = _normalize_method(method)
        if normalized_method not in _EXPLICIT_METHODS:
            msg = f"Method '{method}' is not an explicit solver method"
            raise ValueError(msg)
        return self._step_explicit_fixed(
            rhs_func,
            method=normalized_method,
            t=t,
            dt=dt,
            y=y,
            first_stage=first_stage,
            forcing_breakpoints=forcing_breakpoints,
        )

    def fixed_explicit_step_checked(  # noqa: C901, PLR0913, PLR0914 - native stage monitor
        self,
        rhs_func: RHSFunction,
        *,
        method: str,
        t: Scalar,
        dt: Scalar,
        y: Array,
        checks: FixedStageCheckConfig,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
    ) -> CheckedFixedStep:
        """Take one unchanged fixed explicit step with native stage-validity flags.

        Every evaluated stage state and RHS is inspected, including the initial
        state and a reused first-stage derivative. The accepted endpoint is
        inspected separately. Each flag retains the trailing batch shape of
        ``y`` and can be carried through a native scan. All stages still run
        after a failed flag; RHS exceptions propagate. No step is rejected or
        projected. A passing flag is not a continuous-time positivity or error
        guarantee.

        Examples:
            >>> import numpy as np
            >>> from op_engine import CoreSolver, FixedStageCheckConfig, ModelCore
            >>> core = ModelCore(1, 1, np.array([0.0, 1.0]))
            >>> step = CoreSolver(core).fixed_explicit_step_checked(
            ...     lambda _t, state: -4.0 * state,
            ...     method="rk4",
            ...     t=0.0,
            ...     dt=1.0,
            ...     y=np.array([[1.0]]),
            ...     checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
            ... )
            >>> float(step.state[0, 0]), bool(step.diagnostics.valid[0])
            (5.0, False)

        Returns:
            Unchanged next state and FSAL derivative with native validity flags.

        Raises:
            TypeError: If the check configuration or state namespace is invalid.
            ValueError: If the method, layout or component bounds are invalid.
        """
        if not isinstance(checks, FixedStageCheckConfig):
            msg = "checks must be a FixedStageCheckConfig"
            raise TypeError(msg)
        if any(index >= self.state_shape[0] for index, _ in checks.lower_bounds):
            msg = "Stage lower-bound index exceeds the state axis"
            raise ValueError(msg)
        if any(
            index >= self.state_shape[0] for index, _ in checks.rhs_strict_lower_bounds
        ):
            msg = "Stage RHS strict lower-bound index exceeds the state axis"
            raise ValueError(msg)
        normalized_method = _normalize_method(method)
        if normalized_method not in _EXPLICIT_METHODS:
            msg = f"Method '{method}' is not an explicit solver method"
            raise ValueError(msg)
        if getattr(y, "shape", None) != self.state_shape:
            msg = "Checked fixed-step state shape differs from ModelCore"
            raise ValueError(msg)
        xp = _namespace_of(y)
        if first_stage is not None and (
            getattr(first_stage, "shape", None) != self.state_shape
            or _namespace_of(first_stage) is not xp
        ):
            msg = "Cached first stage must match the state shape and namespace"
            raise ValueError(msg)
        if forcing_breakpoints:
            rhs_func = _ForcingSchedule(forcing_breakpoints).rhs_for_step(
                rhs_func, t, y
            )
            first_stage = None
        seed = xp.ones_like(xp.all(xp.isfinite(y), axis=0))
        stage_states_finite = seed
        stage_rhs_finite = seed
        rhs_domain_met = seed
        stage_bounds_met = seed

        def lower_bounds_met(state: Array) -> Array:
            result = seed
            for index, bound in checks.lower_bounds:
                result = xp.logical_and(result, cast("Any", state)[index] >= bound)
            return cast("Array", result)

        def observe(stage_state: Array, derivative: Array) -> None:
            nonlocal \
                stage_states_finite, \
                stage_rhs_finite, \
                stage_bounds_met, \
                rhs_domain_met
            stage_states_finite = xp.logical_and(
                stage_states_finite, xp.all(xp.isfinite(stage_state), axis=0)
            )
            stage_rhs_finite = xp.logical_and(
                stage_rhs_finite, xp.all(xp.isfinite(derivative), axis=0)
            )
            for index, bound in checks.rhs_strict_lower_bounds:
                rhs_domain_met = xp.logical_and(
                    rhs_domain_met, cast("Any", derivative)[index] > bound
                )
            stage_bounds_met = xp.logical_and(
                stage_bounds_met, lower_bounds_met(stage_state)
            )

        if normalized_method == "euler":
            derivative = self._rhs_array(rhs_func, t, y)
            observe(y, derivative)
            next_state = cast("Array", xp.add(y, xp.multiply(derivative, dt)))
            next_stage = None
        else:
            tableau = EXPLICIT_TABLEAUS[normalized_method]
            next_state, _embedded, _first, next_stage = self._evaluate_explicit_rk(
                rhs_func,
                tableau=tableau,
                t=t,
                dt=dt,
                y=y,
                first_stage=first_stage,
                compute_embedded=False,
                stage_observer=observe,
            )
        diagnostics = FixedStageDiagnostics(
            stage_states_finite,
            stage_rhs_finite,
            stage_bounds_met,
            xp.all(xp.isfinite(next_state), axis=0),
            lower_bounds_met(next_state),
            rhs_domain_met,
        )
        return CheckedFixedStep(next_state, next_stage, diagnostics)

    @staticmethod
    def _require_err_out(step: StepIO) -> NDArray[np.floating]:
        """
        Return err_out for a step, raising if missing.

        Args:
            step: Step bundle.

        Returns:
            err_out array.

        Raises:
            RuntimeError: If err_out is None.
        """
        if step.err_out is None:
            raise RuntimeError(_INTERNAL_ERROR_ERR_OUT_MSG)
        return step.err_out

    def _imex_euler_step_once(
        self,
        rhs_func: RHSFunction,
        params: ImexEulerOnceParams,
    ) -> None:
        """One IMEX Euler step (no step-doubling).

        Args:
            rhs_func: RHS function F(t, y).
            params: IMEX Euler parameters.
        """
        self._rhs_into(self._f_n, rhs_func, params.t, params.y)
        np.multiply(self._f_n, params.dt, out=self._rhs_buffer)
        self._rhs_buffer += params.y

        self._apply_implicit(
            ImplicitStageParams(
                spec=params.op_spec,
                dt=params.dt,
                scale=1.0,
                t_stage=params.t + params.dt,
                y_stage=params.y,
                stage="be",
                x=self._rhs_buffer,
                out=params.out,
            )
        )

    def _step_imex_euler_doubling(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        op_spec: CoreOperators | StageOperatorFactory | None,
        estimate_error: bool = True,
    ) -> int:
        """
        IMEX Euler step with step-doubling error estimate.

        Args:
            rhs_func: RHS function.
            step: Step bundle.
            op_spec: Implicit stage operator spec.
            estimate_error: Whether to take the extra full step that only the
                error estimate uses.

        Returns:
            Method order (1).
        """
        err_out = self._require_err_out(step)

        if estimate_error:
            self._imex_euler_step_once(
                rhs_func,
                ImexEulerOnceParams(
                    t=step.t,
                    y=step.y,
                    dt=step.dt,
                    op_spec=op_spec,
                    out=self._y_full,
                ),
            )

        dt2 = 0.5 * step.dt
        self._imex_euler_step_once(
            rhs_func,
            ImexEulerOnceParams(
                t=step.t,
                y=step.y,
                dt=dt2,
                op_spec=op_spec,
                out=self._y_half,
            ),
        )
        self._imex_euler_step_once(
            rhs_func,
            ImexEulerOnceParams(
                t=step.t + dt2,
                y=self._y_half,
                dt=dt2,
                op_spec=op_spec,
                out=self._y_two_half,
            ),
        )

        if estimate_error:
            np.subtract(self._y_two_half, self._y_full, out=err_out)
        np.copyto(step.out, self._y_two_half)
        return 1

    def _imex_heun_tr_step_once(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        op_spec: CoreOperators | StageOperatorFactory | None,
    ) -> None:
        """One complete Heun--trapezoidal step without estimating error.

        Args:
            rhs_func: RHS function.
            step: Step bundle.
            op_spec: Implicit stage operator spec.

        """
        self._rhs_into(self._f_n, rhs_func, step.t, step.y)

        np.multiply(self._f_n, step.dt, out=self._state_pred)
        np.add(self._state_pred, step.y, out=self._rhs_buffer)

        self._apply_additive_implicit(
            op_spec,
            dt=step.dt,
            scale=1.0,
            t_stage=step.t + step.dt,
            y_stage=self._rhs_buffer,
            stage="tr-predictor",
            base=step.y,
            addition=self._state_pred,
            out=self._y_low,
        )
        self._rhs_into(self._f_pred, rhs_func, step.t + step.dt, self._y_low)

        np.add(self._f_n, self._f_pred, out=self._rhs_buffer)
        self._rhs_buffer *= 0.5 * step.dt
        self._apply_additive_implicit(
            op_spec,
            dt=step.dt,
            scale=1.0,
            t_stage=step.t + step.dt,
            y_stage=self._y_low,
            stage="tr",
            base=step.y,
            addition=self._rhs_buffer,
            out=step.out,
        )

    def _step_imex_heun_tr(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        op_spec: CoreOperators | StageOperatorFactory | None,
        estimate_error: bool = True,
    ) -> int:
        """Estimate full-step error by doubling the complete split formula.

        Fixed stepping and replay retain the full step and skip refinement.

        Returns:
            Controller order (2) for the cubic local error estimate.
        """
        self._imex_heun_tr_step_once(rhs_func, step=step, op_spec=op_spec)
        if not estimate_error:
            return 2
        err_out = self._require_err_out(step)
        dt2 = 0.5 * step.dt
        self._imex_heun_tr_step_once(
            rhs_func,
            step=StepIO(t=step.t, dt=dt2, y=step.y, out=self._y_half),
            op_spec=op_spec,
        )
        self._imex_heun_tr_step_once(
            rhs_func,
            step=StepIO(t=step.t + dt2, dt=dt2, y=self._y_half, out=self._y_two_half),
            op_spec=op_spec,
        )
        np.subtract(self._y_two_half, step.out, out=err_out)
        err_out *= 4.0 / 3.0
        return 2

    def _trbdf2_step_once(
        self,
        rhs_func: RHSFunction,
        params: Trbdf2OnceParams,
    ) -> None:
        """One TR-BDF2 step (no step-doubling).

        Args:
            rhs_func: RHS function.
            params: TR-BDF2 parameters.
        """
        gamma = float(params.gamma)
        denom = 2.0 - gamma
        d = (1.0 - gamma) / denom
        a_y1 = 1.0 / (gamma * denom)
        b_yn = -((1.0 - gamma) ** 2) / (gamma * denom)

        self._rhs_into(self._f_n, rhs_func, params.t, params.y)

        dt1 = gamma * params.dt
        t1 = params.t + dt1

        np.multiply(self._f_n, dt1, out=self._state_pred)
        self._state_pred += params.y

        self._rhs_into(self._f_pred, rhs_func, t1, self._state_pred)

        np.add(self._f_n, self._f_pred, out=self._rhs_buffer)
        self._rhs_buffer *= 0.5 * dt1
        self._rhs_buffer += params.y

        self._apply_implicit(
            ImplicitStageParams(
                spec=params.operators_tr,
                dt=params.dt,
                scale=gamma,
                t_stage=t1,
                y_stage=self._state_pred,
                stage="tr",
                x=self._rhs_buffer,
                out=self._y_stage1,
            )
        )

        self._rhs_into(self._f_stage1, rhs_func, t1, self._y_stage1)

        c1 = 1.0 / gamma
        c0 = -((1.0 - gamma) / gamma)
        np.multiply(self._f_stage1, c1, out=self._f_extrap)
        self._f_extrap += c0 * self._f_n

        np.multiply(self._y_stage1, a_y1, out=self._rhs_buffer)
        self._rhs_buffer += b_yn * params.y
        self._rhs_buffer += (d * params.dt) * self._f_extrap

        t_np1 = params.t + params.dt
        self._apply_implicit(
            ImplicitStageParams(
                spec=params.operators_bdf2,
                dt=params.dt,
                scale=d,
                t_stage=t_np1,
                y_stage=self._y_stage1,
                stage="bdf2",
                x=self._rhs_buffer,
                out=params.out,
            )
        )

    def _step_imex_trbdf2_doubling(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        operators_tr: CoreOperators | StageOperatorFactory | None,
        operators_bdf2: CoreOperators | StageOperatorFactory | None,
        gamma: float,
        estimate_error: bool = True,
    ) -> int:
        """
        TR-BDF2 step with step-doubling error estimate.

        Args:
            rhs_func: RHS function.
            step: Step bundle.
            operators_tr: TR stage operator spec.
            operators_bdf2: BDF2 stage operator spec.
            gamma: TR-BDF2 gamma parameter.
            estimate_error: Whether to take the extra full step that only the
                error estimate uses.

        Returns:
            Method order (2).
        """
        err_out = self._require_err_out(step)

        if estimate_error:
            self._trbdf2_step_once(
                rhs_func,
                Trbdf2OnceParams(
                    t=step.t,
                    y=step.y,
                    dt=step.dt,
                    operators_tr=operators_tr,
                    operators_bdf2=operators_bdf2,
                    gamma=float(gamma),
                    out=self._y_full,
                ),
            )

        dt2 = 0.5 * step.dt
        self._trbdf2_step_once(
            rhs_func,
            Trbdf2OnceParams(
                t=step.t,
                y=step.y,
                dt=dt2,
                operators_tr=operators_tr,
                operators_bdf2=operators_bdf2,
                gamma=float(gamma),
                out=self._y_half,
            ),
        )
        self._trbdf2_step_once(
            rhs_func,
            Trbdf2OnceParams(
                t=step.t + dt2,
                y=self._y_half,
                dt=dt2,
                operators_tr=operators_tr,
                operators_bdf2=operators_bdf2,
                gamma=float(gamma),
                out=self._y_two_half,
            ),
        )

        if estimate_error:
            np.subtract(self._y_two_half, self._y_full, out=err_out)
        np.copyto(step.out, self._y_two_half)
        return 2

    # ------------------------------------------------------------------
    # Jacobian-driven linearly implicit methods
    # ------------------------------------------------------------------

    def _implicit_euler_linearized_once(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        t: float,
        y: NDArray[np.floating],
        dt: float,
        jacobian: JacobianFunction,
        out: NDArray[np.floating],
    ) -> None:
        jac = self._compute_linearized_residual(rhs_func, jacobian, t, y)
        base_op = self._as_scipy_matrix(jac)
        left_op, right_op = build_implicit_euler_operators(base_op, dt_scale=dt)

        np.copyto(self._rhs_buffer, y)
        self._rhs_buffer += dt * self._f_extrap

        self._apply_operator_solve_with_ops(
            self._rhs_buffer,
            predictor=None,
            left_op=left_op,
            right_op=right_op,
            out=out,
        )

    def _step_implicit_euler_linearized(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        jacobian: JacobianFunction,
        estimate_error: bool = True,
    ) -> int:
        """Implicit Euler with linearization + step-doubling estimator.

        Returns:
            Method order (1).
        """
        err_out = self._require_err_out(step)

        if estimate_error:
            self._implicit_euler_linearized_once(
                rhs_func,
                t=step.t,
                y=step.y,
                dt=step.dt,
                jacobian=jacobian,
                out=self._y_full,
            )

        dt2 = 0.5 * step.dt
        self._implicit_euler_linearized_once(
            rhs_func,
            t=step.t,
            y=step.y,
            dt=dt2,
            jacobian=jacobian,
            out=self._y_half,
        )
        self._implicit_euler_linearized_once(
            rhs_func,
            t=step.t + dt2,
            y=self._y_half,
            dt=dt2,
            jacobian=jacobian,
            out=self._y_two_half,
        )

        if estimate_error:
            np.subtract(self._y_two_half, self._y_full, out=err_out)
        np.copyto(step.out, self._y_two_half)
        return 1

    def _trapezoidal_linearized_step(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        jacobian: JacobianFunction,
        estimate_error: bool = True,
    ) -> int:
        """Trapezoidal (Crank-Nicolson-style) with linearized residual.

        Uses implicit Euler (linearized) as the embedded low-order estimator.

        Returns:
            Method order (2).
        """
        err_out = self._require_err_out(step)

        jac = self._compute_linearized_residual(rhs_func, jacobian, step.t, step.y)
        base_op = self._as_scipy_matrix(jac)
        left_op, right_op = build_trapezoidal_operators(base_op, dt_scale=step.dt)

        self._apply_operator_matmul(right_op, step.y, self._rhs_buffer)
        self._rhs_buffer += step.dt * self._f_extrap

        self._apply_operator_solve_with_ops(
            self._rhs_buffer,
            predictor=None,
            left_op=left_op,
            right_op=self._identity_operator(),
            out=step.out,
        )
        if not estimate_error:
            return 2

        self._implicit_euler_linearized_once(
            rhs_func,
            t=step.t,
            y=step.y,
            dt=step.dt,
            jacobian=jacobian,
            out=self._y_full,
        )
        np.subtract(step.out, self._y_full, out=err_out)
        return 2

    def _step_bdf2_linearized(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        jacobian: JacobianFunction,
        estimate_error: bool = True,
    ) -> int:
        """BDF2 with linearized residual (uniform dt, non-adaptive).

        Returns:
            Executed method order (1 during startup, then 2).
        """
        err_out = self._require_err_out(step)
        tableau = select_multistep_tableau(BDF2, len(step.history))
        jac = self._compute_linearized_residual(rhs_func, jacobian, step.t, step.y)
        jac_op = self._as_scipy_matrix(jac)
        n = self._require_op_axis_len()

        def weighted_sum(
            base: NDArray[np.floating],
            base_weight: float,
            weights: tuple[float, ...],
            states: Sequence[NDArray[np.floating]],
        ) -> NDArray[np.floating]:
            np.multiply(base, base_weight, out=self._rhs_buffer)
            for weight, state in zip(weights, states, strict=True):
                np.multiply(state, weight, out=self._f_pred)
                np.add(self._rhs_buffer, self._f_pred, out=self._rhs_buffer)
            return self._rhs_buffer

        def solve(
            alpha_zero: float,
            dt_beta: float,
            solve_rhs: NDArray[np.floating],
        ) -> NDArray[np.floating]:
            left_op: OperatorLike
            right_op: OperatorLike
            if issparse(jac_op):
                sparse_identity = identity(n, format="csr", dtype=jac_op.dtype)
                left_op = (alpha_zero * sparse_identity - dt_beta * jac_op).tocsr()
                right_op = sparse_identity
            else:
                jac_arr = np.asarray(jac_op, dtype=self.dtype)
                dense_identity = cast(
                    "NDArray[np.floating[Any]]", np.eye(n, dtype=self.dtype)
                )
                left_op = alpha_zero * dense_identity - dt_beta * jac_arr
                right_op = dense_identity
            self._apply_operator_solve_with_ops(
                solve_rhs,
                predictor=None,
                left_op=left_op,
                right_op=right_op,
                out=step.out,
            )
            return step.out

        known_states = (step.y, *step.history[: tableau.stored_state_history])
        _ = evaluate_linearly_implicit_bdf(
            tableau=tableau,
            dt=step.dt,
            known_states=known_states,
            residual=self._f_extrap,
            solve=solve,
            weighted_sum=weighted_sum,
        )

        if not estimate_error:
            return tableau.order
        if tableau.order == 1:
            err_out.fill(0.0)
            return tableau.order

        # Embedded implicit Euler (order 1) for error estimate
        self._implicit_euler_linearized_once(
            rhs_func,
            t=step.t,
            y=step.y,
            dt=step.dt,
            jacobian=jacobian,
            out=self._y_full,
        )
        np.subtract(step.out, self._y_full, out=err_out)
        return tableau.order

    def _step_rosenbrock_w2(
        self,
        rhs_func: RHSFunction,
        *,
        step: StepIO,
        jacobian: JacobianFunction,
        estimate_error: bool = True,  # noqa: ARG002
    ) -> int:
        """Rosenbrock-W 2(1) pair (linearly implicit, stiff ODEs).

        Returns:
            Controller order for the embedded error estimate.
        """
        err_out = self._require_err_out(step)
        tableau = ROSENBROCK_W_TABLEAUS["ros2"]
        jac_op = self._as_scipy_matrix(jacobian(float(step.t), step.y))
        left_op, right_op = build_implicit_euler_operators(
            jac_op,
            dt_scale=tableau.gamma * step.dt,
        )

        def solve(stage_rhs: Array) -> Array:
            stage = np.empty_like(step.y)
            self._apply_operator_solve_with_ops(
                cast("NDArray[np.floating]", stage_rhs),
                predictor=None,
                left_op=left_op,
                right_op=right_op,
                out=stage,
            )
            return stage

        high, embedded = evaluate_rosenbrock_w_tableau(
            tableau=tableau,
            t=step.t,
            dt=step.dt,
            y=cast("Array", step.y),
            rhs=lambda stage_time, stage_state: self._rhs_array(
                rhs_func,
                stage_time,
                stage_state,
            ),
            solve=solve,
            weighted_sum=self._weighted_array_state,
        )
        high_numpy = cast("NDArray[np.floating]", high)
        embedded_numpy = cast("NDArray[np.floating]", embedded)
        np.copyto(step.out, high_numpy)
        np.subtract(high_numpy, embedded_numpy, out=err_out)
        return tableau.controller_order

    # ------------------------------------------------------------------
    # Dispatch helpers
    # ------------------------------------------------------------------

    _LINEARIZED_STEP_FUNCTIONS: ClassVar[dict[MethodName, _LinearizedStepFunction]] = {
        "implicit-euler": _step_implicit_euler_linearized,
        "trapezoidal": _trapezoidal_linearized_step,
        "bdf2": _step_bdf2_linearized,
        "ros2": _step_rosenbrock_w2,
    }

    def _attempt_step(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        step: StepIO,
        estimate_error: bool = True,
    ) -> int:
        """
        Dispatch a single attempted step and return the method order.

        Args:
            rhs_func: RHS function.
            plan: Run plan.
            step: Step bundle.
            estimate_error: Whether the caller uses the error estimate. When
                False, methods whose accepted state does not depend on it skip it.

        Returns:
            Method order.

        Raises:
            RuntimeError: If an unknown method is encountered or internal errors occur.
        """
        if plan.method == "imex-euler":
            return self._step_imex_euler_doubling(
                rhs_func,
                step=step,
                op_spec=plan.op_default,
                estimate_error=estimate_error,
            )
        if plan.method == "imex-heun-tr":
            return self._step_imex_heun_tr(
                rhs_func,
                step=step,
                op_spec=plan.op_default,
                estimate_error=estimate_error,
            )
        linearized_step = self._LINEARIZED_STEP_FUNCTIONS.get(plan.method)
        if linearized_step is not None:
            if plan.jacobian is None:
                raise RuntimeError(_INTERNAL_ERROR_OP_AXIS_MSG)
            return linearized_step(
                self,
                rhs_func,
                step=step,
                jacobian=plan.jacobian,
                estimate_error=estimate_error,
            )
        if plan.method != "imex-trbdf2":
            raise RuntimeError(_UNKNOWN_METHOD_ERROR_MSG.format(method=plan.method))
        if plan.gamma is None:
            raise RuntimeError(_INTERNAL_ERROR_GAMMA_MSG)

        return self._step_imex_trbdf2_doubling(
            rhs_func,
            step=step,
            operators_tr=plan.op_tr,
            operators_bdf2=plan.op_bdf2,
            gamma=plan.gamma,
            estimate_error=estimate_error,
        )

    def _advance_explicit_adaptive_to_time(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        method: MethodName,
        t0: float,
        t1: float,
        y0: Array,
        control: _StepController,
        first_stage: Array | None = None,
        forcing_breakpoints: tuple[float, ...] = (),
        impulses: tuple[StateImpulse, ...] = (),
    ) -> tuple[Array, Array | None]:
        """Advance an explicit method with functional adaptive substeps.

        Returns:
            State at ``t1`` and an optional FSAL stage for the next interval.
        """
        events = _ImpulseSchedule(impulses)
        boundaries = events.boundaries(forcing_breakpoints)
        t = t0
        y_current = y0
        cached_first_stage = first_stage
        control.start_interval()
        while t < t1:
            step_target = min(t1, boundaries.next_after(t))
            remaining = step_target - t
            dt = control.next_size(t, remaining)
            result = self._attempt_explicit_step(
                rhs_func,
                method=method,
                t=t,
                dt=dt,
                y=y_current,
                first_stage=cached_first_stage,
                forcing_breakpoints=forcing_breakpoints,
            )
            error_norm = self._error_norm(
                result.error,
                result.state,
                y_current,
                rtol=control.adaptive.rtol,
                atol=control.adaptive.atol,
            )
            if error_norm <= 1.0:
                control.accept(error_norm, result.controller_order)
                t = step_target if dt == remaining else t + dt
                y_current, jumped = events.apply(t, result.state)
                cached_first_stage = None if jumped else result.last_stage
                continue
            cached_first_stage = result.first_stage
            self._reject_step(
                control,
                time=t,
                state=y_current,
                candidate=result.state,
                error=result.error,
                error_norm=error_norm,
                order=result.controller_order,
                first_stage=result.first_stage,
            )
        return y_current, cached_first_stage

    def _run_explicit(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        config: RunConfig,
    ) -> None:
        """Run an explicit method without mutable NumPy scratch buffers.

        Raises:
            ValueError: If an output interval is not strictly increasing.
        """
        time_grid = np.asarray(self.core.time_grid, dtype=float)
        n_steps = int(self.core.n_timesteps)
        events = _ImpulseSchedule(config.impulses)
        schedule_steps: list[tuple[float, ...]] = []
        schedule_rejects: list[int] = []
        first_stage: Array | None = None
        control: _StepController | None = None
        if config.adaptive:
            control, first_stage = self._start_step_controller(
                rhs_func, method=plan.method, config=config
            )

        for idx in range(n_steps - 1):
            t0 = float(time_grid[idx])
            t1 = float(time_grid[idx + 1])
            if t1 <= t0:
                raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)

            y_current = self.core.get_current_state()
            if control is not None:
                y_next, first_stage = self._advance_explicit_adaptive_to_time(
                    rhs_func,
                    method=plan.method,
                    t0=t0,
                    t1=t1,
                    y0=y_current,
                    control=control,
                    first_stage=first_stage,
                    forcing_breakpoints=config.forcing_breakpoints,
                    impulses=config.impulses,
                )
                schedule_steps.append(tuple(control.accepted))
                schedule_rejects.append(control.rejected)
            else:
                t = t0
                y_next = y_current
                endpoints = events.boundaries(config.forcing_breakpoints).segments(
                    t0, t1
                )
                for left, right in pairwise(endpoints):
                    t = left
                    for dt in fixed_step_sizes(left, right, config.fixed_max_step):
                        y_next, first_stage = self._step_explicit_fixed(
                            rhs_func,
                            method=plan.method,
                            t=t,
                            dt=dt,
                            y=y_next,
                            first_stage=first_stage,
                            forcing_breakpoints=config.forcing_breakpoints,
                        )
                        t += dt
                    y_next, jumped = events.apply(right, y_next)
                    if jumped:
                        first_stage = None
            self._advance_output_state(y_next)

        if config.adaptive:
            self._last_adaptive_schedule = AdaptiveStepSchedule(
                output_times=tuple(float(value) for value in time_grid),
                step_sizes=tuple(schedule_steps),
                provenance=self._schedule_provenance(config, plan),
                rejected_attempts=tuple(schedule_rejects),
                rhs_evaluations=self._finish_rhs_work(),
            )

    def _fixed_loop_adapter(self, config: RunConfig) -> LoopAdapter | None:
        """Select the scan driver for a fixed run, or ``None`` for eager steps.

        Returns:
            Registered adapter for the state namespace when one is requested.

        Raises:
            ValueError: If a scan is required but no adapter is registered.
        """
        if config.adaptive or config.fixed_loop == "unroll" or config.impulses:
            return None
        adapter = get_loop_adapter(_namespace_of(self.core.get_current_state()))
        if adapter is None and config.fixed_loop == "scan":
            msg = "Fixed scan requires a loop adapter for the state namespace"
            raise ValueError(msg)
        return adapter

    def _run_fixed_scan(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        config: RunConfig,
        adapter: LoopAdapter,
    ) -> NonlinearIntegrationDiagnostics | None:
        """Apply a static fixed mesh through one namespace-native scan.

        Use the fixed kernels, including one full Euler/RK4 step, rather than
        the two-half-step candidates used by adaptive replay. The first step
        seeds the carry with a consistent array structure: Dormand--Prince's
        last stage, or BDF2's previous state after its one-step start.

        Returns:
            Nonlinear diagnostics for SDIRK2, otherwise ``None``.

        Raises:
            ValueError: If output times or checkpoint support are invalid.
        """
        if config.fixed_checkpoint and adapter.checkpoint is None:
            msg = "The selected loop adapter does not support checkpointing"
            raise ValueError(msg)
        starts: list[float] = []
        sizes: list[float] = []
        output_indices: list[int] = []
        forcing = _ForcingSchedule(config.forcing_breakpoints)
        time_grid = np.asarray(self.core.time_grid, dtype=float)
        for t0, t1 in pairwise(time_grid):
            if t1 <= t0:
                raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)
            for left, right in pairwise(forcing.segments(float(t0), float(t1))):
                time = left
                for dt in fixed_step_sizes(left, right, config.fixed_max_step):
                    starts.append(time)
                    sizes.append(dt)
                    time += dt
            output_indices.append(len(sizes) - 1)
        initial = self.core.get_current_state()
        nonlinear = plan.method == "sdirk2"
        if not sizes:
            return (
                self._finish_nonlinear_diagnostics(initial, ()) if nonlinear else None
            )

        def advance(carry: _ScanCarry, step: tuple[Scalar, Scalar]) -> Any:  # noqa: ANN401
            state, cached = carry
            # The step kernels accept traced scalars, though typed for host ones.
            time, dt = cast("tuple[float, float]", step)
            if nonlinear:
                state, record = self._fixed_sdirk_step(
                    rhs_func, plan=plan, t=time, dt=dt, y=state
                )
                return (state, None), (state, record)
            if plan.method in _EXPLICIT_METHODS:
                state, cached = self._step_explicit_fixed(
                    rhs_func,
                    method=plan.method,
                    t=time,
                    dt=dt,
                    y=state,
                    first_stage=cached,
                    forcing_breakpoints=config.forcing_breakpoints,
                )
                return (state, cached), state
            stepped, _error, _order = self._attempt_array_implicit_step(
                rhs_func,
                plan=plan,
                t=time,
                dt=dt,
                y=state,
                history=() if cached is None else (cached,),
                estimate_error=False,
            )
            return (stepped, state if plan.method == "bdf2" else None), stepped

        body = (
            adapter.checkpoint(advance)
            if config.fixed_checkpoint and adapter.checkpoint
            else advance
        )
        trajectory, record = _scan_output_rows(
            adapter,
            body,
            initial,
            (starts, sizes),
            output_indices,
            has_record=nonlinear,
        )
        diagnostics = (
            self._finish_scanned_diagnostics(initial, record) if nonlinear else None
        )
        self._apply_output_trajectory(trajectory)
        return diagnostics

    def _fixed_sdirk_step(
        self, rhs_func: RHSFunction, *, plan: RunPlan, t: float, dt: float, y: Array
    ) -> tuple[Array, NonlinearIntegrationDiagnostics]:
        """Take one fixed SDIRK2 step inside a scan.

        Returns:
            Stepped state and the array-only record of this step.
        """
        nonlinear = self._require_nonlinear_plan(plan)
        result = evaluate_sdirk_step(
            tableau=SDIRK2_ALEXANDER,
            nonlinear_solver=nonlinear.solver,
            rhs=rhs_func,
            rhs_jacobian=nonlinear.rhs_jacobian,
            rhs_jvp=nonlinear.rhs_jvp,
            t=t,
            dt=dt,
            y=y,
        )
        attempt = _NonlinearAttemptRecord(
            dt=dt,
            accepted=True,
            converged=result.converged,
            stage_diagnostics=result.stage_diagnostics,
        )
        return result.state, _collect_nonlinear_diagnostics(y, [attempt], complete=True)

    def _finish_scanned_diagnostics(
        self, reference: Array, record: NonlinearIntegrationDiagnostics
    ) -> NonlinearIntegrationDiagnostics:
        """Store the joined record of a scanned run, raising an eager failure.

        A scan cannot stop at a failed step, so an eager run is checked when it
        ends. Compiled runs return the record for the caller to check.

        Returns:
            Diagnostics for every step and nonlinear stage.
        """
        xp = _namespace_of(reference)
        diagnostics = record._replace(converged=xp.all(record.step_converged))
        self._last_nonlinear_diagnostics = diagnostics
        try:
            converged = bool(diagnostics.converged.item())
        except (TypeError, ValueError):  # traced
            return diagnostics
        return diagnostics if converged else diagnostics.require_converged()

    def _advance_array_implicit_adaptive_to_time(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        t0: float,
        t1: float,
        y0: Array,
        control: _StepController,
    ) -> Array:
        """Advance a non-NumPy implicit method with adaptive substeps.

        Returns:
            State at ``t1`` in the input namespace.
        """
        t = t0
        y_current = y0
        control.start_interval()
        while t < t1:
            remaining = t1 - t
            dt = control.next_size(t, remaining)
            y_try, error, order = self._attempt_array_implicit_step(
                rhs_func, plan=plan, t=t, dt=dt, y=y_current
            )
            error_norm = self._error_norm(
                error,
                y_try,
                y_current,
                rtol=control.adaptive.rtol,
                atol=control.adaptive.atol,
            )
            if error_norm <= 1.0:
                control.accept(error_norm, order)
                t = t1 if dt == remaining else t + dt
                y_current = y_try
                continue
            self._reject_step(
                control,
                time=t,
                state=y_current,
                candidate=y_try,
                error=error,
                error_norm=error_norm,
                order=order,
            )
        return y_current

    def _run_array_implicit(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        config: RunConfig,
    ) -> None:
        """Run an implicit/IMEX plan in a non-NumPy Array-API namespace.

        Raises:
            ValueError: If an output interval is not strictly increasing.
        """
        time_grid = np.asarray(self.core.time_grid, dtype=float)
        history = MultistepHistory[Array](
            capacity=BDF2.stored_state_history if plan.method == "bdf2" else 0,
        )
        schedule_steps: list[tuple[float, ...]] = []
        schedule_rejects: list[int] = []

        control = (
            self._start_step_controller(rhs_func, method=plan.method, config=config)[0]
            if config.adaptive
            else None
        )

        for index in range(int(self.core.n_timesteps) - 1):
            t0 = float(time_grid[index])
            t1 = float(time_grid[index + 1])
            if t1 <= t0:
                raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)

            current_state = self.core.get_current_state()
            if control is not None:
                next_state = self._advance_array_implicit_adaptive_to_time(
                    rhs_func,
                    plan=plan,
                    t0=t0,
                    t1=t1,
                    y0=current_state,
                    control=control,
                )
                schedule_steps.append(tuple(control.accepted))
                schedule_rejects.append(control.rejected)
            else:
                next_state, _error, _order = self._attempt_array_implicit_step(
                    rhs_func,
                    plan=plan,
                    t=t0,
                    dt=t1 - t0,
                    y=current_state,
                    history=history.states,
                    estimate_error=False,
                )

            history = history.push(current_state)
            self._advance_output_state(next_state)

        if config.adaptive:
            self._last_adaptive_schedule = AdaptiveStepSchedule(
                output_times=tuple(float(value) for value in time_grid),
                step_sizes=tuple(schedule_steps),
                provenance=self._schedule_provenance(config, plan),
                rejected_attempts=tuple(schedule_rejects),
                rhs_evaluations=self._finish_rhs_work(),
            )

    def _advance_nonadaptive_to_time(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        t0: float,
        dt_out: float,
        y0: NDArray[np.floating],
        history: tuple[NDArray[np.floating], ...],
    ) -> NDArray[np.floating]:
        """
        Advance exactly one step to the next output time.

        Args:
            rhs_func: RHS function.
            plan: Run plan.
            t0: Initial time.
            dt_out: Output time step.
            y0: Initial state.
            history: Older accepted states for multistep methods, newest first.

        Returns:
            State at t0 + dt_out.
        """
        step = StepIO(
            t=t0,
            dt=dt_out,
            y=y0,
            out=self._y_try,
            err_out=self._err,
            history=history,
        )
        _ = self._attempt_step(rhs_func, plan=plan, step=step, estimate_error=False)
        return self._y_try

    def _advance_adaptive_to_time(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        t0: float,
        t1: float,
        control: _StepController,
    ) -> NDArray[np.floating]:
        """Advance the NumPy work state from ``t0`` to exactly ``t1``.

        Returns:
            State at ``t1``.
        """
        t = t0
        control.start_interval()
        while t < t1:
            remaining = t1 - t
            dt = control.next_size(t, remaining)
            step = StepIO(
                t=t, dt=dt, y=self._y_curr, out=self._y_try, err_out=self._err
            )
            order = self._attempt_step(rhs_func, plan=plan, step=step)
            error_norm = self._error_norm(
                self._err,
                self._y_try,
                self._y_curr,
                rtol=control.adaptive.rtol,
                atol=control.adaptive.atol,
            )
            if error_norm <= 1.0:
                control.accept(error_norm, order)
                t = t1 if dt == remaining else t + dt
                self._y_curr, self._y_try = self._y_try, self._y_curr
                continue
            self._reject_step(
                control,
                time=t,
                state=self._y_curr,
                candidate=self._y_try,
                error=self._err,
                error_norm=error_norm,
                order=order,
            )
        return self._y_curr

    @staticmethod
    def _require_nonlinear_plan(plan: RunPlan) -> NonlinearMethodConfig:
        """Return a resolved nonlinear configuration.

        Raises:
            RuntimeError: If a nonlinear method has an inconsistent plan.
        """
        if plan.nonlinear is None:
            msg = "Internal error: nonlinear method configuration is missing"
            raise RuntimeError(msg)
        return plan.nonlinear

    @staticmethod
    def _first_eager_failed_stage(
        stage_results: Sequence[NonlinearSolveResult],
    ) -> NonlinearSolveResult | None:
        """Return the first eager failure, or ``None`` while array tracing."""
        for result in stage_results:
            try:
                converged = bool(result.diagnostics.converged.item())
            except (TypeError, ValueError):
                return None
            if not converged:
                return result
        return None

    @contextmanager
    def _nonlinear_record_kept_on_failure(self) -> Iterator[None]:
        """Store the record of an SDIRK run that raises, then re-raise.

        Collecting here, rather than when the record is read, keeps JAX arrays
        inside the trace that made them and Torch arrays in their autograd mode.

        Yields:
            Nothing.
        """
        try:
            yield
        except BaseException:
            attempts, self._nonlinear_attempts = self._nonlinear_attempts, None
            if attempts is not None and attempts[1]:
                with suppress(Exception):  # the run's own error matters more
                    self._last_nonlinear_diagnostics = _collect_nonlinear_diagnostics(
                        *attempts, complete=False
                    )
            raise

    def _finish_nonlinear_diagnostics(
        self, reference: Array, records: Sequence[_NonlinearAttemptRecord]
    ) -> NonlinearIntegrationDiagnostics:
        """Build, store, and return the record of a completed run or replay.

        Returns:
            Compiled-safe nonlinear diagnostics.
        """
        diagnostics = _collect_nonlinear_diagnostics(reference, records, complete=True)
        self._last_nonlinear_diagnostics = diagnostics
        self._nonlinear_attempts = None
        return diagnostics

    def _advance_sdirk_adaptive_to_time(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        t0: float,
        t1: float,
        y0: Array,
        control: _StepController,
        records: list[_NonlinearAttemptRecord],
    ) -> Array:
        """Advance SDIRK2 adaptively, rejecting ordinary nonconvergence.

        Returns:
            State at ``t1`` in the input namespace.

        Raises:
            NonFiniteStepError: If the state at a step's start is non-finite.
        """
        nonlinear = self._require_nonlinear_plan(plan)
        t = t0
        y_current = y0
        control.start_interval()
        while t < t1:
            remaining = t1 - t
            dt = control.next_size(t, remaining)
            attempt = attempt_sdirk_step(
                tableau=SDIRK2_ALEXANDER,
                nonlinear_solver=nonlinear.solver,
                rhs=rhs_func,
                rhs_jacobian=nonlinear.rhs_jacobian,
                rhs_jvp=nonlinear.rhs_jvp,
                t=t,
                dt=dt,
                y=y_current,
            )
            converged = bool(attempt.converged.item())
            error_norm = (
                self._error_norm(
                    attempt.error,
                    attempt.state,
                    y_current,
                    rtol=control.adaptive.rtol,
                    atol=control.adaptive.atol,
                )
                if converged
                else float("inf")
            )
            accepted = error_norm <= 1.0
            records.append(
                _NonlinearAttemptRecord(
                    dt=dt,
                    accepted=accepted,
                    converged=attempt.converged,
                    stage_diagnostics=attempt.stage_diagnostics,
                )
            )
            if accepted:
                control.accept(error_norm, attempt.controller_order)
                t = t1 if dt == remaining else t + dt
                y_current = attempt.state
            elif converged:
                self._reject_step(
                    control,
                    time=t,
                    state=y_current,
                    candidate=attempt.state,
                    error=attempt.error,
                    error_norm=error_norm,
                    order=attempt.controller_order,
                )
            else:
                hopeless = self._non_finite_components(y_current)
                if hopeless is not None:
                    raise NonFiniteStepError(t, dt, hopeless)
                control.reject_nonconvergence(
                    t, self._non_finite_components(attempt.state)
                )
        return y_current

    def _run_sdirk(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        config: RunConfig,
    ) -> NonlinearIntegrationDiagnostics:
        """Run fixed or live-adaptive SDIRK2 with public diagnostics.

        Returns:
            Array-valued nonlinear integration diagnostics.

        Raises:
            NonlinearConvergenceError: If a fixed eager stage does not converge.
            ValueError: If an output interval is not strictly increasing.
        """
        nonlinear = self._require_nonlinear_plan(plan)
        time_grid = np.asarray(self.core.time_grid, dtype=float)
        reference = self.core.get_current_state()
        records: list[_NonlinearAttemptRecord] = []
        self._nonlinear_attempts = (reference, records)
        schedule_steps: list[tuple[float, ...]] = []
        schedule_rejects: list[int] = []

        control = (
            self._start_step_controller(rhs_func, method=plan.method, config=config)[0]
            if config.adaptive
            else None
        )

        for index in range(int(self.core.n_timesteps) - 1):
            t0 = float(time_grid[index])
            t1 = float(time_grid[index + 1])
            if t1 <= t0:
                raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)
            current_state = self.core.get_current_state()

            if control is not None:
                next_state = self._advance_sdirk_adaptive_to_time(
                    rhs_func,
                    plan=plan,
                    t0=t0,
                    t1=t1,
                    y0=current_state,
                    control=control,
                    records=records,
                )
                schedule_steps.append(tuple(control.accepted))
                schedule_rejects.append(control.rejected)
            else:
                result = evaluate_sdirk_step(
                    tableau=SDIRK2_ALEXANDER,
                    nonlinear_solver=nonlinear.solver,
                    rhs=rhs_func,
                    rhs_jacobian=nonlinear.rhs_jacobian,
                    rhs_jvp=nonlinear.rhs_jvp,
                    t=t0,
                    dt=t1 - t0,
                    y=current_state,
                )
                failed = self._first_eager_failed_stage(result.stage_results)
                records.append(
                    _NonlinearAttemptRecord(
                        dt=t1 - t0,
                        accepted=failed is None,
                        converged=result.converged,
                        stage_diagnostics=result.stage_diagnostics,
                    )
                )
                if failed is not None:
                    raise NonlinearConvergenceError(failed)
                next_state = result.state

            self._advance_output_state(next_state)

        if config.adaptive:
            self._last_adaptive_schedule = AdaptiveStepSchedule(
                output_times=tuple(float(value) for value in time_grid),
                step_sizes=tuple(schedule_steps),
                provenance=self._schedule_provenance(config, plan),
                rejected_attempts=tuple(schedule_rejects),
                rhs_evaluations=self._finish_rhs_work(),
            )
        return self._finish_nonlinear_diagnostics(reference, records)

    def _replay_sdirk_schedule(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        schedule: AdaptiveStepSchedule,
    ) -> NonlinearIntegrationDiagnostics:
        """Replay an SDIRK2 mesh and return compiled-safe diagnostics.

        Returns:
            Diagnostics for every replayed step and nonlinear stage.
        """
        nonlinear = self._require_nonlinear_plan(plan)
        reference = self.core.get_current_state()
        records: list[_NonlinearAttemptRecord] = []

        for t0, interval_steps in zip(
            schedule.output_times[:-1],
            schedule.step_sizes,
            strict=True,
        ):
            t = t0
            state = self.core.get_current_state()
            for dt in interval_steps:
                attempt: SdirkStepAttempt = attempt_sdirk_step(
                    tableau=SDIRK2_ALEXANDER,
                    nonlinear_solver=nonlinear.solver,
                    rhs=rhs_func,
                    rhs_jacobian=nonlinear.rhs_jacobian,
                    rhs_jvp=nonlinear.rhs_jvp,
                    t=t,
                    dt=dt,
                    y=state,
                )
                records.append(
                    _NonlinearAttemptRecord(
                        dt=dt,
                        accepted=True,
                        converged=attempt.converged,
                        stage_diagnostics=attempt.stage_diagnostics,
                    )
                )
                state = attempt.state
                t += dt
            self._advance_output_state(state)

        return self._finish_nonlinear_diagnostics(reference, records)

    # ------------------------------------------------------------------
    # Public run loop
    # ------------------------------------------------------------------

    def _validate_schedule_time_grid(self, schedule: AdaptiveStepSchedule) -> None:
        """Require a replay schedule to describe this core's output grid.

        Raises:
            ValueError: If the schedule and core output grids differ.
        """
        time_grid = np.asarray(self.core.time_grid)
        schedule_times = np.asarray(schedule.output_times, dtype=time_grid.dtype)
        if len(schedule_times) != len(time_grid) or not np.array_equal(
            schedule_times,
            time_grid,
        ):
            raise ValueError(_SCHEDULE_TIME_GRID_ERROR_MSG)

    def _replay_explicit_schedule(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        schedule: AdaptiveStepSchedule,
        forcing_breakpoints: tuple[float, ...],
        impulses: tuple[StateImpulse, ...],
    ) -> None:
        """Replay accepted explicit steps with functional Array-API kernels."""
        first_stage: Array | None = None
        events = _ImpulseSchedule(impulses)
        boundaries = events.boundaries(forcing_breakpoints)
        for (t0, t1), interval_steps in zip(
            pairwise(schedule.output_times),
            schedule.step_sizes,
            strict=True,
        ):
            starts = boundaries.step_times(t0, interval_steps)
            state = self.core.get_current_state()
            ends = (*starts[1:], t1)
            for t, dt, end in zip(starts, interval_steps, ends, strict=True):
                result = self._attempt_explicit_step(
                    rhs_func,
                    method=plan.method,
                    t=t,
                    dt=dt,
                    y=state,
                    first_stage=first_stage,
                    forcing_breakpoints=forcing_breakpoints,
                )
                state, jumped = events.apply(end, result.state)
                first_stage = None if jumped else result.last_stage
            self._advance_output_state(state)

    def _replay_array_implicit_schedule(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        schedule: AdaptiveStepSchedule,
    ) -> None:
        """Replay accepted implicit steps with functional Array-API kernels."""
        for t0, interval_steps in zip(
            schedule.output_times[:-1],
            schedule.step_sizes,
            strict=True,
        ):
            t = t0
            state = self.core.get_current_state()
            for dt in interval_steps:
                state, _error, _order = self._attempt_array_implicit_step(
                    rhs_func,
                    plan=plan,
                    t=t,
                    dt=dt,
                    y=state,
                    estimate_error=False,
                )
                t += dt
            self._advance_output_state(state)

    def _replay_numpy_implicit_schedule(
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        schedule: AdaptiveStepSchedule,
    ) -> None:
        """Replay accepted implicit steps with NumPy/SciPy scratch buffers.

        Raises:
            TypeError: If the state changes array ecosystems during replay.
        """
        for t0, interval_steps in zip(
            schedule.output_times[:-1],
            schedule.step_sizes,
            strict=True,
        ):
            state = self.core.get_current_state()
            if not isinstance(state, np.ndarray):
                raise TypeError(
                    _NUMPY_ARRAY_ERROR_MSG.format(type_name=type(state).__name__)
                )
            np.copyto(self._y_curr, state)
            t = t0
            for dt in interval_steps:
                step = StepIO(
                    t=t,
                    dt=dt,
                    y=self._y_curr,
                    out=self._y_try,
                    err_out=self._err,
                )
                self._attempt_step(rhs_func, plan=plan, step=step, estimate_error=False)
                self._y_curr, self._y_try = self._y_try, self._y_curr
                t += dt
            self._advance_output_state(self._y_curr)

    def _replay_scan_schedule(  # noqa: PLR0913
        self,
        rhs_func: RHSFunction,
        *,
        plan: RunPlan,
        schedule: AdaptiveStepSchedule,
        adapter: LoopAdapter,
        checkpoint: bool,
        forcing_breakpoints: tuple[float, ...],
    ) -> None:
        """Replay a whole mesh with one namespace-native scan.

        Seed the carry with one accepted step so Dormand--Prince's FSAL cache
        has an array structure throughout the scan. Euler and RK4 retain their
        accepted two-half-step updates by using the adaptive attempt kernels.

        Raises:
            ValueError: If the adapter cannot checkpoint when requested.
        """
        if checkpoint and adapter.checkpoint is None:
            msg = "The selected loop adapter does not support checkpointing"
            raise ValueError(msg)
        initial = self.core.get_current_state()
        starts: list[float] = []
        sizes: list[float] = []
        output_indices: list[int] = []
        for start, steps in zip(
            schedule.output_times[:-1], schedule.step_sizes, strict=True
        ):
            step_starts = _ForcingSchedule(forcing_breakpoints).step_times(start, steps)
            for time, dt in zip(step_starts, steps, strict=True):
                starts.append(time)
                sizes.append(dt)
            output_indices.append(len(sizes) - 1)
        if not sizes:
            return

        def advance(
            carry: tuple[Array, Array | None],
            step: tuple[Scalar, Scalar],
        ) -> tuple[tuple[Array, Array | None], Array]:
            state, cached = carry
            # The step kernels accept traced scalars, though typed for host ones.
            time, dt = cast("tuple[float, float]", step)
            if plan.method in _EXPLICIT_METHODS:
                result = self._attempt_explicit_step(
                    rhs_func,
                    method=plan.method,
                    t=time,
                    dt=dt,
                    y=state,
                    first_stage=cached,
                    forcing_breakpoints=forcing_breakpoints,
                )
                return (result.state, result.last_stage), result.state
            state, _error, _order = self._attempt_array_implicit_step(
                rhs_func,
                plan=plan,
                t=time,
                dt=dt,
                y=state,
                estimate_error=False,
            )
            return (state, None), state

        body = (
            adapter.checkpoint(advance)
            if checkpoint and adapter.checkpoint
            else advance
        )
        trajectory, _record = _scan_output_rows(
            adapter, body, initial, (starts, sizes), output_indices
        )
        self._apply_output_trajectory(trajectory)

    def replay_adaptive_schedule(
        self,
        rhs_func: RHSFunction,
        schedule: AdaptiveStepSchedule,
        *,
        config: RunConfig,
    ) -> NonlinearIntegrationDiagnostics | None:
        """Replay a recorded adaptive mesh through the configured method.

        Replay bypasses error norms and accept/reject decisions while invoking
        the same high-order step kernels used by a live adaptive solve. With a
        JAX state, the static Python schedule can therefore be traced by
        ``jax.jit`` and differentiated with respect to array-valued model inputs.

        Args:
            rhs_func: Function computing the explicit RHS F(t, y).
            schedule: Accepted step mesh recorded by an adaptive run.
            config: Matching adaptive run configuration.

        Returns:
            Array-valued nonlinear diagnostics for SDIRK2, otherwise ``None``.
            Opt-in output-state checks are available through
            :attr:`last_state_diagnostics`, independently of this return value.

        Raises:
            TypeError: If schedule has the wrong type or the state changes array
                ecosystems during replay.
            ValueError: If config is not adaptive, the output grid differs,
                required provenance is absent, or structural provenance differs.
        """
        if not isinstance(schedule, AdaptiveStepSchedule):
            msg = "schedule must be an AdaptiveStepSchedule"
            raise TypeError(msg)
        if not config.adaptive:
            msg = "Schedule replay requires config.adaptive=True"
            raise ValueError(msg)

        self._rhs_work = None
        self._last_adaptive_schedule = None
        self._last_nonlinear_diagnostics = None
        self._nonlinear_attempts = None
        self._state_monitor = None
        self._validate_schedule_time_grid(schedule)
        plan = self._resolve_run_plan(config)
        self._validate_schedule_provenance(schedule, config, plan)
        _ImpulseSchedule(config.impulses).boundaries(
            config.forcing_breakpoints
        ).validate_mesh(schedule.output_times, schedule.step_sizes)
        self._start_state_diagnostics(config)

        adapter = None
        if config.replay_loop != "unroll" and not config.impulses:
            adapter = get_loop_adapter(_namespace_of(self.core.get_current_state()))
            if plan.method == "sdirk2":
                adapter = None
            if config.replay_loop == "scan" and adapter is None:
                msg = (
                    "Scan replay requires a loop adapter and a method other than SDIRK2"
                )
                raise ValueError(msg)
        if adapter is not None:
            self._replay_scan_schedule(
                rhs_func,
                plan=plan,
                schedule=schedule,
                adapter=adapter,
                checkpoint=config.replay_checkpoint,
                forcing_breakpoints=config.forcing_breakpoints,
            )
            self._last_adaptive_schedule = schedule
            return None

        if plan.method == "sdirk2":
            diagnostics = self._replay_sdirk_schedule(
                rhs_func,
                plan=plan,
                schedule=schedule,
            )
            self._last_adaptive_schedule = schedule
            return diagnostics
        if plan.method in _EXPLICIT_METHODS:
            self._replay_explicit_schedule(
                rhs_func,
                plan=plan,
                schedule=schedule,
                forcing_breakpoints=config.forcing_breakpoints,
                impulses=config.impulses,
            )
        else:
            current_state = self.core.get_current_state()
            if plan.method == "imex-ark3" or not isinstance(current_state, np.ndarray):
                self._replay_array_implicit_schedule(
                    rhs_func,
                    plan=plan,
                    schedule=schedule,
                )
            else:
                self._replay_numpy_implicit_schedule(
                    rhs_func,
                    plan=plan,
                    schedule=schedule,
                )

        self._last_adaptive_schedule = schedule
        return None

    def run(  # noqa: PLR0914
        self,
        rhs_func: RHSFunction,
        *,
        config: RunConfig | None = None,
    ) -> NonlinearIntegrationDiagnostics | None:
        """Advance the ModelCore state through its time grid.

        Args:
            rhs_func: Function computing the explicit RHS F(t, y).
            config: Optional run configuration. If None, defaults are used.

        Returns:
            Array-valued nonlinear diagnostics for SDIRK2, otherwise ``None``.
            Opt-in output-state checks are available through
            :attr:`last_state_diagnostics`, independently of this return value.

        Raises:
            TypeError: If the state changes array ecosystems during a run.
            ValueError: If invalid parameters are provided.

        Examples:
            >>> import numpy as np
            >>> from op_engine import ModelCore
            >>> from op_engine.core_solver import RunConfig
            >>> core = ModelCore(1, 1, np.linspace(0.0, 1.0, 11))
            >>> core.set_initial_state(np.array([[1.0]]))
            >>> def decay(time, state):
            ...     return -state
            >>> CoreSolver(core).run(decay, config=RunConfig(method="rk4"))
            >>> np.allclose(core.state_array[-1, 0, 0], np.exp(-1.0), rtol=1e-5)
            True
        """
        self._rhs_work = None
        self._last_adaptive_schedule = None
        self._last_nonlinear_diagnostics = None
        self._nonlinear_attempts = None
        self._state_monitor = None
        cfg = config or RunConfig()
        plan = self._resolve_run_plan(cfg)
        self._start_state_diagnostics(cfg)
        rhs_func = self._count_discovery_rhs(rhs_func, plan=plan, adaptive=cfg.adaptive)

        adapter = self._fixed_loop_adapter(cfg)
        if adapter is not None:
            return self._run_fixed_scan(
                rhs_func, plan=plan, config=cfg, adapter=adapter
            )

        if plan.method == "sdirk2":
            with self._nonlinear_record_kept_on_failure():
                return self._run_sdirk(rhs_func, plan=plan, config=cfg)

        if plan.method in _EXPLICIT_METHODS:
            self._run_explicit(rhs_func, plan=plan, config=cfg)
            return None

        current_state = self.core.get_current_state()
        if plan.method == "imex-ark3" or not isinstance(current_state, np.ndarray):
            self._run_array_implicit(rhs_func, plan=plan, config=cfg)
            return None

        time_grid = np.asarray(self.core.time_grid, dtype=float)
        n_steps = int(self.core.n_timesteps)
        history = MultistepHistory[NDArray[np.floating]](
            capacity=BDF2.stored_state_history if plan.method == "bdf2" else 0,
        )
        schedule_steps: list[tuple[float, ...]] = []
        schedule_rejects: list[int] = []

        control = (
            self._start_step_controller(rhs_func, method=plan.method, config=cfg)[0]
            if cfg.adaptive
            else None
        )

        for idx in range(n_steps - 1):
            t0 = float(time_grid[idx])
            t1 = float(time_grid[idx + 1])
            if t1 <= t0:
                raise ValueError(_TIME_GRID_INCREASING_ERROR_MSG)
            dt_out = t1 - t0

            state = self.core.get_current_state()
            if not isinstance(state, np.ndarray):
                raise TypeError(
                    _NUMPY_ARRAY_ERROR_MSG.format(type_name=type(state).__name__)
                )
            np.copyto(self._y_curr, state)

            if control is None:
                y_next = self._advance_nonadaptive_to_time(
                    rhs_func,
                    plan=plan,
                    t0=t0,
                    dt_out=dt_out,
                    y0=self._y_curr,
                    history=history.states,
                )
                history = history.push(self._y_curr)
                self._advance_output_state(y_next)
                continue

            y_end = self._advance_adaptive_to_time(
                rhs_func, plan=plan, t0=t0, t1=t1, control=control
            )
            schedule_steps.append(tuple(control.accepted))
            schedule_rejects.append(control.rejected)
            history = history.push(self._y_curr)
            self._advance_output_state(y_end)

        if cfg.adaptive:
            self._last_adaptive_schedule = AdaptiveStepSchedule(
                output_times=tuple(float(value) for value in time_grid),
                step_sizes=tuple(schedule_steps),
                provenance=self._schedule_provenance(cfg, plan),
                rejected_attempts=tuple(schedule_rejects),
                rhs_evaluations=self._finish_rhs_work(),
            )
        return None
