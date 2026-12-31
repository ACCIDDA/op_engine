"""Backend-neutral contracts for nonlinear stage solves.

By default the portable dense implementation performs a fixed number of
Newton iterations. Static iteration counts keep the numerical loop traceable
by array systems such as JAX; convergence is reported as array-valued
diagnostics and is never converted to a host boolean inside the solve. The
opt-in ``NewtonConfig.early_exit`` stops eager solves at the first converged
iterate and masks later updates on loop-adapter namespaces (JAX, compiled Torch).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Integral
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

import numpy as np

from ._array import array_namespace as _namespace_of
from ._typing import Array
from .loop_ops import get_loop_adapter

if TYPE_CHECKING:
    from .linear_operator import LinearSolveDiagnostics

NonlinearResidual = Callable[[Array], Array]
NonlinearJacobian = Callable[[Array], Array]
JacobianVectorProduct = Callable[[Array, Array], Array]


@dataclass(frozen=True, slots=True)
class NonlinearStageContext:
    """Explicit SDIRK stage metadata, freshly bound on every stage and retry."""

    time: float
    step_size: float
    diagonal_step: float
    stage_index: int


@dataclass(slots=True, frozen=True)
class NonlinearProblem:
    """Residual and optional derivative actions for a nonlinear equation.

    ``residual(x)`` must return an array with the same shape, dtype, and array
    namespace as ``x``. ``jacobian(x)`` returns a dense square array acting on
    the flattened residual. ``jvp(x, vector)`` returns ``J(x) @ vector`` with
    the same structure as ``x``. Solvers may require either derivative form;
    :class:`DenseNewtonSolver` specifically requires ``jacobian``.

    Attributes:
        residual: Residual function whose root is sought.
        jacobian: Optional dense Jacobian function.
        jvp: Optional matrix-free Jacobian-vector product.
        context: Caller-owned stage/linearization metadata; no cache is created.
    """

    residual: NonlinearResidual
    jacobian: NonlinearJacobian | None = None
    jvp: JacobianVectorProduct | None = None
    context: object | None = None

    def __post_init__(self) -> None:
        """Validate callback presence.

        Raises:
            TypeError: If a supplied callback is not callable.
        """
        for name, callback in (
            ("residual", self.residual),
            ("jacobian", self.jacobian),
            ("jvp", self.jvp),
        ):
            if callback is not None and not callable(callback):
                msg = f"Nonlinear problem {name} must be callable"
                raise TypeError(msg)


@dataclass(slots=True, frozen=True)
class NewtonConfig:
    """Static configuration for the portable dense Newton solver.

    Attributes:
        max_iterations: Number of Newton updates to unroll; with
            ``early_exit``, the maximum number applied.
        rtol: Relative convergence tolerance. With ``convergence="residual"``
            it scales the initial residual RMS; with ``"scaled"`` it scales
            each component of the current iterate.
        atol: Absolute convergence tolerance: the residual RMS floor, or the
            per-component scale floor with ``convergence="scaled"``.
        damping: Fixed multiplier applied to every Newton update.
        convergence: Keyword-only. ``"residual"`` (default) accepts
            ``rms(r) <= atol + rtol * rms(r0)``. ``"scaled"`` accepts
            ``rms(r_i / (atol + rtol * |x_i|)) <= 1``, the same
            ``atol + rtol * |x|`` weighting as the step controller but with a
            scalar ``atol`` and the current iterate rather than
            ``max(|previous|, |new|)``. It assumes residuals in the iterate's
            units (such as SDIRK stage residuals) and requires ``atol > 0``.
        early_exit: Keyword-only. Return the first updated iterate that passes
            the test. At least one update is always applied, so a passing
            initial guess still yields a derivative of the implicit equation
            rather than of the guess. ``DenseNewtonSolver`` requires
            ``damping=1`` for this, because one damped update would keep part of
            the guess's derivative. Namespaces without a registered loop
            adapter (eager NumPy, Torch, CuPy) stop updating, reading one host
            boolean per update. Namespaces with an adapter (JAX, or Torch after
            registering ``torch_compile_loop_adapter``) run the full trip and
            mask updates after convergence, which ``jax.jit`` and
            ``torch.compile`` can capture.
    """

    max_iterations: int = 8
    rtol: float = 1e-8
    atol: float = 1e-10
    damping: float = 1.0
    convergence: Literal["residual", "scaled"] = field(default="residual", kw_only=True)
    early_exit: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        """Validate static solver parameters.

        Raises:
            ValueError: If an iteration count, tolerance or mode is invalid.
            TypeError: If ``early_exit`` is not a bool.
        """
        if (
            not isinstance(self.max_iterations, Integral)
            or isinstance(self.max_iterations, bool)
            or self.max_iterations < 1
        ):
            msg = "max_iterations must be a positive integer"
            raise ValueError(msg)
        if not np.isfinite(self.rtol) or self.rtol < 0.0:
            msg = "rtol must be finite and non-negative"
            raise ValueError(msg)
        if not np.isfinite(self.atol) or self.atol < 0.0:
            msg = "atol must be finite and non-negative"
            raise ValueError(msg)
        if not np.isfinite(self.damping) or not (0.0 < self.damping <= 1.0):
            msg = "damping must be finite and in (0, 1]"
            raise ValueError(msg)
        if self.convergence not in {"residual", "scaled"}:
            msg = "convergence must be 'residual' or 'scaled'"
            raise ValueError(msg)
        if self.convergence == "scaled" and self.atol <= 0.0:
            msg = "scaled convergence requires a positive atol"
            raise ValueError(msg)
        if not isinstance(self.early_exit, bool):
            msg = "early_exit must be a bool"
            raise TypeError(msg)


@dataclass(slots=True, frozen=True)
class NonlinearSolveDiagnostics:
    """Array-safe diagnostics from a nonlinear solve.

    ``converged`` and the norm fields are zero-dimensional arrays in the
    initial guess's namespace. Keeping them on-device avoids an accidental
    host synchronization or tracer conversion in compiled code.

    Attributes:
        converged: Boolean array indicating finite residual convergence.
        iterations: Number of nonlinear updates computed. A traced
            ``early_exit`` solve computes, but does not apply, masked updates.
        residual_evaluations: Number of residual evaluations performed.
        jacobian_evaluations: Number of dense Jacobian evaluations performed.
        initial_residual_norm: RMS norm before the first update.
        residual_norm: RMS norm after the final update.
        step_norm: RMS norm of the final damped update.
        linear_solves: Checked eager inner solves in execution order.
        termination: Optional eager solver termination code (zero is unspecified).
        jvp_evaluations: Number of residual derivative actions evaluated.
        backtracks: Number of step-length reductions attempted.
        scaled_residual_norm: With ``convergence="scaled"``, the final
            ``rms(r_i / (atol + rtol * |x_i|))``; converged requires ``<= 1``.
    """

    converged: Array
    iterations: int
    residual_evaluations: int
    jacobian_evaluations: int
    initial_residual_norm: Array
    residual_norm: Array
    step_norm: Array
    linear_solves: tuple[LinearSolveDiagnostics, ...] = ()
    termination: int = 0
    jvp_evaluations: int = 0
    backtracks: int = 0
    scaled_residual_norm: Array | None = None


@dataclass(slots=True, frozen=True)
class NonlinearSolveResult:
    """Candidate root, final residual, and convergence diagnostics."""

    value: Array
    residual: Array
    diagnostics: NonlinearSolveDiagnostics


@runtime_checkable
class NonlinearSolver(Protocol):
    """Backend-neutral interface implemented by nonlinear solvers."""

    def solve(
        self,
        problem: NonlinearProblem,
        initial_guess: Array,
        /,
    ) -> NonlinearSolveResult:
        """Return a candidate root and explicit convergence diagnostics."""


def _validate_like(value: Array, reference: Array, *, label: str) -> None:
    """Validate a callback result against its iterate.

    Raises:
        TypeError: If array namespace or dtype changes.
        ValueError: If array shape changes.
    """
    expected_namespace = _namespace_of(reference)
    actual_namespace = _namespace_of(value)
    if actual_namespace is not expected_namespace:
        msg = f"{label} must preserve the iterate array namespace"
        raise TypeError(msg)
    if value.shape != reference.shape:
        msg = (
            f"{label} shape {value.shape} does not match iterate shape "
            f"{reference.shape}"
        )
        raise ValueError(msg)
    if value.dtype != reference.dtype:
        msg = f"{label} must preserve the iterate dtype"
        raise TypeError(msg)


def _rms_norm(value: Array) -> Array:
    """Return the RMS norm as a scalar in ``value``'s namespace."""
    xp = _namespace_of(value)
    magnitude = xp.abs(value)
    squared = xp.multiply(magnitude, magnitude)
    return cast("Array", xp.sqrt(xp.mean(squared)))


def _scaled_rms(residual: Array, iterate: Array, config: NewtonConfig) -> Array:
    """Return ``rms(r_i / (atol + rtol * |x_i|))`` in ``residual``'s namespace."""
    xp = _namespace_of(residual)
    scale = xp.add(xp.multiply(xp.abs(iterate), config.rtol), config.atol)
    # An atol below the dtype's range would make exact zero components 0 / 0.
    scale = xp.maximum(
        scale, xp.asarray(xp.finfo(scale.dtype).smallest_normal, dtype=scale.dtype)
    )
    return _rms_norm(cast("Array", xp.divide(xp.abs(residual), scale)))


def _passes(
    residual: Array, iterate: Array, tolerance: Array, config: NewtonConfig
) -> Array:
    """Return the configured finite convergence test as a scalar array."""
    xp = _namespace_of(residual)
    if config.convergence == "scaled":
        within = xp.less_equal(_scaled_rms(residual, iterate, config), 1.0)
    else:
        within = xp.less_equal(_rms_norm(residual), tolerance)
    return cast("Array", xp.logical_and(xp.all(xp.isfinite(residual)), within))


def _checked_jacobian(
    jacobian: NonlinearJacobian, iterate: Array, n_unknowns: int
) -> Array:
    """Evaluate a dense Jacobian and validate it against the flattened iterate.

    Returns:
        Jacobian with shape ``(n_unknowns, n_unknowns)``.

    Raises:
        TypeError: If array namespace or dtype changes.
        ValueError: If the Jacobian is not the flattened system's square shape.
    """
    jacobian_value = jacobian(iterate)
    if _namespace_of(jacobian_value) is not _namespace_of(iterate):
        msg = "jacobian must preserve the iterate array namespace"
        raise TypeError(msg)
    expected_jacobian_shape = (n_unknowns, n_unknowns)
    if jacobian_value.shape != expected_jacobian_shape:
        msg = (
            f"jacobian shape {jacobian_value.shape} does not match "
            f"flattened system shape {expected_jacobian_shape}"
        )
        raise ValueError(msg)
    if jacobian_value.dtype != iterate.dtype:
        msg = "jacobian must preserve the iterate dtype"
        raise TypeError(msg)
    return jacobian_value


@dataclass(slots=True, frozen=True)
class DenseNewtonSolver:
    """Portable dense Newton solver with statically unrolled iterations.

    ``NewtonConfig.early_exit`` opts into stopping at the first converged
    update. The solver has no hidden warm-start state. Every call begins from the
    explicit ``initial_guess`` supplied by the numerical method. Automatic
    differentiation follows the performed Newton iterations; this class does
    not install an implicit-function or custom derivative rule.

    Attributes:
        config: Static iteration, tolerance, and damping configuration.
    """

    config: NewtonConfig = NewtonConfig()

    def __post_init__(self) -> None:
        """Reject early exit from damped updates.

        Raises:
            ValueError: If ``early_exit`` is combined with ``damping < 1``.
        """
        if self.config.early_exit and self.config.damping < 1.0:
            msg = "DenseNewtonSolver early_exit requires damping=1"
            raise ValueError(msg)

    def solve(  # noqa: PLR0914
        self,
        problem: NonlinearProblem,
        initial_guess: Array,
        /,
    ) -> NonlinearSolveResult:
        """Run dense Newton updates, fixed in number unless ``early_exit``.

        Args:
            problem: Residual and dense Jacobian callbacks.
            initial_guess: Explicit warm start in the desired array namespace.

        Returns:
            Candidate root with array-valued convergence diagnostics.

        Raises:
            TypeError: If callbacks change namespace or dtype.
            ValueError: If no dense Jacobian is supplied or shapes are invalid.
        """
        jacobian = problem.jacobian
        if jacobian is None:
            msg = "DenseNewtonSolver requires NonlinearProblem.jacobian"
            raise ValueError(msg)

        xp = _namespace_of(initial_guess)
        n_unknowns = math.prod(initial_guess.shape)
        if n_unknowns < 1:
            msg = "initial_guess must contain at least one value"
            raise ValueError(msg)
        if not (
            xp.isdtype(initial_guess.dtype, "real floating")
            or xp.isdtype(initial_guess.dtype, "complex floating")
        ):
            msg = "initial_guess must have a floating-point dtype"
            raise TypeError(msg)

        iterate = cast(
            "Array",
            xp.asarray(initial_guess, dtype=initial_guess.dtype),
        )
        residual = problem.residual(iterate)
        _validate_like(residual, iterate, label="residual")
        initial_residual_norm = _rms_norm(residual)
        applied_step = cast("Array", xp.zeros_like(iterate))
        config = self.config
        tolerance = xp.add(
            xp.asarray(config.atol, dtype=initial_residual_norm.dtype),
            xp.multiply(initial_residual_norm, config.rtol),
        )
        # Adapter namespaces (JAX, compiled Torch) may be traced; they mask.
        host_exit = config.early_exit and get_loop_adapter(xp) is None
        # The guess is never returned: its derivative ignores the implicit equation.
        done: Array | None = None
        iterations = 0

        for _ in range(config.max_iterations):
            if host_exit and done is not None and bool(done):
                break
            jacobian_value = _checked_jacobian(jacobian, iterate, n_unknowns)
            rhs = xp.negative(xp.reshape(residual, (n_unknowns,)))
            if done is not None and not host_exit:
                # Masked updates still enter AD (0 * nan = nan); give them a
                # finite solve so a singular converged Jacobian cannot leak.
                jacobian_value = xp.where(
                    done,
                    xp.eye(n_unknowns, dtype=jacobian_value.dtype),
                    jacobian_value,
                )
                rhs = xp.where(done, xp.zeros_like(rhs), rhs)
            delta_flat = xp.linalg.solve(jacobian_value, rhs)
            delta = xp.reshape(delta_flat, iterate.shape)
            step = cast("Array", xp.multiply(delta, config.damping))
            candidate = cast("Array", xp.add(iterate, step))
            candidate_residual = problem.residual(candidate)
            _validate_like(candidate_residual, candidate, label="residual")
            iterations += 1
            if done is None or host_exit:
                applied_step, iterate, residual = step, candidate, candidate_residual
            else:
                applied_step = cast("Array", xp.where(done, applied_step, step))
                iterate = cast("Array", xp.where(done, iterate, candidate))
                residual = cast("Array", xp.where(done, residual, candidate_residual))
            if config.early_exit:
                done = _passes(residual, iterate, tolerance, config)

        residual_norm = _rms_norm(residual)
        step_norm = _rms_norm(applied_step)
        converged = _passes(residual, iterate, tolerance, config)
        diagnostics = NonlinearSolveDiagnostics(
            converged=converged,
            iterations=iterations,
            residual_evaluations=iterations + 1,
            jacobian_evaluations=iterations,
            initial_residual_norm=initial_residual_norm,
            residual_norm=residual_norm,
            step_norm=step_norm,
            scaled_residual_norm=(
                _scaled_rms(residual, iterate, config)
                if config.convergence == "scaled"
                else None
            ),
        )
        return NonlinearSolveResult(iterate, residual, diagnostics)


class NonlinearConvergenceError(RuntimeError):
    """Raised by an eager boundary when a nonlinear solve did not converge."""

    def __init__(self, result: NonlinearSolveResult) -> None:
        """Store the failed result and its diagnostics."""
        self.result = result
        diagnostics = result.diagnostics
        scaled = diagnostics.scaled_residual_norm
        super().__init__(
            "Nonlinear solve did not converge after "
            f"{diagnostics.iterations} iterations; "
            f"residual RMS={diagnostics.residual_norm.item()!r}"
            + ("" if scaled is None else f"; scaled residual RMS={scaled.item()!r}")
        )


def require_converged(result: NonlinearSolveResult) -> NonlinearSolveResult:
    """Return a converged result or raise at an eager host boundary.

    This function intentionally converts the scalar convergence array to a
    Python boolean. Do not call it from ``jax.jit`` or another traced region;
    compiled integrations must return diagnostics and validate them afterward.

    Args:
        result: Result to validate.

    Returns:
        The unchanged converged result.

    Raises:
        NonlinearConvergenceError: If the result did not converge.
    """
    if not bool(result.diagnostics.converged.item()):
        raise NonlinearConvergenceError(result)
    return result


__all__ = [
    "DenseNewtonSolver",
    "JacobianVectorProduct",
    "NewtonConfig",
    "NonlinearConvergenceError",
    "NonlinearJacobian",
    "NonlinearProblem",
    "NonlinearResidual",
    "NonlinearSolveDiagnostics",
    "NonlinearSolveResult",
    "NonlinearSolver",
    "NonlinearStageContext",
    "require_converged",
]
