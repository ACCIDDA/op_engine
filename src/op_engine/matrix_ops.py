"""
Matrix operations and linear solvers for multiphysics modeling.

This module provides small, performance-oriented numerical utilities used by
multiphysics engines:

- Construction of common 1D linear operators (e.g., upwind advection, Laplacian).
- Cached implicit solves for repeated linear systems with fixed operators.
- High-throughput aggregation utilities for large numbers of subpopulations.
- Optional Kronecker composition utilities for separable multi-axis operators.

Design notes:
    * Dense implicit solves use the input state's Array-API ``linalg.solve``.
    * Sparse acceleration is selected structurally from a registry containing
      SciPy and, when installed, CuPy adapters.
    * Cache semantics: sparse factorizations are keyed by (id(left_op),
      id(right_op)) within each ecosystem and retain those exact operator
      objects to prevent stale hits after Python ID recycling. For caching to
      be effective, operator objects must be constructed once and reused.

Stage operator factories (IMEX/TR-BDF2 support):
    TR-BDF2 and similar IMEX methods can require *stage-specific* implicit
    operators that depend on:
        - dt (time step)
        - scale (method stage scalar)
        - t (stage time)
        - y (stage state)
        - stage (a label, e.g. "tr" or "bdf2")

    This module supports dynamic base operators via a builder:
        base_builder(t, y, stage) -> Operator

    Then the stage-operator factory produces (L, R) to solve:
        L @ y_next = R @ y_in

    where (L, R) follow schemes like implicit Euler or trapezoidal.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import import_module
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
from array_api_compat import device
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.sparse import (
    coo_matrix,
    csc_array,
    csc_matrix,
    csr_array,
    csr_matrix,
    diags,
    identity,
    issparse,
    kron,
)
from scipy.sparse.linalg import LinearOperator
from scipy.sparse.linalg import factorized as sparse_factorized

from ._array import array_namespace as _namespace_of
from .linear_operator import (
    ActionOperator,
    LinearSolveOptions,
    LinearSolver,
    LinearSolveRequest,
    require_linear_converged,
    solve_linear,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._typing import Array


# =============================================================================
# Public operator types (backend-friendly)
# =============================================================================

DenseOperator: TypeAlias = NDArray[np.floating]
SparseOperator: TypeAlias = csr_matrix | csc_matrix | csr_array | csc_array
Operator: TypeAlias = DenseOperator | SparseOperator


# =============================================================================
# Stage operator factory types
# =============================================================================

StageName: TypeAlias = str | None


@dataclass(frozen=True, slots=True)
class StageOperatorContext:
    """Context passed to time/state-dependent operator builders.

    Attributes:
        t: Stage time.
        y: Stage state in its runtime Array-API namespace.
        stage: Optional stage label (e.g. "tr", "bdf2").
        extra: Optional extra payload for future use (kept generic).
    """

    t: float
    y: Array
    stage: StageName = None
    extra: Any | None = None


# Dynamic base operator builder:
#   base_builder(ctx) -> Operator
BaseOperatorBuilder: TypeAlias = "Callable[[StageOperatorContext], Operator]"

# Stage operator factory:
#   factory(dt, scale, ctx) -> (L, R)
StageOperatorFactory: TypeAlias = (
    "Callable[[float, float, StageOperatorContext], tuple[Operator, Operator]]"
)


# =============================================================================
# Small data containers
# =============================================================================


@dataclass(frozen=True, slots=True)
class GridGeometry:
    """Geometry of a 1D spatial grid.

    Attributes:
        n: Number of grid points.
        dx: Grid spacing.
    """

    n: int
    dx: float

    def __post_init__(self) -> None:
        """Validate context-free grid geometry.

        Raises:
            ValueError: If the grid size or spacing is invalid.
        """
        if not isinstance(self.n, Integral) or isinstance(self.n, bool) or self.n < 1:
            msg = "n must be a positive integer"
            raise ValueError(msg)
        if not np.isfinite(self.dx) or self.dx <= 0.0:
            msg = "dx must be finite and positive"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DiffusionConfig:
    """Configuration for diffusion-like linear operators.

    Attributes:
        coeff: Physical diffusion coefficient D (units length^2 / time).
        dtype: Floating dtype (e.g. np.float64).
        bc: Boundary condition; either "neumann" or "absorbing".
    """

    coeff: float
    dtype: DTypeLike = np.float64
    bc: str = "neumann"

    def __post_init__(self) -> None:
        """Validate context-free diffusion parameters.

        Raises:
            ValueError: If the coefficient or boundary condition is invalid.
        """
        if not np.isfinite(self.coeff) or self.coeff < 0.0:
            msg = "coeff must be finite and non-negative"
            raise ValueError(msg)
        if self.bc not in {"neumann", "absorbing"}:
            raise ValueError(_UNKNOWN_BC_ERROR.format(bc=self.bc))
        np.dtype(self.dtype)


# === Internal autodispatch threshold (tuned empirically) ===
# Below this size, dense ops tend to be faster; above it, sparse is preferred.
_DISPATCH_THRESHOLD = 350

# =============================================================================
# Implicit solver cache
# =============================================================================

# Cache for sparse implicit factorizations. The public key semantics remain
# ``(id(L), id(R))`` within each registered sparse ecosystem; metadata guards
# against incompatible shapes or dtypes. Cache entries retain the operators
# themselves so their IDs cannot be recycled while the entry remains live.
_SolverMeta = tuple[tuple[int, int], tuple[int, int], str, str, bool]
_SolverCacheEntry: TypeAlias = tuple[_SolverMeta, object, object, Any]


@dataclass(frozen=True, slots=True)
class SparseAdapter:
    """Function bundle in the existing sparse/operator registry.

    Sparse acceleration is optional: dense operators always fall back to the
    input array's Array-API ``linalg.solve`` implementation. Adapters are
    selected structurally with their own ``issparse`` predicate. Existing
    factorize/solve/cache_key bundles retain their historical identity cache.
    Alternatively, ``linear_solver`` opts into a checked, uncached eager NumPy
    solve. The two routes are mutually exclusive. ``accepts_right`` optionally
    recognizes mixed right operators; otherwise ``issparse`` must accept both.
    New callbacks own preparation, context invalidation and preconditioner use.
    """

    ecosystem_id: str
    issparse: Callable[[object], bool]
    factorize: Callable[[object], Any] | None = None
    solve: Callable[[Any, object, Array], Array] | None = None
    cache_key: Callable[[object, object], tuple[int, int]] | None = None
    linear_solver: LinearSolver | None = None
    solve_options: LinearSolveOptions = field(default_factory=LinearSolveOptions)
    preconditioner: ActionOperator | None = None
    context: object | None = None
    accepts_right: Callable[[object], bool] | None = None

    def __post_init__(self) -> None:
        """Reject incomplete or conflicting dispatch routes.

        Raises:
            ValueError: If the identifier or route configuration is invalid.
            TypeError: If a predicate or callback is not callable.
        """
        if (
            not isinstance(self.ecosystem_id, str)
            or not self.ecosystem_id
            or self.ecosystem_id.strip() != self.ecosystem_id
        ):
            msg = "adapter ecosystem_id must be a nonempty stripped string"
            raise ValueError(msg)
        if not callable(self.issparse):
            msg = "adapter issparse predicate must be callable"
            raise TypeError(msg)
        legacy = (self.factorize, self.solve, self.cache_key)
        if (self.linear_solver is None and any(v is None for v in legacy)) or (
            self.linear_solver is not None and any(v is not None for v in legacy)
        ):
            msg = "supply either factorize/solve/cache_key or linear_solver"
            raise ValueError(msg)
        for callback in (
            self.issparse,
            *legacy,
            self.linear_solver,
            self.accepts_right,
        ):
            if callback is not None and not callable(callback):
                msg = "adapter callbacks and predicates must be callable"
                raise TypeError(msg)
        if self.linear_solver is None and (
            self.preconditioner is not None
            or self.context is not None
            or self.solve_options != LinearSolveOptions()
        ):
            msg = "solve options, preconditioner and context require linear_solver"
            raise ValueError(msg)


_SPARSE_ADAPTERS: dict[str, SparseAdapter] = {}
_IMPLICIT_SOLVER_CACHE: dict[
    tuple[str, int, int],
    _SolverCacheEntry,
] = {}


# =============================================================================
# Error message constants
# =============================================================================

_UNKNOWN_BC_ERROR = "Unknown bc: {bc}"
_VALUES_2D_ERROR = "values must be 2D (N, K)"
_GROUP_IDS_LENGTH_ERROR = "group_ids and values must have the same length along axis 0"
_OPERATORS_SQUARE_ERROR = "Operator must be square; got shape {shape}"
_OPERATORS_DIM_ERROR = "Operator shape {shape} is incompatible with x shape {x_shape}"
_X_NDIM_ERROR = "x must be 1D or 2D; got ndim={ndim}"
_KRON_EMPTY_ERROR = "ops must contain at least one operator"
_KRON_INCOMPATIBLE_ERROR = "All operators must be square; got shapes: {shapes}"
_OPERATOR_SCALE_ERROR = "scale must be a finite float; got {scale}"
_UNKNOWN_SCHEME_ERROR = "Unknown scheme: {scheme}"
_BASE_BUILDER_ERROR = (
    "base_builder must return a dense Array-API array or 2D SciPy sparse operator; "
    "got {typ}"
)
_TRACED_SPARSE_ERROR = (
    "SciPy sparse operators need a concrete step size; use a dense base operator "
    "inside a transformed solve"
)
_SPARSE_ECOSYSTEM_ERROR = (
    "Sparse operators from the '{ecosystem_id}' ecosystem require a compatible "
    "state array; use dense operators for cross-backend fallback."
)


# =============================================================================
# Core linear operators: Laplacian + Crank-Nicolson + Predictor-Corrector
# =============================================================================


def _cell_spacings(
    n: int,
    dx: float | None,
    *,
    grid: ArrayLike | None,
    operator: str,
) -> NDArray[np.float64]:
    """Return the validated ``n - 1`` center spacings of a static 1D geometry.

    Raises:
        ValueError: If neither or both geometries are given, or one is invalid.
    """
    if grid is None:
        if dx is None or not np.isfinite(dx) or dx <= 0.0:
            msg = f"{operator} dx must be finite and positive; got {dx}."
            raise ValueError(msg)
        return np.full(n - 1, dx, dtype=np.float64)
    if dx is not None:
        msg = f"{operator} accepts either dx or grid, not both."
        raise ValueError(msg)
    coordinates = np.asarray(grid, dtype=np.float64)
    if coordinates.shape != (n,):
        msg = f"{operator} grid must have shape {(n,)}; got {coordinates.shape}."
        raise ValueError(msg)
    if not np.isfinite(coordinates).all():
        msg = f"{operator} grid coordinates must be finite."
        raise ValueError(msg)
    spacings = np.diff(coordinates)
    if not np.all(spacings > 0.0):
        msg = f"{operator} grid coordinates must be strictly increasing."
        raise ValueError(msg)
    return spacings


def _require_uniform_periodic(
    spacings: NDArray[np.float64],
    *,
    grid: ArrayLike | None,
    operator: str,
) -> None:
    """Reject periodic geometry whose wrap spacing is undetermined.

    Raises:
        ValueError: If the center spacings are not uniform.
    """
    # Differencing rounds in proportion to coordinate magnitude, not spacing. The
    # allowance also covers coordinates stored to 12 decimals or digits, but
    # never exceeds a millionth of the spacing it is compared with.
    magnitude = 0.0 if grid is None else float(np.max(np.abs(np.asarray(grid))))
    rounding = min(1e-12 * max(1.0, magnitude), 1e-6 * abs(float(spacings[0])))
    if not np.allclose(spacings, spacings[0], rtol=1e-10, atol=rounding):
        msg = (
            f"periodic {operator} on a non-uniform grid requires an explicit "
            "wrap spacing, which grid coordinates do not define."
        )
        raise ValueError(msg)


def build_advection_matrix(  # noqa: PLR0913, PLR0914
    n: int,
    dx: float | None,
    velocity: float | Array,
    *,
    grid: ArrayLike | None = None,
    bc: str = "absorbing",
    reference: Array | None = None,
) -> Array:
    """Build a dense first-order upwind finite-volume operator.

    The returned matrix ``A`` acts on a column state as ``dy = A @ y``.
    Positive velocity transports values toward increasing coordinate indices;
    negative velocity transports toward decreasing indices. The velocity may be
    an Array-API scalar, so its value stays dynamic under transformations such
    as JAX ``jit`` and ``grad``.

    Supply either a uniform cell width with ``dx`` or strictly increasing
    cell-center coordinates with ``grid``. On a non-uniform grid, each cell's
    flux difference is divided by its Voronoi-cell width ``w``: half the sum of
    the two adjacent spacings for interior cells, and the one adjacent spacing
    for the first and last cells, whose outer faces are inferred one
    half-spacing beyond their centers. These are the widths used by
    :func:`build_diffusion_matrix`.

    ``y`` holds cell-average densities per unit coordinate, so ``sum(w * y)``
    is the transported total. It is conserved for ``reflecting`` and
    ``periodic`` boundaries, and changes only by the downstream outflow for
    ``absorbing``. Values that are already per-cell amounts must be divided by
    ``w`` first.

    Boundary modes are:

    - ``absorbing``: zero inflow at the upstream boundary and free outflow at
      the downstream boundary;
    - ``reflecting``: zero flux through the downstream boundary;
    - ``periodic``: downstream outflow wraps to the upstream boundary. A grid
      passed explicitly must be uniform because its coordinates do not
      determine wrap spacing.

    The namespace comes from ``reference`` when provided, then from ``velocity``;
    plain numeric velocities use NumPy. Grid geometry and the boundary mode are
    static structural inputs.

    Args:
        n: Number of finite-volume cells.
        dx: Positive uniform cell width, or ``None`` when ``grid`` is supplied.
        velocity: Signed scalar transport velocity.
        grid: Optional strictly increasing cell-center coordinates of shape
            ``(n,)``. Exactly one of ``dx`` and ``grid`` must be supplied.
        bc: Boundary mode: ``"absorbing"``, ``"reflecting"``, or ``"periodic"``.
        reference: Optional array whose namespace and floating dtype control the
            result.

    Returns:
        Dense ``(n, n)`` operator in the selected Array-API namespace.

    Raises:
        ValueError: If the grid, velocity shape/value, or boundary mode is
            invalid.

    Examples:
        Unit-velocity aging on a grid that coarsens with age. The no-outflow
        operator conserves the width-weighted total.

        >>> import numpy as np
        >>> ages = np.asarray([0.0, 1.0, 3.0])
        >>> aging = build_advection_matrix(3, None, 1.0, grid=ages, bc="reflecting")
        >>> widths = np.asarray([1.0, 1.5, 2.0])
        >>> bool(np.allclose(widths @ aging, 0.0))
        True
    """
    if n < 2:
        msg = f"advection grid size must be at least 2; got {n}."
        raise ValueError(msg)
    spacings = _cell_spacings(n, dx, grid=grid, operator="advection")

    bc_normalized = str(bc).strip().lower()
    if bc_normalized not in {"absorbing", "reflecting", "periodic"}:
        msg = (
            f"Unknown advection bc: {bc!r}; expected absorbing, reflecting, "
            "or periodic."
        )
        raise ValueError(msg)
    if bc_normalized == "periodic":
        _require_uniform_periodic(spacings, grid=grid, operator="advection")

    namespace_source: object = reference if reference is not None else velocity
    try:
        _namespace_of(namespace_source)
    except TypeError:
        namespace_source = np.asarray(namespace_source)
    xp = _namespace_of(namespace_source)
    source_dtype = cast("Any", namespace_source).dtype
    dtype = (
        source_dtype
        if xp.isdtype(source_dtype, "real floating")
        else xp.result_type(xp.asarray(0.0).dtype, source_dtype)
    )
    velocity_array = cast("Array", xp.asarray(velocity, dtype=dtype))
    if velocity_array.shape != ():
        msg = f"advection velocity must be scalar; got shape {velocity_array.shape}."
        raise ValueError(msg)
    if isinstance(velocity_array, np.ndarray) and not np.isfinite(velocity_array).all():
        msg = "advection velocity must be finite."
        raise ValueError(msg)

    positive = -np.eye(n, dtype=np.float64)
    negative = -np.eye(n, dtype=np.float64)
    indices = np.arange(n - 1)
    positive[indices + 1, indices] = 1.0
    negative[indices, indices + 1] = 1.0

    if bc_normalized == "reflecting":
        positive[-1, -1] = 0.0
        negative[0, 0] = 0.0
    elif bc_normalized == "periodic":
        positive[0, -1] = 1.0
        negative[-1, 0] = 1.0

    positive_array = xp.asarray(positive, dtype=dtype)
    negative_array = xp.asarray(negative, dtype=dtype)
    zero = xp.asarray(0.0, dtype=dtype)
    stencil = xp.where(
        xp.greater_equal(velocity_array, zero),
        positive_array,
        negative_array,
    )
    if grid is None or bc_normalized == "periodic":
        rate = xp.divide(xp.abs(velocity_array), float(spacings[0]))
    else:
        # Row i is the flux difference of cell i, so it carries that cell's width.
        widths = np.concatenate((
            spacings[:1],
            0.5 * (spacings[:-1] + spacings[1:]),
            spacings[-1:],
        ))
        rate = xp.divide(
            xp.abs(velocity_array),
            xp.asarray(widths[:, np.newaxis], dtype=dtype),
        )
    return cast("Array", xp.multiply(stencil, rate))


def _diffusion_diagonals(
    n: int,
    dx: float | None,
    *,
    grid: ArrayLike | None,
    bc: str,
    dtype: DTypeLike = np.float64,
) -> tuple[
    NDArray[np.floating],
    NDArray[np.floating],
    NDArray[np.floating],
    float,
]:
    """Build finite-volume diffusion diagonals for static 1D geometry.

    Returns:
        Lower, main, and upper diagonals followed by a periodic corner value.

    Raises:
        ValueError: If the geometry or boundary mode is invalid.
    """
    if n < 2:
        msg = f"diffusion grid size must be at least 2; got {n}."
        raise ValueError(msg)

    bc_normalized = str(bc).strip().lower()
    if bc_normalized not in {"absorbing", "neumann", "periodic", "reflecting"}:
        msg = (
            f"Unknown diffusion bc: {bc!r}; expected absorbing, neumann, "
            "periodic, or reflecting."
        )
        raise ValueError(msg)

    spacings = _cell_spacings(n, dx, grid=grid, operator="diffusion")

    dtype_obj = np.dtype(dtype)
    lower = np.zeros(n - 1, dtype=dtype_obj)
    main = np.zeros(n, dtype=dtype_obj)
    upper = np.zeros(n - 1, dtype=dtype_obj)

    if bc_normalized == "periodic":
        _require_uniform_periodic(spacings, grid=grid, operator="diffusion")
        inverse_square = 1.0 / float(spacings[0] ** 2)
        lower.fill(inverse_square)
        main.fill(-2.0 * inverse_square)
        upper.fill(inverse_square)
        return lower, main, upper, inverse_square

    if n > 2:
        left = spacings[:-1]
        right = spacings[1:]
        widths = 0.5 * (left + right)
        lower[:-1] = 1.0 / (widths * left)
        main[1:-1] = -(1.0 / left + 1.0 / right) / widths
        upper[1:] = 1.0 / (widths * right)

    left_boundary = 1.0 / float(spacings[0] ** 2)
    right_boundary = 1.0 / float(spacings[-1] ** 2)
    upper[0] = left_boundary
    lower[-1] = right_boundary
    boundary_scale = 1.0 if bc_normalized in {"neumann", "reflecting"} else 2.0
    main[0] = -boundary_scale * left_boundary
    main[-1] = -boundary_scale * right_boundary
    return lower, main, upper, 0.0


def build_diffusion_matrix(  # noqa: PLR0913
    n: int,
    dx: float | None,
    coefficient: float | Array,
    *,
    grid: ArrayLike | None = None,
    bc: str = "neumann",
    reference: Array | None = None,
) -> Array:
    """Build a dense second-order 1D finite-volume diffusion operator.

    The returned matrix ``A`` acts on a column state as ``dy = A @ y``.
    Supply either a uniform cell width with ``dx`` or strictly increasing
    cell-center coordinates with ``grid``. On a non-uniform grid, interior
    flux differences are divided by the local Voronoi-cell width. Boundary
    faces are inferred one half-spacing beyond the first and last centers.

    The coefficient may be an Array-API scalar, so it stays dynamic under
    transformations such as JAX ``jit`` and ``grad``. Static geometry is
    assembled with NumPy and transferred once to the namespace selected by
    ``reference`` or ``coefficient``.

    Boundary modes are:

    - ``neumann`` or ``reflecting``: zero flux at both boundaries;
    - ``absorbing``: zero-valued exterior ghost cells;
    - ``periodic``: the two grid ends are adjacent. A grid passed explicitly
      must be uniform because its coordinates do not determine wrap spacing.

    Args:
        n: Number of finite-volume cells.
        dx: Positive uniform cell width, or ``None`` when ``grid`` is supplied.
        coefficient: Non-negative scalar diffusion coefficient.
        grid: Optional strictly increasing cell-center coordinates of shape
            ``(n,)``. Exactly one of ``dx`` and ``grid`` must be supplied.
        bc: Boundary mode: neumann, reflecting, absorbing, or periodic.
        reference: Optional array whose namespace and floating dtype control the
            result.

    Returns:
        Dense ``(n, n)`` operator in the selected Array-API namespace.

    Raises:
        ValueError: If the geometry, coefficient, or boundary mode is invalid.
    """
    lower, main, upper, periodic_corner = _diffusion_diagonals(
        n,
        dx,
        grid=grid,
        bc=bc,
    )

    namespace_source: object = reference if reference is not None else coefficient
    try:
        _namespace_of(namespace_source)
    except TypeError:
        namespace_source = np.asarray(namespace_source)
    xp = _namespace_of(namespace_source)
    source_dtype = cast("Any", namespace_source).dtype
    dtype = (
        source_dtype
        if xp.isdtype(source_dtype, "real floating")
        else xp.result_type(xp.asarray(0.0).dtype, source_dtype)
    )
    coefficient_array = cast("Array", xp.asarray(coefficient, dtype=dtype))
    if coefficient_array.shape != ():
        msg = (
            "diffusion coefficient must be scalar; "
            f"got shape {coefficient_array.shape}."
        )
        raise ValueError(msg)
    if isinstance(coefficient_array, np.ndarray):
        if not np.isfinite(coefficient_array).all():
            msg = "diffusion coefficient must be finite."
            raise ValueError(msg)
        if bool(coefficient_array < 0.0):
            msg = "diffusion coefficient must be non-negative."
            raise ValueError(msg)

    stencil = np.diag(main) + np.diag(lower, k=-1) + np.diag(upper, k=1)
    if periodic_corner:
        stencil[0, -1] += periodic_corner
        stencil[-1, 0] += periodic_corner

    stencil_array = xp.asarray(stencil, dtype=dtype)
    return cast("Array", xp.multiply(stencil_array, coefficient_array))


def build_laplacian_tridiag(  # noqa: PLR0913
    n: int,
    dx: float | None,
    coeff: float,
    dtype: DTypeLike = np.float64,
    bc: str = "neumann",
    *,
    grid: ArrayLike | None = None,
) -> csr_matrix:
    """Build a sparse 1D finite-volume Laplacian.

    The resulting operator corresponds to ``coeff * Δ_h``. Supply either a
    uniform cell width with ``dx`` or strictly increasing cell-center
    coordinates with ``grid``. No time-step scaling is applied here.

    Args:
        n: Number of finite-volume cells.
        dx: Positive uniform cell width, or ``None`` when ``grid`` is supplied.
        coeff: Physical diffusion coefficient D (units length^2 / time).
        dtype: Floating dtype (e.g. np.float64).
        bc: Boundary condition; either ``"neumann"`` or ``"absorbing"``.
        grid: Optional strictly increasing cell-center coordinates of shape
            ``(n,)``. Exactly one of ``dx`` and ``grid`` must be supplied.

    Returns:
        Sparse CSR matrix representing the Laplacian operator.

    Raises:
        ValueError: If the geometry or boundary condition is invalid.
    """
    bc_normalized = str(bc).strip().lower()
    if bc_normalized not in {"neumann", "absorbing"}:
        msg = _UNKNOWN_BC_ERROR.format(bc=bc)
        raise ValueError(msg)

    dtype_obj = cast("np.dtype[np.floating[Any]]", np.dtype(dtype))
    lower, main, upper, _periodic_corner = _diffusion_diagonals(
        n,
        dx,
        grid=grid,
        bc=bc_normalized,
        dtype=dtype_obj,
    )
    laplacian = diags(
        [lower.tolist(), main.tolist(), upper.tolist()],
        [-1, 0, 1],
        shape=(n, n),
        dtype=dtype_obj,
    )
    # scipy-stubs does not type a Python-float scalar multiplication here.
    return cast("csr_matrix", (cast("Any", laplacian) * coeff).tocsr())


def _build_crank_nicolson_sparse(
    geom: GridGeometry,
    cfg: DiffusionConfig,
    dt: float,
) -> tuple[csr_matrix, csr_matrix]:
    """
    Build sparse Crank-Nicolson operator matrices (L, R).

    Args:
        geom: Grid geometry.
        cfg: Diffusion configuration.
        dt: Time step.

    Returns:
        Tuple of (L, R) operators for Crank-Nicolson scheme.
    """
    n = geom.n
    dx = geom.dx
    coeff = cfg.coeff
    dtype_obj = cast("np.dtype[np.floating[Any]]", np.dtype(cfg.dtype))
    bc = cfg.bc

    laplacian = build_laplacian_tridiag(
        n=n,
        dx=dx,
        coeff=coeff,
        dtype=dtype_obj,
        bc=bc,
    )

    time_scaled_op = laplacian * dt
    identity_mat = identity(n, dtype=dtype_obj, format="csr")
    left_op = identity_mat - 0.5 * time_scaled_op
    right_op = identity_mat + 0.5 * time_scaled_op

    if bc == "absorbing":
        for mat in (left_op, right_op):
            mat[0, :] = 0.0
            mat[0, 0] = 1.0
            mat[-1, :] = 0.0
            mat[-1, -1] = 1.0

    return left_op.tocsr(), right_op.tocsr()


def _build_crank_nicolson_dense(
    geom: GridGeometry,
    cfg: DiffusionConfig,
    dt: float,
) -> tuple[DenseOperator, DenseOperator]:
    """
    Build dense Crank-Nicolson operator matrices (L, R).

    Args:
        geom: Grid geometry.
        cfg: Diffusion configuration.
        dt: Time step.

    Returns:
        Tuple of (L, R) operators for Crank-Nicolson scheme.
    """
    n = geom.n
    dx = geom.dx
    coeff = cfg.coeff
    dtype_obj = np.dtype(cfg.dtype)
    bc = cfg.bc

    laplacian = build_laplacian_tridiag(
        n=n,
        dx=dx,
        coeff=coeff,
        dtype=dtype_obj,
        bc=bc,
    ).toarray()

    time_scaled_op = dt * laplacian
    identity_mat = np.eye(n, dtype=dtype_obj)
    left_op = identity_mat - 0.5 * time_scaled_op
    right_op = identity_mat + 0.5 * time_scaled_op

    if bc == "absorbing":
        for mat in (left_op, right_op):
            mat[0, :] = 0.0
            mat[0, 0] = 1.0
            mat[-1, :] = 0.0
            mat[-1, -1] = 1.0

    return cast("DenseOperator", left_op), cast("DenseOperator", right_op)


def build_crank_nicolson_operator(
    geom: GridGeometry,
    cfg: DiffusionConfig,
    dt: float,
) -> tuple[Operator, Operator]:
    """
    Build Crank-Nicolson operators with dense/sparse autodispatch.

    Args:
        geom: Grid geometry.
        cfg: Diffusion configuration.
        dt: Time step.

    Returns:
        Tuple of (L, R) operators for Crank-Nicolson scheme.
    """
    if geom.n < _DISPATCH_THRESHOLD:
        return _build_crank_nicolson_dense(geom, cfg, dt)
    return _build_crank_nicolson_sparse(geom, cfg, dt)


def _build_predictor_corrector_dense(
    base_matrix: DenseOperator,
) -> tuple[DenseOperator, DenseOperator, DenseOperator]:
    """
    Build predictor-corrector matrices for a dense base matrix.

    Args:
        base_matrix: Base linear operator A.

    Returns:
        Tuple of (predictor, L, R) operators for predictor-corrector scheme.
    """
    n = base_matrix.shape[0]
    identity_mat = np.eye(n, dtype=base_matrix.dtype)
    predictor: DenseOperator = identity_mat
    left_op: DenseOperator = identity_mat - 0.5 * base_matrix
    right_op: DenseOperator = identity_mat + 0.5 * base_matrix
    return predictor, left_op, right_op


def _build_predictor_corrector_sparse(
    base_matrix: csr_matrix,
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:
    """
    Build predictor-corrector matrices for a sparse base matrix.

    Args:
        base_matrix: Base linear operator A.

    Returns:
        Tuple of (predictor, L, R) operators for predictor-corrector scheme.
    """
    n = base_matrix.shape[0]
    identity_mat = identity(n, format="csr", dtype=base_matrix.dtype)
    predictor = identity_mat
    left_op = identity_mat - 0.5 * base_matrix
    right_op = identity_mat + 0.5 * base_matrix
    return (
        predictor.tocsr(),
        left_op.tocsr(),
        right_op.tocsr(),
    )


def build_predictor_corrector(
    base_matrix: DenseOperator | SparseOperator,
) -> tuple[Operator, Operator, Operator]:
    """
    Build predictor-corrector matrices with dense/sparse autodispatch.

    Args:
        base_matrix: Base linear operator A.

    Returns:
        Tuple of (predictor, L, R) operators for predictor-corrector scheme.
    """
    _validate_square_operator(base_matrix)
    if issparse(base_matrix):
        base_matrix = csr_matrix(base_matrix)
    n = base_matrix.shape[0]
    if issparse(base_matrix) and n >= _DISPATCH_THRESHOLD:
        return _build_predictor_corrector_sparse(base_matrix)

    if issparse(base_matrix):
        dense_base = np.asarray(base_matrix.toarray())
    else:
        dense_base = np.asarray(base_matrix)

    return _build_predictor_corrector_dense(cast("DenseOperator", dense_base))


# =============================================================================
# IMEX stage operator builders (TR-BDF2 support)
# =============================================================================


def build_identity_operator(
    n: int,
    *,
    dtype: DTypeLike = np.float64,
    prefer_sparse: bool | None = None,
) -> Operator:
    """
    Build an identity operator with dense/sparse autodispatch.

    Args:
        n: Size of the identity operator (n x n).
        dtype: Floating dtype (e.g. np.float64).
        prefer_sparse: If True, always return a sparse operator; if False,
            always return a dense operator; if None, autodispatch based on n.

    Returns:
        Identity operator of shape (n, n) as either a dense ndarray or CSR matrix.
    """
    dtype_obj = np.dtype(dtype)

    if prefer_sparse is True:
        return identity(n, format="csr", dtype=dtype_obj)

    if prefer_sparse is False:
        return cast("DenseOperator", np.eye(n, dtype=dtype_obj))

    # Autodispatch
    if n >= _DISPATCH_THRESHOLD:
        return identity(n, format="csr", dtype=dtype_obj)

    return cast("DenseOperator", np.eye(n, dtype=dtype_obj))


def build_implicit_euler_operators(
    base_op: Operator,
    dt_scale: float,
) -> tuple[Operator, Operator]:
    """Build implicit Euler operators for a time-scaled linear operator.

    Args:
        base_op: Base linear operator A.
        dt_scale: Time-step scaling factor (dt * scale).

    Returns:
        Tuple of (L, R) operators for implicit Euler scheme.

    Raises:
        ValueError: If dt_scale is not finite.
    """
    if not np.isfinite(dt_scale):
        raise ValueError(_OPERATOR_SCALE_ERROR.format(scale=dt_scale))

    n = _validate_square_operator(base_op)[0]

    if issparse(base_op):
        base_csr = csr_matrix(base_op)
        identity_csr = identity(n, format="csr", dtype=base_csr.dtype)
        left_csr = (identity_csr - (dt_scale * base_csr)).tocsr()
        right_csr = identity_csr.tocsr()
        return left_csr, right_csr

    base_arr = np.asarray(base_op)
    identity_arr = np.eye(n, dtype=base_arr.dtype)
    left_arr: DenseOperator = identity_arr - (dt_scale * base_arr)
    right_arr: DenseOperator = identity_arr
    return left_arr, right_arr


def build_trapezoidal_operators(
    base_op: Operator,
    dt_scale: float,
) -> tuple[Operator, Operator]:
    """Build trapezoidal operators for a time-scaled linear operator.

    Args:
        base_op: Base linear operator A.
        dt_scale: Time-step scaling factor (dt * scale).

    Returns:
        Tuple of (L, R) operators for trapezoidal scheme.

    Raises:
        ValueError: If dt_scale is not finite.
    """
    if not np.isfinite(dt_scale):
        raise ValueError(_OPERATOR_SCALE_ERROR.format(scale=dt_scale))

    n = _validate_square_operator(base_op)[0]
    half = 0.5 * dt_scale

    if issparse(base_op):
        base_csr = csr_matrix(base_op)
        identity_mat = identity(n, format="csr", dtype=base_csr.dtype)
        left_csr = (identity_mat - (half * base_csr)).tocsr()
        right_csr = (identity_mat + (half * base_csr)).tocsr()
        return left_csr, right_csr

    base_arr = np.asarray(base_op)
    identity_arr = np.eye(n, dtype=base_arr.dtype)
    left_arr: DenseOperator = identity_arr - (half * base_arr)
    right_arr: DenseOperator = identity_arr + (half * base_arr)
    return left_arr, right_arr


def _ensure_operator_type(op: object) -> Operator:
    if issparse(op):
        if cast("Any", op).ndim != 2:
            msg = "sparse operators must be two-dimensional"
            raise ValueError(msg)
        # Bridge issparse narrowing across supported SciPy stub versions.
        normalized: csr_matrix = csr_matrix(cast("Any", op))
        return normalized
    if isinstance(op, np.generic):
        raise TypeError(_BASE_BUILDER_ERROR.format(typ=type(op)))
    if not isinstance(op, np.ndarray):
        try:
            _namespace_of(op)
        except TypeError as error:
            raise TypeError(_BASE_BUILDER_ERROR.format(typ=type(op))) from error
    return cast("DenseOperator", op)


def _is_host_real(value: object) -> bool:
    return isinstance(value, (Real, np.ndarray))


def _build_stage_operators(
    operator: Operator, dt: float, scale: float, *, trapezoidal: bool
) -> tuple[Operator, Operator]:
    """Build one stage's ``(L, R)`` in the namespace of its inputs.

    NumPy and SciPy operators with a host step size use the public builders, and
    a SciPy operator reads the value of any concrete step size. Otherwise the
    step size or operator may be traced, so nothing is converted to a host value.

    Returns:
        Left and right stage operators.

    Raises:
        TypeError: If a SciPy sparse operator meets a traced step size.
        ValueError: If a host step size is not finite.
    """
    if issparse(operator):
        try:
            dt, scale = float(dt), float(scale)
        except (TypeError, RuntimeError) as error:
            raise TypeError(_TRACED_SPARSE_ERROR) from error
    host_step = _is_host_real(dt) and _is_host_real(scale)
    if host_step:
        dt_scale = float(dt) * float(scale)
        if issparse(operator) or isinstance(operator, np.ndarray):
            build = (
                build_trapezoidal_operators
                if trapezoidal
                else build_implicit_euler_operators
            )
            return build(operator, dt_scale)
        if not np.isfinite(dt_scale):
            raise ValueError(_OPERATOR_SCALE_ERROR.format(scale=dt_scale))
        factor: Any = dt_scale
        xp = _namespace_of(operator)
        base: Any = operator
    else:
        factor = dt * scale
        xp = _namespace_of(factor)
        base = operator
        if isinstance(operator, np.ndarray):
            base = xp.asarray(operator, dtype=factor.dtype, device=device(factor))
    identity_op = xp.eye(base.shape[0], dtype=base.dtype, device=device(base))
    scaled = xp.multiply(base, 0.5 * factor if trapezoidal else factor)
    right = xp.add(identity_op, scaled) if trapezoidal else identity_op
    return (
        cast("DenseOperator", xp.subtract(identity_op, scaled)),
        cast("DenseOperator", right),
    )


def make_stage_operator_factory(
    base_builder: BaseOperatorBuilder,
    *,
    scheme: str = "implicit-euler",
) -> StageOperatorFactory:
    """
    Create a stage operator factory supporting time/state dependent base ops.

    Args:
        base_builder: Function that builds a base operator given stage context:
            a SciPy sparse matrix, or a dense array in any supported namespace.
            Dense operators and step sizes may be traced by JAX.
        scheme: Implicit scheme; either "implicit-euler" or "trapezoidal".

    Returns:
        A StageOperatorFactory that builds (L, R) operators for the given scheme.

    Raises:
        ValueError: If an unknown scheme is provided.
    """
    scheme_norm = str(scheme).strip().lower()

    if scheme_norm not in {"implicit-euler", "trapezoidal"}:
        raise ValueError(_UNKNOWN_SCHEME_ERROR.format(scheme=scheme))

    def _factory(
        dt: float, scale: float, ctx: StageOperatorContext
    ) -> tuple[Operator, Operator]:
        operator = _ensure_operator_type(base_builder(ctx))
        if issparse(operator) and not isinstance(ctx.y, np.ndarray):
            msg = "SciPy sparse operators require NumPy states"
            raise TypeError(msg)
        return _build_stage_operators(
            operator,
            dt,
            scale,
            trapezoidal=scheme_norm == "trapezoidal",
        )

    return _factory


def make_constant_base_builder(operator: Operator) -> BaseOperatorBuilder:
    """
    Convenience: wrap a constant operator as a BaseOperatorBuilder.

    Args:
        operator: Constant operator to wrap.

    Returns:
        A BaseOperatorBuilder that always returns the given operator.
    """
    operator_0 = _ensure_operator_type(operator)

    def _builder(ctx: StageOperatorContext) -> Operator:  # noqa: ARG001
        return operator_0

    return _builder


# =============================================================================
# Kronecker composition utilities (optional, but public)
# =============================================================================


def kron_prod(a: Operator, b: Operator) -> Operator:
    """
    Compute the Kronecker product of two operators.

    Args:
        a: First operator.
        b: Second operator.

    Returns:
        The Kronecker product operator.

    Raises:
        ValueError: If an input operator is not two-dimensional.
    """
    if len(a.shape) != 2 or len(b.shape) != 2:
        msg = "Kronecker operators must be two-dimensional"
        raise ValueError(msg)
    if issparse(a) or issparse(b):
        a_csr = csr_matrix(a) if issparse(a) else csr_matrix(np.asarray(a))
        b_csr = csr_matrix(b) if issparse(b) else csr_matrix(np.asarray(b))
        return kron(
            a_csr,
            b_csr,
            format="csr",
        )
    return cast("DenseOperator", np.kron(np.asarray(a), np.asarray(b)))


def kron_sum(ops: list[Operator]) -> Operator:
    """
    Compute a Kronecker sum of square operators.

    Args:
        ops: List of 2D square operators.

    Returns:
        The Kronecker sum operator.

    Raises:
        ValueError: If ops is empty or if operators are not square or
            have incompatible shapes.
    """
    if not ops:
        raise ValueError(_KRON_EMPTY_ERROR)

    shapes = [
        tuple(np.asarray(op).shape) if not issparse(op) else op.shape for op in ops
    ]

    if any(len(s) != 2 or s[0] != s[1] for s in shapes):
        raise ValueError(_KRON_INCOMPATIBLE_ERROR.format(shapes=shapes))

    any_sparse = any(issparse(op) for op in ops)
    sizes = [s[0] for s in shapes]
    dtype_obj = np.result_type(*[
        (op.dtype if issparse(op) else np.asarray(op).dtype) for op in ops
    ])

    def _eye(n: int) -> Operator:
        if any_sparse:
            return identity(n, format="csr", dtype=dtype_obj)
        return cast("DenseOperator", np.eye(n, dtype=dtype_obj))

    total: Operator | None = None
    n_ops = len(ops)

    for i, op_i in enumerate(ops):
        term: Operator = op_i
        for j in range(i - 1, -1, -1):
            term = kron_prod(_eye(sizes[j]), term)
        for j in range(i + 1, n_ops):
            term = kron_prod(term, _eye(sizes[j]))
        total = term if total is None else cast("Operator", total + term)

    if total is None:
        raise ValueError(_KRON_EMPTY_ERROR)
    return csr_matrix(total) if issparse(total) else total


# =============================================================================
# Implicit solvers: factorized (cached) & backend-neutral wrappers
# =============================================================================


def clear_implicit_solver_cache() -> None:
    """Clear the internal implicit solver cache."""
    _IMPLICIT_SOLVER_CACHE.clear()


def _clear_adapter_cache(ecosystem_id: str) -> None:
    for key in list(_IMPLICIT_SOLVER_CACHE):
        if key[0] == ecosystem_id:
            del _IMPLICIT_SOLVER_CACHE[key]


def register_sparse_adapter(adapter: SparseAdapter, *, replace: bool = False) -> None:
    """Register an operator adapter in the existing sparse dispatch registry.

    Replacement clears that ecosystem's cached factors. Predicates must be
    pure; overlapping pair matches are rejected when dispatching a solve.

    Raises:
        ValueError: If an identifier already exists without explicit replacement.
    """
    if adapter.ecosystem_id in _SPARSE_ADAPTERS and not replace:
        msg = f"adapter {adapter.ecosystem_id!r} is already registered"
        raise ValueError(msg)
    _clear_adapter_cache(adapter.ecosystem_id)
    _SPARSE_ADAPTERS[adapter.ecosystem_id] = adapter


def unregister_sparse_adapter(ecosystem_id: str) -> None:
    """Remove an adapter and release all of its cached factors.

    Raises:
        KeyError: If the adapter is not registered.
    """  # noqa: DOC502 - dictionary removal raises KeyError
    del _SPARSE_ADAPTERS[ecosystem_id]
    _clear_adapter_cache(ecosystem_id)


def _is_registered_operator(op: object) -> bool:
    return any(
        adapter.issparse(op)
        or (adapter.accepts_right is not None and adapter.accepts_right(op))
        for adapter in _SPARSE_ADAPTERS.values()
    )


def _operator_meta(
    left_op: object,
    right_op: object,
    *,
    sparse: bool,
) -> _SolverMeta:
    """
    Compute a metadata tuple used to validate cache hits.

    Args:
        left_op: Left operator L in the equation L @ y = R @ x.
        right_op: Right operator R in the equation L @ y = R @ x.
        sparse: Whether the selected implementation is sparse.

    Returns:
        A metadata tuple describing the operators.
    """
    left = cast("Any", left_op)
    right = cast("Any", right_op)
    return (
        cast("tuple[int, int]", left.shape),
        cast("tuple[int, int]", right.shape),
        str(left.dtype),
        str(right.dtype),
        sparse,
    )


def _validate_square_operator(op: object) -> tuple[int, int]:
    shape = cast("tuple[int, int]", cast("Any", op).shape)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(_OPERATORS_SQUARE_ERROR.format(shape=shape))
    return shape


def _validate_solve_dimensions(
    left_op: object,
    right_op: object,
    x: Array,
) -> None:
    l_shape = _validate_square_operator(left_op)
    r_shape = _validate_square_operator(right_op)
    if l_shape != r_shape:
        raise ValueError(_OPERATORS_SQUARE_ERROR.format(shape=(l_shape, r_shape)))

    ndim = len(x.shape)
    if ndim not in {1, 2}:
        raise ValueError(_X_NDIM_ERROR.format(ndim=ndim))

    n = l_shape[0]
    if x.shape[0] != n:
        raise ValueError(_OPERATORS_DIM_ERROR.format(shape=l_shape, x_shape=x.shape))


def _as_linear_operator(op: Operator) -> LinearOperator:
    """
    Convert an operator to a SciPy LinearOperator.

    Args:
        op: 2D operator (dense ndarray or csr_matrix).

    Returns:
        A SciPy LinearOperator wrapping the input operator.
    """
    if issparse(op):
        op_csr = op

        def sparse_matvec(v: NDArray[np.floating]) -> NDArray[np.floating]:
            return cast("NDArray[np.floating]", op_csr @ v)

        def sparse_matmat(m: NDArray[np.floating]) -> NDArray[np.floating]:
            return cast("NDArray[np.floating]", op_csr @ m)

        return LinearOperator(
            shape=op_csr.shape,
            dtype=op_csr.dtype,
            matvec=sparse_matvec,
            matmat=sparse_matmat,
        )

    op_arr = np.asarray(op)

    def dense_matvec(v: NDArray[np.floating]) -> NDArray[np.floating]:
        return cast("NDArray[np.floating]", op_arr @ v)

    def dense_matmat(m: NDArray[np.floating]) -> NDArray[np.floating]:
        return cast("NDArray[np.floating]", op_arr @ m)

    return LinearOperator(
        shape=op_arr.shape, dtype=op_arr.dtype, matvec=dense_matvec, matmat=dense_matmat
    )


def _scipy_factorize(left_op: object) -> Any:  # noqa: ANN401
    """Factorize a SciPy sparse left operator.

    Returns:
        Callable factorized solver.
    """
    return sparse_factorized(cast("csr_matrix", left_op).tocsc())


def _scipy_sparse_solve(factorization: Any, right_op: object, x: Array) -> Array:  # noqa: ANN401
    """Apply a cached SciPy sparse factorization.

    Returns:
        Solved NumPy array.

    Raises:
        TypeError: If the state array is not NumPy-backed.
    """
    if not isinstance(x, np.ndarray):
        raise TypeError(_SPARSE_ECOSYSTEM_ERROR.format(ecosystem_id="scipy"))

    right_csr = cast("csr_matrix", right_op)
    rhs = right_csr @ x
    if rhs.ndim == 1:
        return np.asarray(factorization(rhs), dtype=x.dtype)

    n, k = rhs.shape
    out = np.empty((n, k), dtype=x.dtype)
    for column in range(k):
        out[:, column] = np.asarray(factorization(rhs[:, column]), dtype=x.dtype)
    return out


def _adapter_cache_key(left_op: object, right_op: object) -> tuple[int, int]:
    """Return the historical identity-based implicit-solver cache key."""
    return id(left_op), id(right_op)


def _make_cupy_sparse_adapter() -> SparseAdapter | None:
    """Build the optional CuPy adapter without importing CuPy eagerly.

    Returns:
        CuPy adapter when CuPy is installed, otherwise ``None``.
    """
    try:
        cupy = import_module("cupy")
        cupy_sparse = import_module("cupyx.scipy.sparse")
        cupy_sparse_linalg = import_module("cupyx.scipy.sparse.linalg")
    except ImportError:
        return None

    def factorize(left_op: object) -> Any:  # noqa: ANN401
        return cupy_sparse_linalg.factorized(cast("Any", left_op).tocsc())

    def solve(factorization: Any, right_op: object, x: Array) -> Array:  # noqa: ANN401
        if not isinstance(x, cupy.ndarray):
            raise TypeError(_SPARSE_ECOSYSTEM_ERROR.format(ecosystem_id="cupy"))

        rhs = cast("Any", right_op) @ x
        if rhs.ndim == 1:
            return cast("Array", factorization(rhs))
        columns = tuple(factorization(rhs[:, index]) for index in range(rhs.shape[1]))
        return cast("Array", cupy.stack(columns, axis=1))

    return SparseAdapter(
        ecosystem_id="cupy",
        issparse=cast("Callable[[object], bool]", cupy_sparse.issparse),
        factorize=factorize,
        solve=solve,
        cache_key=_adapter_cache_key,
    )


def _register_builtin_sparse_adapters() -> None:
    """Register sparse ecosystems available in the current environment."""
    _SPARSE_ADAPTERS["scipy"] = SparseAdapter(
        ecosystem_id="scipy",
        issparse=issparse,
        factorize=_scipy_factorize,
        solve=_scipy_sparse_solve,
        cache_key=_adapter_cache_key,
    )
    cupy_adapter = _make_cupy_sparse_adapter()
    if cupy_adapter is not None:
        _SPARSE_ADAPTERS[cupy_adapter.ecosystem_id] = cupy_adapter


def _find_sparse_adapter(
    left_op: object,
    right_op: object,
) -> SparseAdapter | None:
    """Return a unique adapter recognizing the left/right pair.

    Raises:
        ValueError: If multiple adapters match the same solve.
    """
    matches = [
        adapter
        for adapter in _SPARSE_ADAPTERS.values()
        if adapter.issparse(left_op)
        and (adapter.accepts_right or adapter.issparse)(right_op)
    ]
    if len(matches) > 1:
        msg = f"ambiguous operator adapters: {[a.ecosystem_id for a in matches]}"
        raise ValueError(msg)
    return matches[0] if matches else None


def _dense_operator_array(op: object, *, xp: Any, dtype: object) -> Array:  # noqa: ANN401
    """Convert a dense operator into the input array's namespace.

    Returns:
        Dense operator array.

    Raises:
        TypeError: If an action/registered operator would be densified.
    """
    if issparse(op) and xp is not _namespace_of(np.empty(0)):
        msg = "SciPy sparse operators require NumPy states"
        raise TypeError(msg)
    if isinstance(op, ActionOperator) or (
        not isinstance(op, (np.ndarray, csr_matrix, csc_matrix, csr_array, csc_array))
        and _is_registered_operator(op)
    ):
        msg = "registered/action operators require an explicitly supported solve pair"
        raise TypeError(msg)
    toarray = getattr(op, "toarray", None)
    value = toarray() if callable(toarray) else op
    return cast("Array", xp.asarray(value, dtype=dtype))


def _sparse_implicit_solve(
    adapter: SparseAdapter,
    left_op: object,
    right_op: object,
    x: Array,
) -> Array:
    """Solve with a registered adapter and its factorization cache.

    Returns:
        Solution in the sparse adapter's array ecosystem.

    Raises:
        TypeError: If the checked eager callback changes namespace, dtype or shape.
    """
    if adapter.linear_solver is not None:
        if not isinstance(x, np.ndarray):
            msg = "registered checked linear solves require eager NumPy inputs"
            raise TypeError(msg)
        rhs = cast("Any", right_op) @ x
        if (
            not isinstance(rhs, np.ndarray)
            or rhs.dtype != x.dtype
            or rhs.shape != x.shape
        ):
            msg = "right operator must preserve input shape and NumPy dtype"
            raise TypeError(msg)
        request = LinearSolveRequest(
            cast("Any", left_op),
            rhs,
            adapter.solve_options,
            adapter.preconditioner,
            adapter.context,
        )
        return require_linear_converged(solve_linear(request, adapter.linear_solver))

    assert adapter.cache_key is not None  # noqa: S101 - validated adapter route
    assert adapter.factorize is not None  # noqa: S101
    assert adapter.solve is not None  # noqa: S101
    left_id, right_id = adapter.cache_key(left_op, right_op)
    key = (adapter.ecosystem_id, left_id, right_id)
    meta = _operator_meta(left_op, right_op, sparse=True)
    cached = _IMPLICIT_SOLVER_CACHE.get(key)
    if (
        cached is None
        or cached[0] != meta
        or cached[1] is not left_op
        or cached[2] is not right_op
    ):
        factorization = adapter.factorize(left_op)
        _IMPLICIT_SOLVER_CACHE[key] = (
            meta,
            left_op,
            right_op,
            factorization,
        )
    else:
        factorization = cached[3]
    return adapter.solve(factorization, right_op, x)


_register_builtin_sparse_adapters()


def implicit_solve(
    left_op: object,
    right_op: object,
    x: Array,
) -> Array:
    """
    Perform an implicit solve with dense fallback and cached sparse dispatch.

    Args:
        left_op: Left operator L in the equation L @ y = R @ x.
        right_op: Right operator R in the equation L @ y = R @ x.
        x: 1D or 2D array representing the input vector(s).

    Returns:
        A 1D or 2D array containing the solution vector(s) y.
    """
    _validate_solve_dimensions(left_op, right_op, x)

    adapter = _find_sparse_adapter(left_op, right_op)
    if adapter is not None:
        return _sparse_implicit_solve(adapter, left_op, right_op, x)

    xp = _namespace_of(x)
    left_dense = _dense_operator_array(left_op, xp=xp, dtype=x.dtype)
    right_dense = _dense_operator_array(right_op, xp=xp, dtype=x.dtype)
    rhs = cast("Array", xp.matmul(right_dense, x))
    return cast("Array", xp.linalg.solve(left_dense, rhs))


# =============================================================================
# Grouped operations: sum, count, masked sum
# =============================================================================


def _matrix_grouped_sum_sparse(
    group_matrix: SparseOperator,
    values: NDArray[np.floating],
) -> NDArray[np.floating]:
    return np.asarray(group_matrix @ values)


def _matrix_grouped_sum_dense(
    group_matrix: DenseOperator,
    values: NDArray[np.floating],
) -> NDArray[np.floating]:
    return np.asarray(group_matrix @ values)


def matrix_grouped_sum(
    group_matrix: SparseOperator | DenseOperator,
    values: NDArray[np.floating],
) -> NDArray[np.floating]:
    """
    Perform grouped sum using a group matrix.

    Args:
        group_matrix: 2D SciPy sparse or dense NumPy group matrix.
        values: 1D array of values to be summed.

    Returns:
        A 1D array containing the grouped sums.
    """
    n_groups = group_matrix.shape[0]
    if issparse(group_matrix) and n_groups >= _DISPATCH_THRESHOLD:
        return _matrix_grouped_sum_sparse(group_matrix, values)
    if issparse(group_matrix):
        dense_matrix = np.asarray(group_matrix.toarray())
    else:
        dense_matrix = np.asarray(group_matrix)
    return _matrix_grouped_sum_dense(cast("DenseOperator", dense_matrix), values)


def _matrix_grouped_count_sparse(group_matrix: SparseOperator) -> NDArray[np.floating]:
    counts = np.asarray(group_matrix.sum(axis=1)).ravel()
    return counts.astype(float)


def _matrix_grouped_count_dense(group_matrix: DenseOperator) -> NDArray[np.floating]:
    counts = np.asarray(group_matrix.sum(axis=1))
    return counts.astype(float)


def matrix_grouped_count(
    group_matrix: SparseOperator | DenseOperator,
) -> NDArray[np.floating]:
    """
    Perform grouped count using a group matrix.

    Args:
        group_matrix: 2D SciPy sparse or dense NumPy group matrix.

    Returns:
        A 1D array containing the counts for each group.
    """
    n_groups = group_matrix.shape[0]
    if issparse(group_matrix) and n_groups >= _DISPATCH_THRESHOLD:
        return _matrix_grouped_count_sparse(group_matrix)
    if issparse(group_matrix):
        dense_matrix = group_matrix.toarray()
    else:
        dense_matrix = np.asarray(group_matrix)
    return _matrix_grouped_count_dense(cast("DenseOperator", dense_matrix))


def _matrix_masked_sum_sparse(
    mask_matrix: SparseOperator,
    data: NDArray[np.floating],
) -> NDArray[np.floating]:
    return np.asarray(mask_matrix @ data)


def _matrix_masked_sum_dense(
    mask_matrix: DenseOperator,
    data: NDArray[np.floating],
) -> NDArray[np.floating]:
    return np.asarray(mask_matrix @ data)


def matrix_masked_sum(
    mask_matrix: SparseOperator | DenseOperator,
    data: NDArray[np.floating],
) -> NDArray[np.floating]:
    """
    Perform masked sum using a mask matrix and data array.

    Args:
        mask_matrix: 2D SciPy sparse or dense NumPy mask matrix.
        data: 1D or 2D data array to be masked and summed.

    Returns:
        A 1D or 2D array containing the masked sums.
    """
    n_masks = mask_matrix.shape[0]
    if issparse(mask_matrix) and n_masks >= _DISPATCH_THRESHOLD:
        return _matrix_masked_sum_sparse(mask_matrix, data)
    if issparse(mask_matrix):
        dense_matrix = np.asarray(mask_matrix.toarray())
    else:
        dense_matrix = np.asarray(mask_matrix)
    return _matrix_masked_sum_dense(dense_matrix, data)


# =============================================================================
# Fast group-ID based paths (for age groups etc.)
# =============================================================================


def grouped_count_ids(
    group_ids: NDArray[np.integer],
    n_groups: int,
) -> NDArray[np.floating]:
    """
    Perform grouped count using group IDs.

    Args:
        group_ids: 1D array of integer group IDs.
        n_groups: Total number of groups.

    Returns:
        A 1D array of length n_groups where each element contains the count of
        occurrences of the corresponding group ID.
    """
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)
    counts = np.bincount(group_ids_arr, minlength=n_groups)
    return counts.astype(float)


def grouped_sum_ids(
    values: NDArray[np.floating],
    group_ids: NDArray[np.integer],
    n_groups: int,
) -> NDArray[np.floating]:
    """
    Perform grouped sum over 1D values array using group IDs.

    Args:
        values: 1D array of values.
        group_ids: 1D array of integer group IDs.
        n_groups: Total number of groups.

    Returns:
        A 1D array of length n_groups where each element contains the sum of values
        for the corresponding group ID.
    """
    values_arr = np.asarray(values)
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)
    sums = np.bincount(group_ids_arr, weights=values_arr, minlength=n_groups)
    return sums.astype(float)


def grouped_sum_ids_2d(
    values: NDArray[np.floating],
    group_ids: NDArray[np.integer],
    n_groups: int,
) -> NDArray[np.floating]:
    """
    Perform grouped sum over 2D values array using group IDs.

    Args:
        values: 2D (N, K) array where N is num of items and K is num of features.
        group_ids: 1D array of integer group IDs of length N.
        n_groups: Total number of groups.

    Returns:
        A 2D array of shape (n_groups, K) where each row contains the sum of values
        for the corresponding group ID.

    Raises:
        ValueError: If values is not 2D or if group_ids length does not match
            the number of items in values.
    """
    values_arr = np.asarray(values)
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)

    if values_arr.ndim != 2:
        raise ValueError(_VALUES_2D_ERROR)

    n_items, n_features = values_arr.shape
    if group_ids_arr.shape[0] != n_items:
        raise ValueError(_GROUP_IDS_LENGTH_ERROR)

    out = np.zeros((n_groups, n_features), dtype=values_arr.dtype)
    for feature_idx in range(n_features):
        out[:, feature_idx] = np.bincount(
            group_ids_arr,
            weights=values_arr[:, feature_idx],
            minlength=n_groups,
        )
    return out


# =============================================================================
# Encoding helpers + smoothing
# =============================================================================


def _encode_sparse_groups(
    group_ids: NDArray[np.integer],
    n_groups: int,
    *,
    dtype: DTypeLike = np.float64,
) -> csr_matrix:
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)
    n_items = group_ids_arr.shape[0]
    row = group_ids_arr
    col = np.arange(n_items, dtype=np.int64)
    data = np.ones(n_items, dtype=np.dtype(dtype))
    return coo_matrix((data, (row, col)), shape=(n_groups, n_items)).tocsr()


def _encode_dense_groups(
    group_ids: NDArray[np.integer],
    n_groups: int,
    *,
    dtype: DTypeLike = np.float64,
) -> DenseOperator:
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)
    n_items = group_ids_arr.shape[0]
    group_matrix = np.zeros((n_groups, n_items), dtype=np.dtype(dtype))
    group_matrix[group_ids_arr, np.arange(n_items, dtype=np.int64)] = 1.0
    return cast("DenseOperator", group_matrix)


def encode_groups(
    group_ids: NDArray[np.integer],
    n_groups: int,
    *,
    prefer_sparse: bool | None = None,
    dtype: DTypeLike = np.float64,
) -> csr_matrix | DenseOperator:
    """
    Encode group IDs into a one-hot group membership matrix.

    Args:
        group_ids: 1D array of integer group IDs for each item.
        n_groups: Total number of groups.
        prefer_sparse: If True, always return a sparse matrix; if False, always
            return a dense array; if None, autodispatch based on n_groups.
        dtype: Data type for the output matrix.

    Returns:
        A (n_groups, n_items) one-hot encoded group membership matrix.
    """
    group_ids_arr = np.asarray(group_ids, dtype=np.int64)

    if prefer_sparse is True:
        return _encode_sparse_groups(group_ids_arr, n_groups, dtype=dtype)
    if prefer_sparse is False:
        return _encode_dense_groups(group_ids_arr, n_groups, dtype=dtype)

    if n_groups >= _DISPATCH_THRESHOLD:
        return _encode_sparse_groups(group_ids_arr, n_groups, dtype=dtype)
    return _encode_dense_groups(group_ids_arr, n_groups, dtype=dtype)


def smooth(
    x: NDArray[np.floating],
    alpha: float = 0.02,
    out: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """
    Apply simple smoothing along the last axis.

    Args:
        x: Input array to smooth.
        alpha: Smoothing factor between 0 and 1.
        out: Optional output array to store the result.

    Returns:
        Smoothed array with the same shape as x.
    """
    x_arr = np.asarray(x)
    smoothed = (1.0 - alpha) * x_arr + alpha * x_arr.mean(axis=-1, keepdims=True)
    if out is not None:
        np.copyto(out, smoothed)
        return out
    return cast("NDArray[np.floating]", smoothed)
