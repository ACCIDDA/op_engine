"""Two-dimensional sparse arrays obey independent CPU operator contracts."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix

from op_engine import CoreSolver, ModelCore, implicit_solve
from op_engine.core_solver import OperatorSpecs, RunConfig
from op_engine.matrix_ops import (
    build_implicit_euler_operators,
    build_predictor_corrector,
    build_trapezoidal_operators,
    kron_prod,
    kron_sum,
    make_stage_operator_factory,
    matrix_grouped_count,
    matrix_grouped_sum,
    matrix_masked_sum,
)
from op_engine.model_core import ModelCoreOptions


@pytest.mark.parametrize("kind", [csr_matrix, csc_matrix, csr_array, csc_array])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("columns", [None, 1, 3])
def test_sparse_array_solve_transpose_no_densification_numpy(
    kind: type,
    dtype: type,
    index_dtype: type,
    columns: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asymmetric operators preserve original residual, dtype and RHS dimensions."""
    dense = np.asarray([[4, 1, 0], [0, 3, -1], [2, 0, 5]], dtype=dtype)
    left = kind(dense)
    left.indices = left.indices.astype(index_dtype)
    left.indptr = left.indptr.astype(index_dtype)
    right_dense = np.asarray([[1, 2, 0], [0, 1, 1], [0, 0, 2]], dtype=dtype)
    right = kind(right_dense)
    x = np.asarray([1, -2, 3], dtype=dtype)
    if columns is not None:
        x = np.tile(x[:, None], (1, columns))
    expected = np.linalg.solve(dense, right_dense @ x)

    def refuse(*_args: object, **_kwargs: object) -> None:
        msg = "sparse solve must not materialize an operator"
        raise AssertionError(msg)

    for cls in [csr_matrix, csc_matrix, csr_array, csc_array]:
        monkeypatch.setattr(cls, "toarray", refuse)
    result = implicit_solve(left, right, x)
    assert result.shape == x.shape
    assert result.dtype == x.dtype
    np.testing.assert_allclose(result, expected, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(left @ result, right_dense @ x, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(left.T @ x, dense.T @ x, rtol=2e-6, atol=2e-6)
    assert left.indices.dtype == index_dtype
    assert left.indptr.dtype == index_dtype


@pytest.mark.parametrize("kind", [csr_array, csc_array])
@pytest.mark.parametrize(
    "builder", [build_implicit_euler_operators, build_trapezoidal_operators]
)
def test_sparse_array_builders_keep_matrix_outputs_numpy(
    kind: type, builder: object
) -> None:
    """Accepting array inputs does not migrate the public output type."""
    base = kind(np.diag([-1.0, -2.0]))
    left, right = cast("Any", builder)(base, 0.25)
    assert isinstance(left, csr_matrix)
    assert isinstance(right, csr_matrix)
    result = implicit_solve(left, right, np.ones(2))
    expected = (
        [0.8, 2 / 3] if builder is build_implicit_euler_operators else [7 / 9, 0.6]
    )
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("kind", [csr_array, csc_array])
@pytest.mark.parametrize("method", ["implicit-euler", "trapezoidal", "bdf2", "ros2"])
def test_sparse_array_jacobians_match_dense_integration_numpy(
    kind: type, method: str
) -> None:
    """Existing assembled-Jacobian drivers use the same numerical method."""
    matrix = np.asarray([[-1.0, 0.25], [0.0, -2.0]])
    trajectories = []
    for jac in (matrix, kind(matrix)):
        core = ModelCore(2, 1, np.linspace(0, 0.5, 11))
        core.set_initial_state(np.asarray([[1.0], [2.0]]))
        solver = CoreSolver(core)
        solver.run(
            lambda _t, y: matrix @ y,
            config=RunConfig(
                method=cast("Any", method), jacobian=lambda _t, _y, jac=jac: jac
            ),
        )
        trajectories.append(core.state_array.copy())
    np.testing.assert_allclose(trajectories[0], trajectories[1], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("values", [[1.0], [1.0, 2.0]])
def test_one_dimensional_sparse_array_refused_numpy(values: list[float]) -> None:
    """A sparse vector cannot silently become a square linear operator."""
    try:
        value = csr_array(values)
    except ValueError:
        # SciPy before 1.14 refuses sparse vectors at construction already.
        return
    boundaries = [
        lambda: implicit_solve(value, value, np.ones(len(values))),
        lambda: CoreSolver._as_scipy_operator(value),  # noqa: SLF001
        lambda: CoreSolver._as_scipy_matrix(value),  # noqa: SLF001
        lambda: build_predictor_corrector(value),
        lambda: build_implicit_euler_operators(value, 0.25),
        lambda: build_trapezoidal_operators(value, 0.25),
        lambda: kron_prod(value, value),
        lambda: kron_sum([value]),
    ]
    for boundary in boundaries:
        with pytest.raises(ValueError, match=r"square|two-dimensional"):
            boundary()


@pytest.mark.parametrize("kind", [csr_array, csc_array])
@pytest.mark.parametrize("rows", [2, 350])
def test_sparse_array_group_reductions_preserve_shapes_numpy(
    kind: type, rows: int
) -> None:
    """Dense and sparse dispatch both return vectors after array reductions."""
    dense = np.tile([[1.0, 0.0, 2.0]], (rows, 1))
    sparse = kind(dense)
    values = np.asarray([2.0, 3.0, 5.0])
    counts = matrix_grouped_count(sparse)
    sums = matrix_grouped_sum(sparse, values)
    masked = matrix_masked_sum(sparse, np.column_stack([values, 2 * values]))
    assert counts.shape == (rows,)
    assert sums.shape == (rows,)
    assert masked.shape == (rows, 2)
    np.testing.assert_array_equal(counts, np.full(rows, 3.0))
    np.testing.assert_array_equal(sums, np.full(rows, 12.0))
    np.testing.assert_array_equal(masked, np.tile([[12.0, 24.0]], (rows, 1)))


@pytest.mark.parametrize("kind", [csr_array, csc_array])
def test_sparse_array_kronecker_outputs_remain_matrices_numpy(kind: type) -> None:
    """Composition retains the historical CSR matrix return contract."""
    first = np.diag([2.0, 3.0])
    second = np.asarray([[1.0, 2.0], [0.0, 4.0]])
    product = kron_prod(kind(first), kind(second))
    total = kron_sum([kind(first), kind(second)])
    assert isinstance(product, csr_matrix)
    assert isinstance(total, csr_matrix)
    values = np.arange(4.0)
    np.testing.assert_allclose(product @ values, np.kron(first, second) @ values)
    expected = np.kron(first, np.eye(2)) + np.kron(np.eye(2), second)
    np.testing.assert_allclose(total @ values, expected @ values)


@pytest.mark.parametrize("kind", [csr_matrix, csc_matrix, csr_array, csc_array])
@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("route", ["direct", "jacobian", "factory"])
def test_scipy_sparse_operator_refuses_native_device_transfer(
    kind: type,
    backend: str,
    route: str,
) -> None:
    """CPU sparse input never becomes an implicit host-to-device dense operator."""
    xp = pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    state = xp.asarray([[1.0], [2.0]], dtype=xp.float32)
    matrix = kind(np.diag([-1.0, -2.0]).astype(np.float32))

    def execute() -> None:
        if route == "direct":
            implicit_solve(matrix, matrix, state)
            return
        core = ModelCore(
            2, 1, np.asarray([0.0, 0.25]), options=ModelCoreOptions(dtype=np.float32)
        )
        core.set_initial_state(state)
        config = (
            RunConfig(method="implicit-euler", jacobian=lambda _t, _y: matrix)
            if route == "jacobian"
            else RunConfig(
                method="imex-euler",
                operators=OperatorSpecs(
                    default=make_stage_operator_factory(
                        lambda _ctx: matrix, scheme="implicit-euler"
                    )
                ),
            )
        )
        CoreSolver(core).run(lambda _t, y: -y, config=config)

    message = r"scipy.*compatible state" if route == "direct" else r"SciPy.*NumPy"
    with pytest.raises(TypeError, match=message):
        execute()
