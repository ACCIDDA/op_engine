"""Reference-controlled precision for namespace-aware finite-volume builders."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from op_engine import array_namespace, build_advection_matrix, build_diffusion_matrix

if TYPE_CHECKING:
    from collections.abc import Iterator


@contextmanager
def _precision(backend: str) -> Iterator[None]:
    if backend == "jax":
        jax = pytest.importorskip("jax")
        enable = getattr(jax, "enable_x64", None)
        if enable is None:
            enable = jax.experimental.enable_x64
        with enable():
            yield
    else:
        yield


BACKENDS = ("numpy", "jax", "torch")
STENCILS = {
    "advection": np.asarray([[-1, 0, 0], [1, -1, 0], [0, 1, 0]]),
    "diffusion": np.asarray([[-1, 1, 0], [1, -2, 1], [0, 1, -1]]),
}
BUILDERS = {"advection": build_advection_matrix, "diffusion": build_diffusion_matrix}


def _host(value: Any) -> np.ndarray:  # noqa: ANN401
    """Return eager values for independent assertions.

    Returns:
        Host NumPy values.
    """
    return np.asarray(value.detach().numpy() if hasattr(value, "detach") else value)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["advection", "diffusion"])
def test_floating_reference_selects_operator_precision(
    backend: str, dtype: str, kind: str
) -> None:
    """Known reflecting stencils retain the reference's precision and namespace."""
    module = (
        np
        if backend == "numpy"
        else pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    )
    with _precision(backend):
        reference = module.asarray(np.ones((2, 3, 3), dtype=dtype))
        result = BUILDERS[kind](3, 1.0, 0.4, bc="reflecting", reference=reference)
        assert result.dtype == reference.dtype
        assert result.shape == (3, 3)
        assert array_namespace(result) is array_namespace(reference)
        np.testing.assert_allclose(_host(result), 0.4 * STENCILS[kind], rtol=2e-7)


@pytest.mark.parametrize("backend", ["jax", "torch"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["advection", "diffusion"])
def test_reference_precision_preserves_dynamic_coefficient_derivatives(
    backend: str, dtype: str, kind: str
) -> None:
    """Coefficient derivatives match the known stencil's quadratic objective."""
    module = pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    with _precision(backend):
        reference = module.asarray(np.ones(3, dtype=dtype))
        coefficient = module.asarray(np.asarray(0.4, dtype=dtype))

        def objective(value: Any) -> Any:  # noqa: ANN401
            operator = BUILDERS[kind](
                3, 1.0, value, bc="reflecting", reference=reference
            )
            return module.sum(operator * operator)

        if backend == "jax":
            jax = pytest.importorskip("jax")
            result, gradient = jax.jit(jax.value_and_grad(objective))(coefficient)
        else:
            result = objective(coefficient)
            gradient = module.func.jacrev(objective)(coefficient)
        assert result.dtype == reference.dtype
        assert gradient.dtype == reference.dtype
        expected = 0.8 * sum(float(value) ** 2 for value in STENCILS[kind].ravel())
        np.testing.assert_allclose(_host(gradient), expected, rtol=2e-7)


@pytest.mark.parametrize("kind", ["advection", "diffusion"])
def test_integer_reference_still_constructs_floating_operator(kind: str) -> None:
    """Integer geometry/state does not truncate coefficients or stencil values."""
    result = BUILDERS[kind](
        3, 1.0, 0.4, bc="reflecting", reference=np.ones(3, dtype=np.int64)
    )
    assert np.issubdtype(result.dtype, np.floating)
    np.testing.assert_allclose(result, 0.4 * STENCILS[kind])


def test_float64_scalar_dx_does_not_promote_float32_reference() -> None:
    """Static geometry never overrides the reference precision."""
    reference = np.ones(3, dtype=np.float32)
    result = build_advection_matrix(3, np.float64(0.5), 1.0, reference=reference)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [[-2, 0, 0], [2, -2, 0], [0, 2, -2]])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonuniform_advection_preserves_namespace_and_velocity_derivative(
    backend: str, dtype: str
) -> None:
    """Static cell widths keep reference precision and a dynamic velocity."""
    module = (
        np
        if backend == "numpy"
        else pytest.importorskip("jax.numpy" if backend == "jax" else "torch")
    )
    # Centers 0, 1, 3 have cell widths 1, 3/2 and 2.
    stencil = np.asarray([[-1, 0, 0], [2 / 3, -2 / 3, 0], [0, 1 / 2, 0]])
    with _precision(backend):
        reference = module.asarray(np.ones(3, dtype=dtype))
        velocity = module.asarray(np.asarray(0.4, dtype=dtype))

        def build(value: Any) -> Any:  # noqa: ANN401
            return build_advection_matrix(
                3,
                None,
                value,
                grid=[0.0, 1.0, 3.0],
                bc="reflecting",
                reference=reference,
            )

        result = build(velocity)
        assert result.dtype == reference.dtype
        assert array_namespace(result) is array_namespace(reference)
        np.testing.assert_allclose(_host(result), 0.4 * stencil, rtol=2e-7)
        if backend == "numpy":
            return
        if backend == "jax":
            jax = pytest.importorskip("jax")
            derivative = jax.jit(jax.jacrev(build))(velocity)
        else:
            derivative = module.func.jacrev(build)(velocity)
        assert derivative.dtype == reference.dtype
        np.testing.assert_allclose(_host(derivative), stencil, rtol=2e-7)
