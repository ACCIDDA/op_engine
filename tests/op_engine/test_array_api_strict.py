"""Bounded CPU fixed-explicit conformance without optional API extensions."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from op_engine import Array, CoreSolver, ModelCore, Scalar, array_namespace
from op_engine.model_core import ModelCoreOptions

strict = pytest.importorskip("array_api_strict")


@pytest.mark.parametrize("version", ["2024.12", "2025.12"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("method", "coefficients"),
    [
        ("euler", (1.0, 1.0)),
        ("heun", (1.0, 1.0, 0.5)),
        ("rk4", (1.0, 1.0, 0.5, 1 / 6, 1 / 24)),
        ("dopri5", (1.0, 1.0, 0.5, 1 / 6, 1 / 24, 1 / 120, 1 / 600)),
    ],
)
def test_strict_fixed_explicit_stability_polynomials(
    version: str, dtype: str, method: str, coefficients: tuple[float, ...]
) -> None:
    """Independent stability polynomials check native outputs and method values."""
    with strict.ArrayAPIStrictFlags(
        api_version=version,
        enabled_extensions=(),
        boolean_indexing=False,
        data_dependent_shapes=False,
    ):
        state = strict.asarray([[3.0, 1.0]], dtype=getattr(strict, dtype))
        solver = CoreSolver(
            ModelCore(
                1,
                2,
                np.array([0.0, 1.0]),
                options=ModelCoreOptions(dtype=np.dtype(dtype).type),
            )
        )

        def rhs(_time: Scalar, value: Array) -> Array:
            return cast("Array", -0.5 * value)

        value, fsal = solver.fixed_explicit_step(
            rhs, t=0.0, dt=1.0, y=state, method=method
        )
        amplification = sum(c * (-0.5) ** i for i, c in enumerate(coefficients))
        expected = np.array([[3.0, 1.0]]) * amplification
        assert array_namespace(value) is strict
        assert getattr(value, "dtype", None) == state.dtype
        assert getattr(value, "device", None) == state.device
        assert value.shape == state.shape
        np.testing.assert_allclose(np.asarray(value), expected, rtol=3e-6)
        np.testing.assert_array_equal(np.asarray(state), [[3.0, 1.0]])
        if method == "dopri5":
            assert fsal is not None
            assert array_namespace(fsal) is strict
            np.testing.assert_allclose(np.asarray(fsal), -0.5 * expected, rtol=3e-6)
        else:
            assert fsal is None
