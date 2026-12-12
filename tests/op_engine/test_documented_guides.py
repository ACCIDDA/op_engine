"""Execute literal complete guide blocks with independent synthetic controls."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from op_engine import array_namespace, loop_ops

ROOT = Path(__file__).resolve().parents[2]


def _execute(page: str, indices: tuple[int, ...] | None = None) -> dict[str, Any]:
    """Execute selected complete blocks in their documented shared namespace.

    Returns:
        The complete example namespace for independent output checks.
    """
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / f"docs/guides/{page}.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    for index in range(len(blocks)) if indices is None else indices:
        exec(blocks[index], namespace)  # noqa: S102 -- trusted complete repository source
    return namespace


def test_nonlinear_guide_numpy() -> None:
    """Dense/Krylov roots and adaptive decay retain independent exact references."""
    values = _execute("nonlinear-solvers")
    np.testing.assert_allclose(values["root"], np.sqrt(2.0), rtol=1e-7)
    np.testing.assert_allclose(values["result"].value, np.sqrt(2.0), rtol=1e-10)
    np.testing.assert_allclose(values["core"].get_current_state(), [[0.5]], rtol=2e-5)


def test_random_stream_guide_numpy() -> None:
    """Actual seed replay keeps the same nonnegative integer birth trajectory."""
    values = _execute("random-streams", (0,))
    states = values["first"]
    assert states.shape == (3, 1, 1)
    assert np.all(states >= 0)
    assert np.all(states == np.floor(states))
    assert np.all(np.diff(states[:, 0, 0]) >= 0)


def test_bounded_thinning_guide_numpy() -> None:
    """The actual finite bank has count states and a valid declared envelope."""
    values = _execute("bounded-thinning")
    states = values["core"].state_array
    assert states.shape == (11, 1, 100)
    assert np.all(states >= 0)
    assert np.all(states == np.floor(states))
    assert np.all(np.diff(states, axis=0) >= 0)


@pytest.mark.parametrize(
    "page", ["sensitivities", "replicate-ssa", "op-system-reactions"]
)
def test_compiler_guide_numpy(page: str) -> None:
    """Execute actual optional compiler sources with analytic/invariant checks."""
    pytest.importorskip("op_system")
    values = _execute(page)
    if page == "sensitivities":
        np.testing.assert_allclose(
            values["solution"].states, np.array([[2.0, 4.0]]) * np.exp(-0.7), rtol=2e-6
        )
    elif page == "replicate-ssa":
        np.testing.assert_array_equal(
            values["trajectory"].sum(axis=1), np.full((11, 2), 100.0)
        )
        assert np.all(values["infection_counts"] >= 0)
    else:
        np.testing.assert_array_equal(
            values["trajectory"].sum(axis=1), np.full(7, 200.0)
        )
        assert values["interval_counts"].sum() > 0
        np.testing.assert_array_equal(
            values["cumulative_counts"][-1], values["interval_counts"].sum(axis=0)
        )


def test_diffrax_guide_jax() -> None:
    """Actual optional native solve and gradient match exponential decay."""
    pytest.importorskip("jax")
    pytest.importorskip("diffrax")
    pytest.importorskip("op_system")
    values = _execute("diffrax")
    assert np.isfinite(values["final_x"](values["rate"]))


def test_backend_guides_jax() -> None:
    """Both actual rematerialized scalar losses retain analytic curvature."""
    pytest.importorskip("jax")
    first = _execute("backends", (0,))
    np.testing.assert_allclose(first["hessian"], 4 * np.exp(-0.6), rtol=3e-4)
    second = _execute("backends", (1,))
    np.testing.assert_allclose(second["hessian"], 2 * np.exp(-0.6), rtol=3e-4)
    np.testing.assert_allclose(
        second["reverse_over_reverse"], 4 * np.exp(-1.2), rtol=5e-4
    )


def test_steady_state_guide_numpy() -> None:
    """The actual affine and SIRS controls preserve independent references."""
    values = _execute("steady-states", (0, 1, 3))
    np.testing.assert_allclose(
        values["result"].state, np.linalg.solve(values["a"], -values["b"]), rtol=1e-6
    )
    np.testing.assert_allclose(values["endemic"].state[:3].sum(), 5000.0, rtol=1e-10)
    np.testing.assert_allclose(
        values["stability"].tangent_eigenvalues.real, [-1.0, -1.0]
    )


def test_steady_compiler_guide_numpy() -> None:
    """The actual compiler steady-state block preserves its closed population."""
    pytest.importorskip("op_system")
    values = _execute("steady-states", (0, 2))
    np.testing.assert_allclose(values["sirs_state"].sum(), 1000.0, rtol=1e-10)
    np.testing.assert_allclose(values["rhs"](0.0, values["sirs_state"]), 0.0, atol=1e-7)


def test_steady_batched_guide_jax() -> None:
    """The actual JIT/vmap source retains population and successful fits."""
    jax = pytest.importorskip("jax")
    original = jax.config.jax_enable_x64
    try:
        values = _execute("steady-states", (0, 1, 5))
        assert np.all(values["converged"])
        np.testing.assert_allclose(
            np.asarray(values["states"]).sum(axis=1), 5000.0, rtol=1e-10
        )
    finally:
        jax.config.update("jax_enable_x64", original)


@pytest.mark.parametrize(
    "indices", [(0,), (1,), (2, 3, 4, 5), (6,), (8, 9), (10, 11, 12, 13, 14), (15,)]
)
def test_solver_methods_complete_groups_numpy(indices: tuple[int, ...]) -> None:
    """Run the actual complete model examples and their configuration continuations."""
    values = _execute("solver-methods", indices)
    states = values["core"].state_array
    assert np.isfinite(states).all()
    if indices[0] in {2, 6}:
        # The later forced-birth examples replace the first two-state example.
        if indices[0] == 6:
            np.testing.assert_array_equal(states.sum(axis=1), np.full((41, 1), 1000.0))
        else:
            assert np.all(states >= 0)
    if indices[0] in {8, 15}:
        np.testing.assert_allclose(
            states[-1], np.exp(-2.0), rtol=3e-4 if indices[0] == 15 else 2e-5
        )
    if indices[0] == 10:
        # Homogeneous Neumann diffusion contributes zero to the uniform solution.
        np.testing.assert_allclose(states[-1], np.exp(-0.1), rtol=1e-5)


def test_portable_rhs_guide_numpy() -> None:
    """The literal portable RHS fragment is evaluated on the documented state."""
    values = _execute("getting-started", (0, 1))
    np.testing.assert_array_equal(
        values["portable_decay"](0.0, np.array([[4.0]])), [[-1.0]]
    )


def test_torch_registration_guide(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the actual registration fragment without claiming it solves a model."""
    torch = pytest.importorskip("torch")
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 14):
        pytest.skip("Compiled adapter registration requires Torch >=2.14")

    monkeypatch.setattr(loop_ops, "_LOOP_ADAPTERS", {})
    values = _execute("torch-loop")
    assert (
        loop_ops.get_loop_adapter(array_namespace(torch.ones(1))) is values["adapter"]
    )


def test_reference_annotation_example_numpy() -> None:
    """Execute the actual version/alias reference without mutating typing objects."""
    reference = ROOT / "scripts/api_reference_notes/op-engine.md"
    blocks = re.findall(r"```python\n(.*?)\n```", reference.read_text(), re.DOTALL)
    assert len(blocks) == 1
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # noqa: S102 -- trusted complete reference source
