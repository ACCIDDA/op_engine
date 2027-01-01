"""Real Inductor requested-row storage, gradients and metadata contracts (#373)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from op_engine import CoreSolver, ModelCore, array_namespace, loop_ops
from op_engine.core_solver import RunConfig
from op_engine.model_core import ModelCoreOptions
from op_engine.torch_loop import torch_compile_loop_adapter


def _torch() -> Any:  # noqa: ANN401
    torch = pytest.importorskip("torch")
    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 14):
        pytest.skip("Separate compiled-loop contract requires Torch >=2.14")
    return torch


def _assert_bits(actual: Any, expected: Any) -> None:  # noqa: ANN401
    """Compare bit patterns, including the sign of zero."""
    integer = np.int32 if actual.element_size() == 4 else np.int64
    np.testing.assert_array_equal(
        actual.detach().numpy().view(integer), expected.detach().numpy().view(integer)
    )


def _affine_reference(  # noqa: PLR0914 - independent augmented-map oracle
    method: str, values: np.ndarray, saved_steps: tuple[int, int] = (4, 8)
) -> tuple[np.ndarray, np.ndarray]:
    """Differentiate the discrete RK map via an independent augmented matrix.

    For y' = a*y + b*t, augment the two states by (t, 1). Each full step
    applies its stability polynomial to h*M. Differentiate matrix powers by
    the product rule, then propagate parameter and initial-state tangents.
    Longdouble arithmetic reduces oracle roundoff; coefficients start in float64.

    Returns:
        Saved history and the gradient of the weighted whole-history objective.
    """
    coefficients = {
        "euler": [1, 1],
        "heun": [1, 1, 1 / 2],
        "rk4": [1, 1, 1 / 2, 1 / 6, 1 / 24],
        "dopri5": [1, 1, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 600],
    }[method]
    rate, forcing, *initial = values.astype(np.longdouble)
    step = np.longdouble(1) / 8
    matrix = np.zeros((4, 4), dtype=np.longdouble)
    matrix[0, 0] = matrix[1, 1] = rate
    matrix[:2, 2] = forcing
    matrix[2, 3] = 1
    matrix *= step
    powers = [np.eye(4, dtype=np.longdouble)]
    for _ in coefficients[1:]:
        powers.append(powers[-1] @ matrix)
    advance = sum(c * power for c, power in zip(coefficients, powers, strict=True))
    derivatives = []
    for parameter in (0, 1):
        direction = np.zeros_like(matrix)
        if parameter == 0:
            direction[0, 0] = direction[1, 1] = step
        else:
            direction[:2, 2] = step
        derivatives.append(
            sum(
                coefficients[k]
                * sum(powers[j] @ direction @ powers[k - 1 - j] for j in range(k))
                for k in range(1, len(powers))
            )
        )
    state = np.array([*initial, 0, 1], dtype=np.longdouble)
    tangent = np.zeros((4, 4), dtype=np.longdouble)
    tangent[0, 2] = tangent[1, 3] = 1
    history, tangents = [state[:2].copy()], [tangent[:2].copy()]
    for index in range(8):
        updated = advance @ tangent
        for parameter, derivative in enumerate(derivatives):
            updated[:, parameter] += derivative @ state
        state, tangent = advance @ state, updated
        if index + 1 in saved_steps:
            history.append(state[:2].copy())
            tangents.append(tangent[:2].copy())
    weights = np.arange(1, 7).reshape(3, 2)
    return np.asarray(history)[:, :, None], np.einsum(
        "ij,ijk->k", weights, np.asarray(tangents)
    )


def _check_requested_rows(
    method: str,
    dtype: str,
    values: tuple[float, ...],
    monkeypatch: pytest.MonkeyPatch,
    save_times: tuple[float, float, float],
) -> None:
    """Histories match bitwise; gradients match the independent discrete map."""
    torch = _torch()
    monkeypatch.setattr(loop_ops, "_LOOP_ADAPTERS", {})
    namespace = array_namespace(torch.ones(1)).__name__
    rows = torch_compile_loop_adapter(max_steps=8)
    stacked = loop_ops.LoopAdapter(scan=torch_compile_loop_adapter(max_steps=8).scan)
    results = []
    for adapter in (rows, stacked):
        parameters = torch.tensor(
            values, dtype=getattr(torch, dtype), requires_grad=True
        )
        core = ModelCore(
            2,
            1,
            np.array(save_times),
            options=ModelCoreOptions(dtype=getattr(np, dtype)),
        )
        core.set_initial_state(parameters[2:].reshape(2, 1))
        loop_ops.register_loop_adapter(namespace, adapter)
        CoreSolver(core).run(
            lambda time, state, current=parameters: (
                current[0] * state + current[1] * time
            ),
            config=RunConfig(method=method, fixed_loop="scan", fixed_max_step=0.125),
        )
        history: Any = core.state_array
        weights = torch.arange(1, 7, dtype=history.dtype).reshape(history.shape)
        gradient = torch.autograd.grad((history * weights).sum(), parameters)[0]
        results.append((history, gradient))
    _assert_bits(results[0][0], results[1][0])
    reference_history, reference_gradient = _affine_reference(
        method, np.asarray(values, dtype=dtype), (round(save_times[1] * 8), 8)
    )
    tolerance = 3e-6 if dtype == "float32" else 3e-13
    # A changed backward graph may round differently. Preserve the existing
    # analytic-control tolerances and require componentwise relative accuracy.
    for history, gradient in results:
        np.testing.assert_allclose(
            history.detach().numpy(), reference_history, rtol=tolerance, atol=0
        )
        np.testing.assert_allclose(
            gradient.detach().numpy(), reference_gradient, rtol=tolerance, atol=0
        )
    np.testing.assert_allclose(
        results[0][1].detach().numpy(),
        results[1][1].detach().numpy(),
        rtol=tolerance,
        atol=0,
    )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
@pytest.mark.parametrize("values", [(-0.7, 0.2, 1.0, 2.0), (-0.3, -0.1, 0.5, 1.2)])
def test_torch_requested_rows_match_stacked_values_and_gradients(
    method: str, dtype: str, values: tuple[float, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qualify all four methods, both precisions and runtime parameter changes."""
    _check_requested_rows(method, dtype, values, monkeypatch, (0.0, 0.5, 1.0))


def test_torch_uneven_save_grid_values_and_gradients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unequal output intervals select the intended internal states and gradients."""
    _check_requested_rows(
        "rk4",
        "float64",
        (-0.3, -0.1, 0.5, 1.2),
        monkeypatch,
        save_times=(0.0, 0.25, 1.0),
    )


def test_torch_requested_rows_fixed_carry_and_element_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two output rows fit a bound that excludes stacking eight internal states."""
    torch = _torch()
    adapter = torch_compile_loop_adapter(max_steps=8, max_elements=36)
    monkeypatch.setattr(loop_ops, "_LOOP_ADAPTERS", {})
    observations = []

    def scan(body: Any, carry: Any, inputs: Any) -> tuple[Any, Any]:  # noqa: ANN401
        observations.append((tuple(carry[1].shape), tuple(inputs[2].shape)))
        result = adapter.scan(body, carry, inputs)
        assert result[1] is None
        return result

    namespace = array_namespace(torch.ones(1)).__name__
    for steps in (4, 8):
        loop_ops.register_loop_adapter(
            namespace, loop_ops.LoopAdapter(scan=scan, update=adapter.update)
        )
        core = ModelCore(4, 1, np.array([0.0, 0.5, 1.0]))
        core.set_initial_state(torch.ones((4, 1), dtype=torch.float64))
        CoreSolver(core).run(
            lambda _time, state: -state,
            config=RunConfig(method="rk4", fixed_loop="scan", fixed_max_step=1 / steps),
        )
        history: Any = core.state_array
        factor = np.polynomial.polynomial.polyval(
            -1 / steps, [1, 1, 1 / 2, 1 / 6, 1 / 24]
        )
        np.testing.assert_allclose(
            history.detach().numpy()[:, 0, 0],
            factor ** np.array([0, steps / 2, steps]),
            rtol=1e-14,
        )
    assert observations == [((2, 4, 1), (3,)), ((2, 4, 1), (7,))]
    # New input/carry: 3*7 + (4 + 2*4) = 33. Old stack: 2*7 + 4 + 7*4 = 46.
    loop_ops.register_loop_adapter(namespace, loop_ops.LoopAdapter(scan=adapter.scan))
    with pytest.raises(Exception, match=r"Observed exception|max_elements"):
        CoreSolver(core).run(
            lambda _time, state: -state,
            config=RunConfig(method="rk4", fixed_loop="scan", fixed_max_step=0.125),
        )


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_torch_integer_metadata_and_runtime_slots(index_dtype: str) -> None:
    """Integer-first inputs, dynamic duplicate slots and None outputs compile."""
    torch = _torch()
    adapter = torch_compile_loop_adapter(max_steps=4)
    assert adapter.update is not None

    def body(carry: Any, slot: Any) -> tuple[Any, None]:  # noqa: ANN401
        state, buffer = carry
        state = state * 2  # noqa: PLR6104 - keep the input tensor unmodified
        return (state, adapter.update(buffer, slot, state)), None

    for slots, expected in (([0, 0, 1], [4.0, 8.0]), ([1, 1, 0], [8.0, 4.0])):
        initial = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
        buffer = torch.zeros((2, 1), dtype=initial.dtype)
        (_, output), unused = adapter.scan(
            body,
            (initial, buffer),
            torch.tensor(slots, dtype=getattr(torch, index_dtype)),
        )
        assert unused is None
        torch.testing.assert_close(
            output[:, 0], torch.tensor(expected, dtype=initial.dtype), rtol=0, atol=0
        )
        assert torch.autograd.grad(output.sum(), initial)[0].item() == 12
        assert torch.count_nonzero(buffer).item() == 0


def test_torch_row_update_aliases_strides_and_gradient_routing() -> None:
    """Functional row replacement preserves aliased, noncontiguous input storage."""
    torch = _torch()
    update = torch_compile_loop_adapter().update
    assert update is not None
    source = torch.arange(6.0, dtype=torch.float64, requires_grad=True)
    buffer = source.reshape(3, 2).T
    original = buffer.detach().clone()
    result = update(buffer, torch.tensor(0, dtype=torch.int32), buffer[1])
    torch.testing.assert_close(buffer, original, rtol=0, atol=0)
    torch.testing.assert_close(result, original[1].expand(2, 3), rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), source)[0],
        torch.tensor([0.0, 2.0, 0.0, 2.0, 0.0, 2.0], dtype=source.dtype),
        rtol=0,
        atol=0,
    )
    for index in (
        torch.tensor(0.0),
        torch.tensor(1, dtype=torch.bool),
        torch.tensor([0]),
        torch.tensor(0, dtype=torch.int16),
    ):
        with pytest.raises(ValueError, match=r"int32/int64"):
            update(buffer, index, buffer[1])
    for value in (buffer[1].float(), buffer[1, :1]):
        with pytest.raises(ValueError, match="matching"):
            update(buffer, torch.tensor(0), value)
    with pytest.raises((IndexError, RuntimeError)):
        update(buffer, torch.tensor(2), buffer[1])


def test_torch_metadata_bounds_and_leaf_dtype_stability() -> None:
    """Integer elements count, integer-only scans refuse, leaf dtypes stay fixed."""
    torch = _torch()
    adapter = torch_compile_loop_adapter(max_elements=4)
    with pytest.raises(ValueError, match="max_elements"):
        adapter.scan(
            lambda carry, _step: (carry, None),
            torch.ones(1),
            torch.ones(4, dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="one floating dtype"):
        adapter.scan(
            lambda carry, _step: (carry, None),
            torch.tensor(0),
            torch.ones(2, dtype=torch.int64),
        )
    for dtype in (torch.bool, torch.int8, torch.int16, torch.uint8):
        with pytest.raises(ValueError, match="int32/int64"):
            adapter.scan(
                lambda carry, _step: (carry, None),
                torch.ones(1),
                torch.ones(2, dtype=dtype),
            )

    def change_carry(carry: Any, _step: Any) -> tuple[Any, None]:  # noqa: ANN401
        return (carry[0], carry[1].long()), None

    with pytest.raises(Exception, match=r"Observed exception|preserve"):
        torch_compile_loop_adapter().scan(
            change_carry,
            (torch.ones(1), torch.tensor(0, dtype=torch.int32)),
            torch.ones(2),
        )
    # Integer outputs preserve their dtype through native stacking.

    def outputs(carry: Any, step: Any) -> tuple[Any, Any]:  # noqa: ANN401
        return carry, step

    _, output = torch_compile_loop_adapter().scan(
        outputs, torch.ones(1), torch.arange(2, dtype=torch.int32)
    )
    assert output.dtype == torch.int32


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_torch_invalid_runtime_slots_and_integer_output_budget(
    index_dtype: str,
) -> None:
    """Compiled row indices fail outside the buffer; stacked metadata count too."""
    torch = _torch()
    adapter = torch_compile_loop_adapter()
    assert adapter.update is not None

    def body(buffer: Any, slot: Any) -> tuple[Any, None]:  # noqa: ANN401
        return adapter.update(buffer, slot, torch.ones(1)), None

    buffer = torch.zeros((2, 1))
    native_dtype = getattr(torch, index_dtype)
    adapter.scan(body, buffer, torch.tensor([0, 1], dtype=native_dtype))
    for slots in ([0, 2], [0, 3], [0, -1], [0, torch.iinfo(native_dtype).min]):
        with pytest.raises((IndexError, RuntimeError)):
            adapter.scan(body, buffer, torch.tensor(slots, dtype=native_dtype))
    with pytest.raises(Exception, match=r"Observed exception|max_elements"):
        torch_compile_loop_adapter(max_elements=4).scan(
            lambda carry, step: (carry, step),
            torch.ones(1),
            torch.ones(2, dtype=torch.int64),
        )


def test_torch_metadata_exact_element_boundary() -> None:
    """Floating carry1+integer inputs2+integer carry1 exactly fills budget4."""
    torch = _torch()

    def body(carry: Any, step: Any) -> tuple[Any, None]:  # noqa: ANN401
        return (carry[0] + step.to(carry[0].dtype), carry[1]), None

    (value, metadata), unused = torch_compile_loop_adapter(max_elements=4).scan(
        body,
        (torch.tensor(1.0), torch.tensor(7, dtype=torch.int64)),
        torch.tensor([1, 2], dtype=torch.int32),
    )
    assert value.item() == 4.0
    assert metadata.item() == 7
    assert metadata.dtype == torch.int64
    assert unused is None
