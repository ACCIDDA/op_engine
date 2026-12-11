"""The real README, getting-started snippets and bank example stay executable."""

from __future__ import annotations

import re
import runpy
from doctest import DocTestParser, DocTestRunner
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from op_engine import observations

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("index", [0, 1])
def test_readme_numpy_examples(index: int) -> None:
    """Both complete core examples preserve finite trajectories and output shapes."""
    blocks = re.findall(
        r"```python\n(.*?)\n```", (ROOT / "README.md").read_text(), re.DOTALL
    )
    namespace: dict[str, Any] = {}
    exec(blocks[index], namespace)  # noqa: S102 - trusted repository documentation
    history = np.asarray(namespace["core"].state_array)
    assert np.isfinite(history).all()
    if index == 0:
        np.testing.assert_allclose(history.sum(axis=1), 1.0, atol=1e-12)


def test_getting_started_has_expected_decay() -> None:
    """The actual first guide block agrees with the analytic decay solution."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guides/getting-started.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # noqa: S102 - trusted repository documentation
    history = namespace["solution"]
    np.testing.assert_allclose(history[-1, 0, 0], np.exp(-0.5), rtol=1e-4)


def test_replicate_example_preserves_counts_and_bank_addresses() -> None:
    """The standalone example runs with different bank orders and singleton shards."""
    namespace = runpy.run_path(str(ROOT / "examples/replicate_ssa.py"))
    namespace["main"]()


def test_observation_guide_has_expected_measured_total() -> None:
    """The actual guide callback preserves its stated physical quantity."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guides/observations.md").read_text(),
        re.DOTALL,
    )
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # noqa: S102 -- trusted repository documentation
    np.testing.assert_allclose(
        namespace["observed"].series["total"].values, [2.0, 10.2, 18.9]
    )


def test_linear_operator_guide_executes_checked_callback() -> None:
    """The actual public registration/solve/cleanup example remains executable."""
    guide = ROOT / "docs/guides/linear-operators.md"
    runner = DocTestRunner()
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(blocks) == 1
    case = DocTestParser().get_doctest(blocks[0], {}, str(guide), str(guide), 0)
    result = runner.run(case)
    assert result.failed == 0
    assert result.attempted > 0


def test_scipy_operator_guide_preserves_known_solution() -> None:
    """Both real opt-in adapters recover the public example's known solution."""
    guide = ROOT / "docs/guides/scipy-operators.md"
    blocks = re.findall(r"```python\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(blocks) == 1
    namespace: dict[str, Any] = {}
    exec(blocks[0], namespace)  # noqa: S102 - trusted repository documentation
    for name in ("banded_result", "matrix_free_result"):
        np.testing.assert_allclose(namespace[name], np.ones(3), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        "ObservationMeasure",
        "ObservationMetadata",
        "ObservationSpec",
        "ObservationSeries",
        "ObservationDiagnostics",
        "ObservationResult",
    ],
)
def test_observation_record_fields_have_explicit_reference_entries(name: str) -> None:
    """Generated reference supplements must cover every named record field."""
    record = getattr(observations, name)
    supplement = (ROOT / "scripts/api_reference_notes/observations.md").read_text()
    sections = re.split(r"^### ", supplement, flags=re.MULTILINE)
    documentation = next(
        section for section in sections if section.startswith(name + "\n")
    )
    for field in record._fields:
        assert re.search(
            rf"^\| `{re.escape(field)}` \|", documentation, re.MULTILINE
        ), f"{name}.{field} has no explicit reference entry"
