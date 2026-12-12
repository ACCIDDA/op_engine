"""Source-bound public API layouts and complete streaming guide controls."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.api_surface import package_sources
from scripts.check_api_reference import check_render, check_surface

ROOT = Path(__file__).resolve().parents[2]


def test_supported_public_layouts_and_consumers() -> None:
    """New exports, owned methods, fields and missing consumer paths need review."""
    assert check_surface(ROOT) == []


@pytest.mark.parametrize("change", ["export", "field", "method"])
def test_new_public_export_is_rejected(tmp_path: Path, change: str) -> None:
    """A source-level export addition cannot pass on unchanged old inventory."""
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    shutil.copytree(
        package_sources(ROOT)[0][0] / "op_engine", tmp_path / "src/op_engine"
    )
    shutil.copytree(
        ROOT / "flepimop2-op_engine/src", tmp_path / "flepimop2-op_engine/src"
    )
    if change == "export":
        source = tmp_path / "src/op_engine/__init__.py"
        source.write_text(
            source.read_text() + '\n__all__ += ["audit_added_export"]\n'
            "\ndef audit_added_export():\n    pass\n"
        )
    else:
        source = tmp_path / "src/op_engine/core_solver.py"
        original = source.read_text()
        if change == "field":
            source.write_text(
                original.replace(
                    "class AdaptiveConfig:\n",
                    "class AdaptiveConfig:\n    audit_added_field: int = 1\n",
                    1,
                )
            )
        else:
            source.write_text(
                original.replace(
                    "class CoreSolver:\n",
                    "class CoreSolver:\n"
                    "    def audit_added_method(self):\n        pass\n",
                    1,
                )
            )
    assert "Public API inventory differs" in check_surface(tmp_path)


def test_missing_public_consumer_is_rejected(tmp_path: Path) -> None:
    """A rendered name alone cannot establish an executed workflow mapping."""
    (tmp_path / "scripts").mkdir()
    manifest = json.loads((ROOT / "scripts/api_inventory.json").read_text())
    manifest["entries"][0]["executed_by"] = ["missing-test.py"]
    (tmp_path / "scripts/api_inventory.json").write_text(json.dumps(manifest))
    (tmp_path / "src").symlink_to(package_sources(ROOT)[0][0], target_is_directory=True)
    (tmp_path / "flepimop2-op_engine").symlink_to(
        ROOT / "flepimop2-op_engine", target_is_directory=True
    )
    assert any("Missing public example" in error for error in check_surface(tmp_path))


def test_streaming_observation_guide_has_independent_decay_reference() -> None:
    """Execute literal complete blocks against independent streaming references."""
    blocks = re.findall(
        r"```python\n(.*?)\n```",
        (ROOT / "docs/guides/observations.md").read_text(),
        re.DOTALL,
    )
    assert len(blocks) == 4
    namespace: dict[str, Any] = {}
    for index in (0, 2, 3):
        exec(blocks[index], namespace)  # noqa: S102 -- trusted repository guide
        if index == 2:
            linear = namespace["summary"].values["total"]
            np.testing.assert_allclose(linear.initial, 7.0)
            np.testing.assert_allclose(linear.final, 11.0)
            np.testing.assert_allclose(linear.change, 4.0)
            np.testing.assert_allclose(
                namespace["summary"].values["total"].integral, 18.0
            )
    summary = namespace["summary"]
    value = summary.values["total"]
    assert summary.window == (0.0, 1.0)
    assert summary.sample_count == 33
    assert summary.diagnostics.evaluation_count == 33
    assert summary.diagnostics.error_estimate is None
    np.testing.assert_allclose(value.initial, 3.0)
    np.testing.assert_allclose(value.final, 3.0 * np.exp(-0.7), rtol=1e-7)
    np.testing.assert_allclose(
        value.integral, 3.0 * (1.0 - np.exp(-0.7)) / 0.7, rtol=1e-4
    )
    assert namespace["core"].state_array is None


def test_rendered_contract_negative_controls(tmp_path: Path) -> None:
    """Actual pages reject missing objects, owned methods, fields and private hooks."""
    if not (ROOT / "site/api-reference").exists():
        pytest.skip("Rendered negative controls run after the strict docs build")
    shutil.copytree(ROOT / "site/api-reference", tmp_path / "api-reference")
    assert check_render(ROOT, tmp_path) == []
    rows = json.loads((ROOT / "scripts/api_inventory.json").read_text())["entries"]
    for row in [
        next(x for x in rows if x["supported"]),
        next(x for x in rows if x["supported"] and x["owned_methods"]),
    ]:
        page, anchor = row["reference"].split("#")
        if row["owned_methods"]:
            anchor += "." + row["owned_methods"][0]
        path = tmp_path / page
        original = path.read_text()
        path.write_text(original.replace(f'id="{anchor}"', 'id="removed"', 1))
        assert any(
            "Missing reference" in error for error in check_render(ROOT, tmp_path)
        )
        path.write_text(original)
    path.write_text(original + '<div id="op_engine._private_lifecycle"></div>')
    assert any("Private reference" in error for error in check_render(ROOT, tmp_path))
    path.write_text(original)
    contract = next(
        iter(
            json.loads((ROOT / "scripts/api_record_contracts.json").read_text())[
                "records"
            ].values()
        )
    )
    page, _ = contract["reference"].split("#")
    path = tmp_path / page
    path.write_text(
        re.sub(r"<tr\b[^>]*>.*?</tr>", "", path.read_text(), flags=re.DOTALL)
    )
    assert any(
        "Stale field contract" in error for error in check_render(ROOT, tmp_path)
    )


def test_tutorial_inventory_matches_literal_sources() -> None:
    """Every fence/include has a current digest and real classified consumer."""
    manifest = json.loads((ROOT / "scripts/tutorial_inventory.json").read_text())
    actual = {}
    paths = [
        *(ROOT / "docs/guides").glob("*.md"),
        ROOT / "README.md",
        ROOT / "flepimop2-op_engine/README.md",
        *(ROOT / "scripts/api_reference_notes").glob("*.md"),
    ]
    for page in paths:
        for index, block in enumerate(
            re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
        ):
            actual[str(page.relative_to(ROOT)), index] = block
    assert set(actual) == {(row["path"], row["block"]) for row in manifest["blocks"]}
    for row in manifest["blocks"]:
        block = actual[row["path"], row["block"]]
        assert hashlib.sha256(block.encode()).hexdigest() == row["sha256"]
        assert row["consumers"]
        assert all((ROOT / path).is_file() for path in row["consumers"])
        if row["classification"] == "actual_source_include":
            for source in row["sources"]:
                path, *marker = source.split(":")
                text = (ROOT / path).read_text()
                if marker:
                    assert f"[start:{marker[0]}]" in text
                    assert f"[end:{marker[0]}]" in text
        elif row["classification"] == "contextual_fragment":
            assert "Contextual recipe:" in (ROOT / row["path"]).read_text()
        else:
            assert row["classification"] == "complete_sequential_workflow"


def test_source_field_prose_must_stay_with_its_field(tmp_path: Path) -> None:
    """Swapping two rendered descriptions fails even if both words remain on-page."""
    if not (ROOT / "site/api-reference").exists():
        pytest.skip("Rendered field association runs after the strict docs build")
    shutil.copytree(ROOT / "site/api-reference", tmp_path / "api-reference")
    path = tmp_path / "api-reference/core_solver/index.html"
    original = path.read_text()
    assert "Minimum allowed dt." in original
    assert "Maximum allowed dt." in original
    changed = original.replace("Minimum allowed dt.", "AUDIT_SWAP_PLACEHOLDER")
    changed = changed.replace("Maximum allowed dt.", "Minimum allowed dt.")
    path.write_text(changed.replace("AUDIT_SWAP_PLACEHOLDER", "Maximum allowed dt."))
    errors = check_render(ROOT, tmp_path)
    assert (
        "Stale source field contract: op_engine.core_solver.DtControllerConfig.dt_min"
        in errors
    )
    assert (
        "Stale source field contract: op_engine.core_solver.DtControllerConfig.dt_max"
        in errors
    )
