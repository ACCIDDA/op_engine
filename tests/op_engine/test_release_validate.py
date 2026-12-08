"""Tests for release-version classification and workflow outputs."""

from __future__ import annotations

import pathlib
import tomllib

import pytest
from packaging.version import Version

from scripts import release_validate
from scripts.release_validate import (
    get_release_tag,
    parse_release_version,
    validate_project_maturity,
    validate_release_tag,
    validate_release_version,
    write_github_outputs,
)


def _project_version(path: pathlib.Path) -> str:
    """Read one declared project version from its package metadata.

    Returns:
        The declared project version.
    """
    metadata = tomllib.loads(path.read_text("utf-8"))
    return str(metadata["project"]["version"])


def _provider_metadata(path: pathlib.Path, core_version: str) -> tuple[str, str]:
    """Read and validate the provider version and exact development core pin.

    Returns:
        The provider version and its exact core dependency.
    """
    metadata = tomllib.loads(path.read_text("utf-8"))
    provider_version = str(metadata["project"]["version"])
    core_dependencies = [
        dependency
        for dependency in metadata["project"]["dependencies"]
        if dependency.startswith("op-engine")
    ]
    assert len(core_dependencies) == 1
    core_dependency = core_dependencies[0]
    dependency_name, separator, pinned_core_version = core_dependency.partition("==")
    assert dependency_name == "op-engine"
    assert separator == "=="
    assert pinned_core_version
    assert core_dependency == f"op-engine=={pinned_core_version}"
    assert Version(provider_version) <= Version(core_version)
    assert Version(pinned_core_version) == Version(core_version)
    return provider_version, core_dependency


@pytest.mark.parametrize(
    "version", ["0.8.0", "1.0.0", "0.9.0a1", "0.9.0b2", "0.9.0rc3"]
)
def test_parse_release_version_accepts_supported_versions(version: str) -> None:
    """Final and explicit pre-release versions are valid release inputs."""
    assert str(parse_release_version(version)) == version


@pytest.mark.parametrize(
    "version",
    ["0.8", "0.8.0.dev1", "0.8.0.post1", "0.8.0+local", "1!0.8.0", "0.8.0-alpha.1"],
)
def test_parse_release_version_rejects_unsupported_versions(version: str) -> None:
    """Development, post, local, epoch, and noncanonical versions are rejected."""
    with pytest.raises(SystemExit, match="Release version"):
        parse_release_version(version)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        (
            "0.8.0",
            {
                "docs-alias": "latest",
                "docs-version": "0.8.0",
                "prerelease": "false",
                "release-phase": "final",
            },
        ),
        (
            "0.9.0rc1",
            {
                "docs-alias": "pre",
                "docs-version": "0.9.0rc1",
                "prerelease": "true",
                "release-phase": "prerelease",
            },
        ),
    ],
)
def test_write_github_outputs_separates_release_phase_from_maturity(
    tmp_path: pathlib.Path,
    version: str,
    expected: dict[str, str],
) -> None:
    """A zero major version is not itself evidence of a pre-release."""
    output_path = tmp_path / "github-output.txt"
    write_github_outputs(version, output_path)
    outputs = dict(
        line.split("=", maxsplit=1)
        for line in output_path.read_text(encoding="utf-8").splitlines()
    )
    assert outputs["version"] == version
    assert outputs["release-scope"] == "core"
    assert outputs["release-tag"] == f"v{version}"
    for key, value in expected.items():
        assert outputs[key] == value
    assert outputs["maturity"] == "alpha"


def test_release_tag_must_match_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """A tag-context validation cannot publish a differently named version."""
    monkeypatch.setenv("GITHUB_REF_TYPE", "tag")
    monkeypatch.setenv("GITHUB_REF_NAME", "v0.8.1")
    with pytest.raises(SystemExit, match="Release tag"):
        validate_release_tag("0.8.0")


def test_provider_release_uses_namespaced_tag() -> None:
    """A delayed provider release cannot collide with the core version tag."""
    assert get_release_tag("0.9.0", "provider") == ("flepimop2-op_engine-v0.9.0")


def test_core_release_allows_provider_to_remain_on_prior_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Core release validation does not require a provider release."""
    monkeypatch.setattr(
        release_validate,
        "get_declared_versions",
        lambda: {
            "pyproject.toml": "0.9.0",
            "flepimop2-op_engine/pyproject.toml": "0.8.0",
        },
    )
    assert validate_release_version("core") == "0.9.0"
    with pytest.raises(SystemExit, match="do not match"):
        validate_release_version("provider")


def test_public_docs_distinguish_release_lifecycle_from_compatible_pair() -> None:
    """Docs must not equate an exact provider pin with simultaneous releases."""
    core_version = _project_version(pathlib.Path("pyproject.toml"))
    root_readme = pathlib.Path("README.md")
    required = {
        root_readme: (
            "independent release lifecycle",
            f"`op-engine=={core_version}`",
        ),
    }
    capabilities = pathlib.Path("docs/guides/capabilities.md")
    core_source = pathlib.Path("src/op_engine")
    # The wheel clean-room fixture copies selected guides but not the core
    # source tree or the complete documentation set. A source distribution or
    # checkout must retain the capabilities guide; an artifact that includes
    # that guide must still receive the same content check.
    if core_source.is_dir() or capabilities.is_file():
        required[capabilities] = (
            "independent release lifecycle",
            "pins the exactly matching `op-engine` version",
        )
    provider = pathlib.Path("flepimop2-op_engine")
    if provider.is_dir():
        provider_version, provider_core_dependency = _provider_metadata(
            provider / "pyproject.toml", core_version
        )

        if Version(provider_version) < Version(core_version):
            # Development state: provider not yet released at this core version.
            required[root_readme] += (
                f"development provider source remains `{provider_version}`",
                f"`{provider_core_dependency}`",
                "source compatibility does not publish a provider release",
            )
            required[provider / "README.md"] = (
                "independent release lifecycles",
                "depends on the exact matching `op-engine` version",
                f"core `op-engine` is `{core_version}`",
                f"development source remains `{provider_version}`",
                f"requires `{provider_core_dependency}`",
                "does not publish a provider release",
            )
        else:
            # Matching source versions do not establish PyPI publication.
            prepared = f"prepared provider is `{provider_version}`"
            if prepared in " ".join(root_readme.read_text("utf-8").split()):
                required[root_readme] += (prepared, "separate workflow")
            else:
                required[root_readme] += (
                    f"published provider is `{provider_version}`",
                )
            required[provider / "README.md"] = (
                "independent release lifecycles",
                "depends on the exact matching `op-engine` version",
            )
    optional_changelogs = (
        pathlib.Path("CHANGELOG.md"),
        pathlib.Path("flepimop2-op_engine/CHANGELOG.md"),
    )
    public_docs = [
        *required,
        *(path for path in optional_changelogs if path.is_file()),
        *pathlib.Path("docs").rglob("*.md"),
    ]
    sources = {path: path.read_text("utf-8") for path in public_docs}
    normalized = {path: " ".join(source.split()) for path, source in sources.items()}

    forbidden = (
        "shares its version",
        "share one release version",
        "shared package version",
        "shared release version",
    )
    for path, source in normalized.items():
        for phrase in forbidden:
            assert phrase not in source.casefold(), (path, phrase)

    for path, phrases in required.items():
        for phrase in phrases:
            assert phrase.casefold() in normalized[path].casefold(), (path, phrase)


def test_release_unit_has_one_matching_maturity() -> None:
    """Core and provider explicitly share a separate Alpha maturity."""
    assert validate_project_maturity() == "alpha"


def test_pages_writers_are_serialized_without_cancellation() -> None:
    """Development and release deployments cannot race or cancel each other."""
    workflow = pathlib.Path(".github/workflows/gh-pages.yaml").read_text("utf-8")
    assert "group: 'op-engine-pages'" in workflow
    assert "cancel-in-progress: false" in workflow
    assert "Require authoritative main for development docs" in workflow


def test_reusable_release_docs_use_the_unified_inputs_context() -> None:
    """A called workflow must not branch on the caller's event name."""
    workflow = pathlib.Path(".github/workflows/gh-pages.yaml").read_text("utf-8")
    assert 'MODE="${INPUT_MODE:-push}"' in workflow
    assert "INPUT_MODE: '${{ inputs.deploy-mode }}'" in workflow
    assert "INPUT_RELEASE_REF: '${{ inputs.release-ref }}'" in workflow
    assert "github.event.inputs.deploy-mode" not in workflow
    assert "github.event.inputs.release-ref" not in workflow
    resolver = workflow.split("      - name: 'Resolve deployment inputs'", maxsplit=1)[
        1
    ].split("      - name: 'Install just'", maxsplit=1)[0]
    assert "'workflow_call'" not in resolver


def test_release_docs_require_exact_ref_before_checkout() -> None:
    """Release deployments reject an empty or mismatched tag before writing."""
    workflow = pathlib.Path(".github/workflows/gh-pages.yaml").read_text("utf-8")
    resolve_index = workflow.index("Resolve deployment inputs")
    checkout_index = workflow.index("Checkout repository")
    assert resolve_index < checkout_index
    assert "Release mode requires an exact v-prefixed release-ref." in workflow
    assert 'CHECKOUT_REF}" != "${EXPECTED_TAG}' in workflow
    assert "git tag --points-at HEAD" in workflow
    assert "already exists; exact versions are immutable" in workflow
    assert "mike set-default" not in workflow
    assert "scripts/docs_deploy.py" in workflow


def test_release_workflow_publishes_only_core_distribution() -> None:
    """The production workflow cannot accidentally publish the provider."""
    workflow = pathlib.Path(".github/workflows/release.yaml").read_text("utf-8")
    assert "Build core release artifacts" in workflow
    assert "packages-dir: 'dist'" in workflow
    assert "release-scope:" not in workflow
    assert "Publish flepimop2-op_engine" not in workflow
    assert "flepimop2-op-engine-dist" not in workflow
    assert "just build-all-core" in workflow
    assert "--scope core" in workflow
    assert 'release create "${RELEASE_TAG}"' in workflow
    assert "scripts/validate_core_artifacts.py" in workflow


def test_provider_release_workflow_publishes_only_provider_distribution() -> None:
    """The provider workflow cannot accidentally publish the core."""
    workflow = pathlib.Path(".github/workflows/release-provider.yaml").read_text(
        "utf-8"
    )
    assert "Build provider release artifacts" in workflow
    assert "flepimop2-op-engine-dist" in workflow
    assert "Publish flepimop2_op_engine" in workflow
    assert "just build-all-provider" in workflow
    assert "--scope provider" in workflow
    assert 'release create "${RELEASE_TAG}"' in workflow
    assert "validate_core_artifacts" not in workflow
    assert "--scope core" not in workflow
    assert "name: 'op-engine-dist'" not in workflow
