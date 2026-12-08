"""Check release scope, artifact and publication permission boundaries."""

from pathlib import Path

import yaml  # type: ignore[import-untyped]


def test_release_scopes_keep_publication_independent() -> None:
    """One trusted workflow selects exactly one isolated distribution pipeline."""
    workflow = yaml.safe_load(
        Path(".github/workflows/release.yaml").read_text(encoding="utf-8")
    )
    assert workflow["permissions"] == {"contents": "read"}
    inputs = workflow["on"]["workflow_dispatch"]["inputs"]
    assert inputs["release-scope"]["required"] is True
    assert inputs["release-scope"]["options"] == ["core", "provider"]
    jobs = workflow["jobs"]
    assert jobs["validate"]["if"] == "${{ inputs.release-scope == 'core' }}"
    assert (
        jobs["validate-provider"]["if"] == "${{ inputs.release-scope == 'provider' }}"
    )
    for scope, validation, publish, release, artifact in [
        ("core", "validate", "publish-core", "create-github-release", "op-engine-dist"),
        (
            "provider",
            "validate-provider",
            "publish-provider",
            "create-provider-release",
            "flepimop2-op-engine-dist",
        ),
    ]:
        steps = jobs[validation]["steps"]
        guard = next(s for s in steps if s["name"].startswith("Require authoritative"))
        assert "inputs.publish-target == 'pypi'" in guard["if"]
        assert "inputs.create-github-release" in guard["if"]
        assert "GITHUB_REF_NAME" in guard["run"]
        assert "git rev-parse HEAD" in guard["run"]
        assert "origin/${DEFAULT_BRANCH}" in guard["run"]
        assert f"just build-all-{scope}" in str(steps)
        assert f"--scope {scope}" in str(steps)
        assert jobs[publish]["needs"] == [validation]
        assert jobs[publish]["permissions"] == {"id-token": "write"}
        assert "environment" not in jobs[publish]
        download = next(
            s
            for s in jobs[publish]["steps"]
            if "download-artifact" in s.get("uses", "")
        )
        assert download["with"]["name"] == artifact
        upload = next(s for s in steps if "upload-artifact" in s.get("uses", ""))
        assert upload["with"]["name"] == artifact
        expected_dir = "op_engine" if scope == "core" else "flepimop2_op_engine"
        assert upload["with"]["path"] == f"release-dist/{expected_dir}/*"
        assert jobs[release]["needs"] == [validation, publish]
        assert f"needs.{validation}.result == 'success'" in jobs[release]["if"]
        assert f"needs.{publish}.result == 'success'" in jobs[release]["if"]
        assert jobs[release]["permissions"] == {"contents": "write"}
        assert (
            jobs[release]["steps"][0]["env"]["RELEASE_TAG"]
            == f"${{{{ needs.{validation}.outputs.release-tag }}}}"
        )
    assert jobs["deploy-docs"]["needs"] == ["validate", "create-github-release"]
    reject = jobs["validate-provider"]["steps"][0]
    assert reject["if"] == "${{ inputs.deploy-docs }}"
    assert "exit 1" in reject["run"]
    assert not Path(".github/workflows/release-provider.yaml").exists()
