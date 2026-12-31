
# Run all default tasks for local development
default: format check pytest mypy docs

# -------------------------------------------------
# Formatting
# -------------------------------------------------

format:
	uv run ruff format --preview

check:
	uv run ruff check --preview --fix


# -------------------------------------------------
# Provider venv + deps (explicit step)
# -------------------------------------------------

# Create/refresh the provider venv and install all deps (including dev group).
# Run this once before running provider pytest/mypy if you aren't using `ci`.
provider-sync:
	cd flepimop2-op_engine && uv venv --clear
	cd flepimop2-op_engine && uv sync --dev


# -------------------------------------------------
# Tests
# -------------------------------------------------

pytest-core:
	uv run pytest --doctest-modules

# Assumes `flepimop2-op_engine/.venv` already exists (run `just provider-sync` or `just ci` first).
pytest-provider: provider-sync
	#!/usr/bin/env bash
	set -euo pipefail
	CORE_DIST="$(mktemp -d)"
	trap 'rm -rf "${CORE_DIST}"' EXIT
	uv run --with build python -m build --wheel --outdir "${CORE_DIST}"
	cd flepimop2-op_engine
	export PATH="${PWD}/.venv/bin:${PATH}"
	export PIP_FIND_LINKS="${CORE_DIST}"
	.venv/bin/python -m pytest --doctest-modules

pytest: pytest-core pytest-provider


# -------------------------------------------------
# Type checking
# -------------------------------------------------

mypy-core:
	uv run mypy --strict src/op_engine

# Assumes `flepimop2-op_engine/.venv` already exists (run `just provider-sync` or `just ci` first).
mypy-provider: provider-sync
	cd flepimop2-op_engine && .venv/bin/python -m mypy --strict src/flepimop2

mypy:
	just mypy-core
	just mypy-provider


# -------------------------------------------------
# CI aggregate
# -------------------------------------------------

ci:
	uv run ruff format --preview --check
	uv run ruff check --preview --no-fix
	just provider-sync
	just pytest
	just mypy
	just citation


# -------------------------------------------------
# Build validations
# -------------------------------------------------

build-check-core:
	rm -rf dist
	uv run --with build --with twine python -m build
	uv run --with twine python -m twine check --strict dist/*
	uv run python scripts/validate_core_artifacts.py dist/*

build-check-provider:
	cd flepimop2-op_engine && rm -rf dist
	cd flepimop2-op_engine && uv run --no-project --with build --with twine python -m build --wheel
	cd flepimop2-op_engine && uv run --no-project --with twine python -m twine check --strict dist/*

build-check: build-check-core build-check-provider

build-test-core:
	#!/usr/bin/env bash
	set -euo pipefail
	CLEANROOM="$(mktemp -d)"
	trap 'rm -rf "${CLEANROOM}"' EXIT
	uv export --only-group dev --no-emit-project --format requirements.txt --no-hashes --output-file "${CLEANROOM}/dev-requirements.txt" >/dev/null
	uv run --with build python -m build --wheel --outdir "${CLEANROOM}/dist"
	uv venv --python "${UV_PYTHON_VERSION:-3.12}" "${CLEANROOM}/venv"
	uv pip install --python "${CLEANROOM}/venv/bin/python" "${CLEANROOM}/dist"/*.whl
	uv pip install --python "${CLEANROOM}/venv/bin/python" -r "${CLEANROOM}/dev-requirements.txt"
	cp pyproject.toml "${CLEANROOM}/pyproject.toml"
	cp -R tests "${CLEANROOM}/tests"
	cp -R scripts "${CLEANROOM}/scripts"
	cp -R examples "${CLEANROOM}/examples"
	mkdir -p "${CLEANROOM}/docs/assets"
	cp -R docs/assets/replay-lifecycle "${CLEANROOM}/docs/assets/"
	mkdir -p "${CLEANROOM}/.github/workflows"
	cp .github/workflows/gh-pages.yaml .github/workflows/release.yaml "${CLEANROOM}/.github/workflows/"
	cp README.md "${CLEANROOM}/README.md"
	mkdir -p "${CLEANROOM}/docs/guides"
	cp docs/guides/*.md "${CLEANROOM}/docs/guides/"
	mkdir -p "${CLEANROOM}/flepimop2-op_engine"
	cp -R flepimop2-op_engine/src flepimop2-op_engine/tests flepimop2-op_engine/examples "${CLEANROOM}/flepimop2-op_engine/"
	cp flepimop2-op_engine/README.md flepimop2-op_engine/pyproject.toml "${CLEANROOM}/flepimop2-op_engine/"
	cp -R benchmarks "${CLEANROOM}/benchmarks"
	cd "${CLEANROOM}"
	"${CLEANROOM}/venv/bin/pytest" --import-mode=importlib tests --quiet --exitfirst

build-test-provider:
	#!/usr/bin/env bash
	set -euo pipefail
	CLEANROOM="$(mktemp -d)"
	trap 'rm -rf "${CLEANROOM}"' EXIT
	cd flepimop2-op_engine
	uv export --only-group dev --no-emit-project --format requirements.txt --no-hashes --output-file "${CLEANROOM}/dev-requirements.txt" >/dev/null
	uv run --no-project --with build python -m build --wheel --outdir "${CLEANROOM}/provider-dist"
	cd ..
	uv run --with build python -m build --wheel --outdir "${CLEANROOM}/core-dist"
	uv venv --python "${UV_PYTHON_VERSION:-3.12}" "${CLEANROOM}/venv"
	uv pip install --python "${CLEANROOM}/venv/bin/python" --resolution lowest-direct --find-links "${CLEANROOM}/core-dist" "${CLEANROOM}/provider-dist"/*.whl
	uv pip install --python "${CLEANROOM}/venv/bin/python" pytest
	cp flepimop2-op_engine/pyproject.toml "${CLEANROOM}/pyproject.toml"
	cp flepimop2-op_engine/README.md "${CLEANROOM}/README.md"
	cp flepimop2-op_engine/LICENSE "${CLEANROOM}/LICENSE"
	cp -R flepimop2-op_engine/src "${CLEANROOM}/src"
	cp -R flepimop2-op_engine/benchmarks "${CLEANROOM}/benchmarks"
	cp -R flepimop2-op_engine/tests "${CLEANROOM}/tests"
	cp -R flepimop2-op_engine/examples "${CLEANROOM}/examples"
	cd "${CLEANROOM}"
	"${CLEANROOM}/venv/bin/pytest" --import-mode=importlib tests/test_config.py tests/test_engine.py --quiet --exitfirst
	uv pip install --python "${CLEANROOM}/venv/bin/python" -r "${CLEANROOM}/dev-requirements.txt"
	export PATH="${CLEANROOM}/venv/bin:${PATH}"
	export PIP_FIND_LINKS="${CLEANROOM}/core-dist"
	export OP_ENGINE_TEST_DIST="${CLEANROOM}/core-dist"
	"${CLEANROOM}/venv/bin/pytest" --import-mode=importlib tests --quiet --exitfirst

build-test: build-test-core build-test-provider

build-all-core: build-check-core build-test-core

build-all-provider: build-check-provider build-test-provider

build-all: build-all-core build-all-provider


# -------------------------------------------------
# Release validation
# -------------------------------------------------

release-check-core:
	uv run python scripts/release_validate.py --scope core

release-validate-core: citation release-check-core build-all-core

release-check: release-check-core

release-validate: release-validate-core


# -------------------------------------------------
# Utilities
# -------------------------------------------------

clean:
	rm -rf site
	rm -f uv.lock
	rm -rf .venv
	rm -rf .*_cache
	rm -f flepimop2-op_engine/uv.lock
	rm -rf flepimop2-op_engine/.venv
	rm -rf flepimop2-op_engine/.*_cache

# Build API reference for the documentation using `mkdocstrings`
api-reference:
    uv run scripts/api-reference.py

# Build the documentation using `mkdocs`
docs: api-reference figures-check
	uv run mkdocs build --verbose --strict
	uv run python -m scripts.check_api_reference
	uv run pytest tests/op_engine/test_api_audit.py -q

# Verify generated vignette inputs and export identity; no plotting dependency.
figures-check:
	uv run python -m examples.illustrate_replicate_ssa --check
	uv run python -m examples.illustrate_replay_lifecycle --check

# Serve the documentation locally using `mkdocs`
serve: api-reference
	uv run mkdocs serve


# Required CPU solver qualification, separate from provider integration checks.
qualify: qualify-numpy qualify-jax qualify-torch qualify-observations qualify-strict

qualify-numpy:
    uv sync --dev
    uv run --no-sync python scripts/qualify_backend.py numpy

qualify-jax:
    uv sync --dev --extra jax
    uv run --no-sync python scripts/qualify_backend.py jax

qualify-torch:
    uv sync --dev
    uv pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
    uv run --no-sync python scripts/qualify_backend.py torch

# Run after the CPU namespaces above; no compiler runtime dependency is introduced.
qualify-observations:
    uv pip install 'op-system @ git+https://github.com/ACCIDDA/op_system.git@38cc97721922597310cf6e2049f206ade224e0be'
    uv run --no-sync python scripts/qualify_backend.py numpy --compiler-contract
    uv run --no-sync python scripts/qualify_backend.py jax --compiler-contract
    uv run --no-sync python scripts/qualify_backend.py torch --compiler-contract


# Larger serial measurements are opt-in; install the benchmark extra first.
benchmark-hierarchical *args:
    uv run --no-sync python -m scripts.benchmark_hierarchical {{args}}

# CFF tools remain isolated from the core/provider runtime environments.
citation:
    uvx --python 3.12 --from cffconvert==2.0.0 cffconvert --validate
    uv run scripts/citation_metadata.py

# Public executable docstrings and documentation without provider setup.
doctest:
	uv run pytest --doctest-modules src/op_engine tests/op_engine/test_documentation.py

example-replicates:
	uv run python examples/replicate_ssa.py

# Bounded CPU standard-conformance slice; strict is only a test dependency.
qualify-strict:
	uv sync --dev --group strict
	uv run --no-sync python scripts/qualify_backend.py strict
