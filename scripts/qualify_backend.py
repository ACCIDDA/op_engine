"""Run required CPU solver qualification and reject absent or skipped cases."""

from __future__ import annotations

import argparse
import importlib
import subprocess  # noqa: S404
import sys
import tempfile
import xml.etree.ElementTree as ET  # noqa: S405
from pathlib import Path


def main() -> int:
    """Execute the selected backend's mandatory numerical contracts.

    Returns:
        Zero only after selected tests execute successfully without skips.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["numpy", "jax", "torch", "strict"])
    contracts = parser.add_mutually_exclusive_group()
    contracts.add_argument(
        "--sdirk-jvp",
        action="store_true",
        help="Require full-state JVP-only nonlinear stage integration contracts",
    )
    contracts.add_argument(
        "--linear-operators",
        action="store_true",
        help="Require native actions and the selected eager operator contract",
    )
    contracts.add_argument(
        "--compiler-contract",
        action="store_true",
        help="Qualify the separately installed pinned compiler observation contract",
    )
    contracts.add_argument(
        "--diffrax",
        action="store_true",
        help="Require the optional current-compiler Diffrax CPU adapter contract",
    )
    contracts.add_argument(
        "--torch-compile",
        action="store_true",
        help="Require the separately qualified CPU fullgraph Inductor adapter",
    )
    args = parser.parse_args()
    if args.backend == "strict" and any((
        args.sdirk_jvp,
        args.linear_operators,
        args.compiler_contract,
        args.diffrax,
        args.torch_compile,
    )):
        parser.error("strict qualification is limited to fixed explicit kernels")
    if args.torch_compile and args.backend != "torch":
        parser.error("--torch-compile requires the torch backend")
    if args.diffrax and args.backend != "jax":
        parser.error("--diffrax requires the jax backend")
    try:
        module = importlib.import_module(
            "array_api_strict" if args.backend == "strict" else args.backend
        )
    except ImportError:
        print(
            f"Required backend {args.backend!r} is missing; "
            f"run just qualify-{args.backend}",
            file=sys.stderr,
        )
        return 1
    if args.diffrax:
        for name in ["diffrax", "op_system"]:
            importlib.import_module(name)
    print(
        f"Qualifying {args.backend} {module.__version__} "
        f"on Python {sys.version.split()[0]}",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="op-engine-qualification-") as directory:
        report = Path(directory) / "results.xml"
        files = (
            ["tests/op_engine/test_sdirk_jvp.py"]
            if args.sdirk_jvp
            else [
                "tests/op_engine/test_linear_operator.py",
                *(
                    [
                        "tests/op_engine/test_scipy_operator.py",
                        "tests/op_engine/test_sparse_arrays.py",
                        "tests/op_engine/test_numpy_newton_krylov.py",
                    ]
                    if args.backend == "numpy"
                    else []
                ),
            ]
            if args.linear_operators
            else [
                "tests/op_engine/test_jax_diffrax.py",
                "tests/op_engine/test_jax_fitted_origin.py",
                "tests/op_engine/test_documented_guides.py::test_diffrax_guide_jax",
            ]
            if args.diffrax
            else [
                "tests/op_engine/test_torch_loop.py",
                "tests/op_engine/test_torch_requested_rows.py",
                "tests/op_engine/test_documented_guides.py::test_torch_registration_guide",
            ]
            if args.torch_compile
            else [
                "tests/op_engine/test_compiled_observations.py",
                *(
                    [
                        "tests/op_engine/test_documented_guides.py::test_compiler_guide_numpy",
                        "tests/op_engine/test_documented_guides.py::test_steady_compiler_guide_numpy",
                    ]
                    if args.backend == "numpy"
                    else []
                ),
                "tests/op_engine/test_compiled_forcing.py",
                "tests/op_engine/test_compiled_sensitivities.py",
                "tests/op_engine/test_equilibrium_stability.py",
            ]
            if args.compiler_contract
            else [
                "tests/op_engine/test_backend_qualification.py",
                "tests/op_engine/test_adaptive_control.py",
                *(
                    [
                        "tests/op_engine/test_documented_guides.py::" + name
                        for name in (
                            "test_nonlinear_guide_numpy",
                            "test_random_stream_guide_numpy",
                            "test_bounded_thinning_guide_numpy",
                            "test_steady_state_guide_numpy",
                            "test_solver_methods_complete_groups_numpy",
                            "test_portable_rhs_guide_numpy",
                            "test_reference_annotation_example_numpy",
                        )
                    ]
                    if args.backend == "numpy"
                    else [
                        "tests/op_engine/test_documented_guides.py::test_backend_guides_jax",
                        "tests/op_engine/test_documented_guides.py::test_steady_batched_guide_jax",
                    ]
                    if args.backend == "jax"
                    else []
                ),
                "tests/op_engine/test_native_ensemble.py",
                "tests/op_engine/test_sensitivities.py",
                "tests/op_engine/test_explicit_forcing.py",
                "tests/op_engine/test_fixed_scan.py",
                "tests/op_engine/test_implicit_fixed_scan.py",
                "tests/op_engine/test_impulses.py",
                "tests/op_engine/test_operator_precision.py",
                "tests/op_engine/test_linear_operator.py",
                "tests/op_engine/test_sdirk_jvp.py",
                "tests/op_engine/test_nonlinear_solver.py",
                "tests/op_engine/test_hierarchical_ode.py",
                "tests/op_engine/test_observations.py",
                "tests/op_engine/test_crossing_times.py",
                "tests/op_engine/test_observation_reductions.py",
                "tests/op_engine/test_random_streams.py",
                "tests/op_engine/test_state_diagnostics.py",
                *(
                    [
                        "tests/op_engine/test_numpy_event_update.py",
                        "tests/op_engine/test_scipy_operator.py",
                        "tests/op_engine/test_sparse_arrays.py",
                        "tests/op_engine/test_numpy_newton_krylov.py",
                    ]
                    if args.backend == "numpy"
                    else []
                ),
                *(
                    [
                        "tests/op_engine/test_array_namespace.py",
                        "tests/op_engine/test_model_core_autograd.py",
                    ]
                    if args.backend == "torch"
                    else []
                ),
            ]
        )
        if args.backend == "strict":
            files = ["tests/op_engine/test_array_api_strict.py"]
        process = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pytest",
                *files,
                "-k",
                args.backend,
                "-q",
                "--tb=short",
                f"--junitxml={report}",
            ],
            check=False,
        )
        if process.returncode:
            return process.returncode
        cases = ET.parse(report).findall(".//testcase")  # noqa: S314
        if not cases or any(case.find("skipped") is not None for case in cases):
            print(
                "Backend qualification must execute selected tests with zero skips",
                file=sys.stderr,
            )
            return 1
        print(f"Qualified {args.backend}: {len(cases)} tests, zero skips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
