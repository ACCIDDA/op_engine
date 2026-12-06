"""Measure fixed native ensembles in fresh, bounded, explicitly chosen workers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import resource
import subprocess  # noqa: S404
import sys
import time
from itertools import product
from pathlib import Path


def _positive(value: str) -> int:
    result = int(value)
    if result < 1:
        msg = "sizes and repeats must be positive"
        raise argparse.ArgumentTypeError(msg)
    return result


def _worker(args: argparse.Namespace) -> dict[str, object]:
    start = time.perf_counter()
    from benchmarks.native_ensemble import measure  # noqa: PLC0415

    if args.execution == "adaptive-profile":
        from benchmarks.native_adaptive import profile_adaptive  # noqa: PLC0415

        row = profile_adaptive(
            args.backends[0], args.sizes[0], args.methods[0], args.repeats
        )
    else:
        row = measure(args.backends[0], args.sizes[0], args.methods[0], args.repeats)
    row["execution"] = args.execution
    root = Path(__file__).resolve().parents[1]
    files = (
        "scripts/benchmark_native_ensemble.py",
        "benchmarks/native_ensemble.py",
        "benchmarks/native_adaptive.py",
        "src/op_engine/core_solver.py",
        "src/op_engine/_runge_kutta.py",
        "src/op_engine/model_core.py",
    )
    row.update(
        {
            "source_sha256": {
                name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                for name in files
            },
            "op_engine_version": importlib.metadata.version("op-engine"),
            "numpy_version": importlib.metadata.version("numpy"),
            "python": sys.version.split()[0],
            "cpu_model": next(
                (
                    line.split(":", 1)[1].strip()
                    for line in Path("/proc/cpuinfo")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.startswith("model name")
                ),
                platform.processor(),
            )
            if Path("/proc/cpuinfo").exists()
            else platform.processor(),
            "machine": platform.machine(),
            "peak_process_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / (1024**2 if sys.platform == "darwin" else 1024),
            "rss_contract": "Whole worker high-water mark including imports/validation",
            "worker_seconds": time.perf_counter() - start,
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
            },
        }
    )
    return row


def _isolated(
    backend: str, size: int, method: str, args: argparse.Namespace
) -> dict[str, object]:
    command = [
        sys.executable,
        "-m",
        "scripts.benchmark_native_ensemble",
        "--worker",
        "--backends",
        backend,
        "--sizes",
        str(size),
        "--methods",
        method,
        "--repeats",
        str(args.repeats),
        "--execution",
        args.execution,
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "JAX_PLATFORMS": "cpu",
            "JAX_ENABLE_COMPILATION_CACHE": "false",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )
    case = {"backend": backend, "size": size, "method": method}
    process_start = time.perf_counter()
    try:
        process = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=args.timeout,
            env=environment,
        )
    except subprocess.TimeoutExpired as error:
        return {
            **case,
            "status": "timeout",
            "censored": True,
            "timeout_seconds": args.timeout,
            "timing_result": None,
            "stdout": (error.stdout or b"").decode(errors="replace"),
            "stderr": (error.stderr or b"").decode(errors="replace"),
        }
    if process.returncode:
        return {
            **case,
            "status": "error",
            "returncode": process.returncode,
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
    try:
        row = json.loads(process.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        return {
            **case,
            "status": "error",
            "error": str(error),
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
    if not isinstance(row, dict) or row.get("status") != "success":
        return {
            **case,
            "status": "error",
            "stdout": process.stdout,
            "stderr": process.stderr,
        }
    return {
        **row,
        "timeout_seconds": args.timeout,
        "subprocess_wall_seconds": time.perf_counter() - process_start,
    }


def main(argv: list[str] | None = None) -> int:
    """Write complete, failed or censored rows without performance thresholds.

    Returns:
        Nonzero for invalid configuration or a failed required case.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["numpy", "jax", "torch", "cupy"],
        default=["numpy"],
    )
    parser.add_argument("--sizes", nargs="+", type=_positive, default=[1, 16])
    parser.add_argument(
        "--methods", nargs="+", choices=["rk4", "dopri5"], default=["dopri5"]
    )
    parser.add_argument(
        "--execution", choices=["fixed", "adaptive-profile"], default="fixed"
    )
    parser.add_argument("--repeats", type=_positive, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-success", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("timeout must be finite and positive")
    if args.output is not None and args.output.exists():
        parser.error("output already exists; retain it and choose a new path")
    if args.execution == "adaptive-profile" and "cupy" in args.backends:
        parser.error("adaptive profiling is CPU-only; CuPy is a fixed-recipe option")
    if args.worker:
        print(json.dumps(_worker(args), allow_nan=False))
        return 0
    rows = [
        _isolated(backend, size, method, args)
        for backend, size, method in product(args.backends, args.sizes, args.methods)
    ]
    text = "\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    return int(args.require_success and any(row["status"] != "success" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
