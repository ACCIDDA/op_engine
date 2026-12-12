"""Discover owned public imports and methods without importing optional backends."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import griffe


def discover(root: Path) -> list[dict[str, object]]:
    """Return supported root exports and public module-owned definitions.

    Args:
        root: Checkout or cleanwheel fixture root.

    Returns:
        Import paths, canonical definitions, fields and owned methods.
    """
    rows: list[dict[str, object]] = []
    packages = package_sources(root)
    loader = griffe.GriffeLoader(search_paths=[str(source) for source, _ in packages])
    for source, package in packages:
        model = loader.load(package)
        directory = source.joinpath(*package.split("."))
        for path in sorted(directory.glob("*.py")):
            if path.stem.startswith("_") and path.stem != "__init__":
                continue
            module = model if path.stem == "__init__" else model.members[path.stem]
            names = [str(name) for name in module.exports or ()]
            if package == "op_engine" and path.stem == "__init__":
                names.append("__version__")
            if module.exports is None:
                names = [
                    name
                    for name, member in module.members.items()
                    if not name.startswith("_")
                    and not member.is_alias
                    and not member.is_module
                ]
            for name in sorted(names):
                obj = module.members[name]
                if isinstance(obj, griffe.Alias):
                    obj = obj.final_target
                fields, methods = _layout(obj)
                rows.append({
                    "import": module.path + "." + name,
                    "definition": obj.path,
                    "fields": sorted(fields),
                    "owned_methods": sorted(methods),
                })
    return rows


def _layout(obj: griffe.Object) -> tuple[list[str], list[str]]:
    """Return fields and methods owned by this package, including public bases."""
    fields: list[str] = []
    methods: list[str] = []
    if not obj.is_class:
        return fields, methods
    for name, member in obj.all_members.items():
        item = member.final_target if isinstance(member, griffe.Alias) else member
        if not item.path.startswith(("op_engine.", "flepimop2.engine.op_engine.")) or (
            name == "model_config" or (name.startswith("_") and name != "__call__")
        ):
            continue
        if item.is_function or "property" in item.labels:
            methods.append(name)
        elif item.is_attribute:
            fields.append(name)
    return fields, methods


def package_sources(root: Path) -> list[tuple[Path, str]]:
    """Locate source inputs without importing optional provider runtimes.

    Returns:
        Actual checkout/installed core and the static provider source fixture.

    Raises:
        ValueError: Core source is unavailable.
    """
    core = root / "src"
    if not (core / "op_engine").is_dir():
        spec = importlib.util.find_spec("op_engine")
        if spec is None or spec.origin is None:
            message = "Core source unavailable"
            raise ValueError(message)
        core = Path(spec.origin).resolve().parents[1]
    return [
        (core, "op_engine"),
        (root / "flepimop2-op_engine/src", "flepimop2.engine.op_engine"),
    ]
