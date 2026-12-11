#!/usr/bin/env python3
"""Compares the API the extension registers with the pinned upstream docs.

The registered surface comes from ``smoke_test/api_dump.gd``, which must be run
first with the extension built::

    cd rust/voxel-gdext/smoke_test
    godot --headless --path . --script api_dump.gd -- /tmp/api_dump.json
    python3 ../api/compare_upstream.py /tmp/api_dump.json

Names of methods, parameters, properties, signals and constants are compared,
plus argument, return and property types, and the setter and getter names each
upstream property declares: a script written against upstream calls them. The reference is the
``doc/classes/*.xml`` of the upstream commit recorded in ``port_status.json``,
read from the local git object database. With ``--strict`` the exit status is
non-zero when anything differs, so the report can gate a change.

This is a development tool. The committed status record is
``port_status.json``; this script only tells which pinned names are still
absent or declared differently.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

API_DIR = Path(__file__).resolve().parent
REPOSITORY = API_DIR.parents[2]
MANIFEST = API_DIR / "port_status.json"

# `type_string()` reports a `void` return, and an untyped Variant, as NIL.
VOID = "Nil"
VARIANT = "Variant"

# Registered names standing in for an upstream parameter name that Rust
# cannot spell: gdext takes argument names from Rust identifiers, and has no
# attribute to rename one.
PARAMETER_ALIASES = {"box": {"box_"}}

# Upstream base classes whose subclasses the port registers as siblings,
# because gdext classes cannot inherit each other. Where upstream declares the
# base, any of these registered types satisfies the declaration.
SUBCLASS_EQUIVALENTS = {
    "VoxelTool": {"VoxelToolBuffer", "VoxelToolTerrain", "VoxelToolLodTerrain"},
    "VoxelBlockyLibraryBase": {"VoxelBlockyLibrary"},
    # The builtin FastNoiseLite cannot be subclassed, so the port registers its
    # own extension of it.
    "FastNoiseLite": {"ZN_FastNoiseLite"},
}

# Members declared with a typed array upstream that the port takes as an
# untyped one: gdext rejects the untyped literals GDScript passes, so `[]` and
# `[material]` would fail to convert. Counted apart from real differences.
UNTYPED_ARRAYS = {
    ("VoxelMesher", "build_mesh"),
    ("VoxelMesherBlocky", "build_mesh"),
    ("VoxelMesherCubes", "build_mesh"),
    ("VoxelMesherTransvoxel", "build_mesh"),
}

# Upstream members typed with a base class that registered subclasses cannot
# stand in for: the port's classes are all direct engine subclasses, so no
# registered type accepts every subclass the base accepts upstream. These are
# counted apart from real differences.
UNTYPABLE_BASES = {
    "VoxelBlockyLibrary": {"add_model", "get_model", "models"},
    "VoxelMesherBlocky": {"library"},
    "VoxelInstanceLibraryItem": {"generator"},
    "VoxelBlockyType": {"get_rotation_attribute"},
    "VoxelLodTerrain": {
        "get_normalmap_generator_override",
        "set_normalmap_generator_override",
    },
    "VoxelNode": {"generator", "mesher", "stream"},
}


def pinned_commit() -> str:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return manifest["upstream"]["commit"]


def git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        check=True,
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
    )
    return result.stdout


def upstream_classes(commit: str) -> dict[str, ET.Element]:
    names = git("ls-tree", "--name-only", commit, "doc/classes/").splitlines()
    classes: dict[str, ET.Element] = {}
    for path in names:
        if not path.endswith(".xml"):
            continue
        root = ET.fromstring(git("show", f"{commit}:{path}"))
        classes[root.attrib["name"]] = root
    return classes


def upstream_return_type(method: ET.Element) -> str:
    node = method.find("return")
    if node is None or node.attrib["type"] == "void":
        return VOID
    return node.attrib["type"]


def upstream_surface(root: ET.Element) -> dict[str, dict]:
    surface: dict[str, dict] = {
        "methods": {},
        "properties": {},
        "accessors": {},
        "signals": {},
        "constants": {},
    }
    for method in root.iter("method"):
        if method.attrib.get("qualifier") == "vararg":
            continue
        params = sorted(method.findall("param"), key=lambda param: int(param.attrib["index"]))
        # Names Godot invents for unnamed parameters carry no contract.
        surface["methods"][method.attrib["name"]] = {
            "args": [
                ""
                if param.attrib["name"].startswith("_unnamed_arg")
                else param.attrib["name"]
                for param in params
            ],
            "arg_types": [param.attrib["type"] for param in params],
            "return": upstream_return_type(method),
        }
    for member in root.iter("member"):
        surface["properties"][member.attrib["name"]] = member.attrib["type"]
        # A property declares the methods Godot calls for it; empty when the
        # member is a plain variable.
        accessors = tuple(
            member.attrib[kind] for kind in ("setter", "getter") if member.attrib.get(kind)
        )
        if accessors:
            surface["accessors"][member.attrib["name"]] = accessors
    for signal in root.iter("signal"):
        surface["signals"][signal.attrib["name"]] = [
            param.attrib["name"]
            for param in sorted(
                signal.findall("param"), key=lambda param: int(param.attrib["index"])
            )
        ]
    for constant in root.iter("constant"):
        surface["constants"][constant.attrib["name"]] = constant.attrib.get("value")
    return surface


def types_match(registered: str, upstream: str) -> bool:
    """Whether a registered type satisfies an upstream declaration."""
    if registered == upstream:
        return True
    if upstream == VARIANT:
        # gdext registers an untyped Variant as NIL.
        return registered in (VARIANT, VOID)
    if upstream.endswith("[]") and registered.endswith("[]"):
        return types_match(registered[:-2], upstream[:-2])
    if upstream == "Nil":
        # A value returned where upstream returns nothing is harmless.
        return True
    return registered in SUBCLASS_EQUIVALENTS.get(upstream, ())


def args_match(args: list, spec_args: list) -> bool:
    if len(args) != len(spec_args):
        return False
    for have, want in zip(args, spec_args):
        if not want or have == want or have in PARAMETER_ALIASES.get(want, ()):
            continue
        return False
    return True


def registered_params(entry: dict | list) -> tuple[list, list | None]:
    """Older dumps only stored argument names; accept both layouts."""
    if isinstance(entry, list):
        return entry, None
    return entry["args"], entry.get("arg_types")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dump", type=Path, help="JSON written by api_dump.gd")
    parser.add_argument(
        "--commit",
        default=None,
        help="upstream commit to compare with (default: the manifest pin)",
    )
    parser.add_argument(
        "--class", dest="only", action="append", default=[], help="limit to these classes"
    )
    parser.add_argument("--strict", action="store_true", help="fail when anything differs")
    arguments = parser.parse_args()

    commit = arguments.commit or pinned_commit()
    # Accept a ref such as `upstream/master`.
    resolved = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}"],
        capture_output=True,
        text=True,
        cwd=REPOSITORY,
    )
    if resolved.returncode == 0 and resolved.stdout.strip():
        commit = resolved.stdout.strip()
    dump = json.loads(arguments.dump.read_text(encoding="utf-8"))
    registered = {name: value for name, value in dump.items() if name != "_unregistered"}
    upstream = upstream_classes(commit)

    totals = {
        "methods": 0,
        "properties": 0,
        "accessors": 0,
        "signals": 0,
        "constants": 0,
    }
    missing = {
        "methods": 0,
        "properties": 0,
        "accessors": 0,
        "signals": 0,
        "constants": 0,
    }
    differing = 0
    untypable = 0

    def differs(member: str) -> bool:
        """Count the difference unless a sibling base class forces it."""
        nonlocal untypable
        if member in UNTYPABLE_BASES.get(name, ()):
            untypable += 1
            return False
        return True

    for name in sorted(upstream):
        if arguments.only and name not in arguments.only:
            continue
        expected = upstream_surface(upstream[name])
        for kind in totals:
            if kind == "accessors":
                # Individual setter and getter names.
                totals[kind] += sum(len(names) for names in expected[kind].values())
            else:
                totals[kind] += len(expected[kind])
        if name not in registered:
            # An unregistered class misses its accessors with its properties.
            for kind in missing:
                if kind != "accessors":
                    missing[kind] += len(expected[kind])
            print(
                f"{name}: UNREGISTERED "
                f"({len(expected['methods'])} methods, {len(expected['properties'])} properties)"
            )
            continue
        actual = registered[name]
        actual_properties = actual["properties"]
        lines: list[str] = []
        for method, spec in sorted(expected["methods"].items()):
            found = actual["methods"].get(method)
            if found is None:
                lines.append(
                    f"  method   {method}({', '.join(spec['args'])}) -> {spec['return']}"
                )
                missing["methods"] += 1
                continue
            args, arg_types = registered_params(found)
            if not args_match(args, spec["args"]):
                lines.append(
                    f"  params   {method}: upstream ({', '.join(spec['args'])})"
                    f" vs registered ({', '.join(args)})"
                )
                differing += 1
            untyped_array = (name, method) in UNTYPED_ARRAYS and arg_types is not None and all(
                have == want or (want.endswith("[]") and have == "Array")
                for have, want in zip(arg_types, spec["arg_types"])
            )
            if arg_types is not None and not untyped_array and not all(
                types_match(have, want) for have, want in zip(arg_types, spec["arg_types"])
            ):
                lines.append(
                    f"  argtypes {method}: upstream ({', '.join(spec['arg_types'])})"
                    f" vs registered ({', '.join(arg_types)})"
                )
                differing += differs(method)
            if isinstance(found, dict) and not types_match(found["return"], spec["return"]):
                lines.append(
                    f"  returns  {method}: upstream {spec['return']}"
                    f" vs registered {found['return']}"
                )
                differing += differs(method)
        for member, member_type in sorted(expected["properties"].items()):
            if member not in actual_properties:
                lines.append(f"  property {member}: {member_type}")
                missing["properties"] += 1
            elif not types_match(actual_properties[member], member_type):
                lines.append(
                    f"  proptype {member}: upstream {member_type}"
                    f" vs registered {actual_properties[member]}"
                )
                differing += differs(member)
            # A missing property takes its accessors with it; they are only
            # worth a line when the property is there under other names.
            if member in actual_properties:
                for accessor in expected["accessors"].get(member, ()):
                    if accessor not in actual["methods"]:
                        lines.append(f"  accessor {member}: upstream {accessor} not registered")
                        missing["accessors"] += 1
        for signal in sorted(expected["signals"]):
            if signal not in actual["signals"]:
                lines.append(f"   signal  {signal}")
                missing["signals"] += 1
        for constant, value in sorted(expected["constants"].items()):
            if constant not in actual["constants"]:
                lines.append(f"  constant {constant} = {value}")
                missing["constants"] += 1
            elif str(actual["constants"][constant]) != value:
                lines.append(
                    f"  constval {constant}: upstream {value}"
                    f" vs registered {actual['constants'][constant]}"
                )
                differing += 1
        if lines:
            print(f"{name}:")
            print("\n".join(lines))

    print()
    print(
        f"upstream {commit[:9]}: {len(upstream)} classes, {totals['methods']} methods, "
        f"{totals['properties']} properties, {totals['accessors']} property accessors, "
        f"{totals['signals']} signals, {totals['constants']} constants"
    )
    print(
        f"missing: {missing['methods']} methods, {missing['properties']} properties, "
        f"{missing['accessors']} accessors of present properties, "
        f"{missing['signals']} signals, {missing['constants']} constants; "
        f"{differing} declarations differ, {untypable} cannot match because"
        " registered classes are siblings"
    )
    return 1 if arguments.strict and (any(missing.values()) or differing) else 0


if __name__ == "__main__":
    sys.exit(main())
