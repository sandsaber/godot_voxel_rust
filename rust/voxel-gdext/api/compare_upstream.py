#!/usr/bin/env python3
"""Compares the API the extension registers with the pinned upstream docs.

The registered surface comes from ``smoke_test/api_dump.gd``, which must be run
first with the extension built::

    cd rust/voxel-gdext/smoke_test
    godot --headless --path . --script api_dump.gd -- /tmp/api_dump.json
    python3 ../api/compare_upstream.py /tmp/api_dump.json

Names of methods, parameters, properties, signals and constants are compared,
plus argument, return and property types, and the setter and getter names each
upstream property declares: a script written against upstream calls them. The
reference is the ``doc/classes/*.xml`` of the upstream commit recorded in
``port_status.json``, read from the local git object database. How the editor
presents the properties and what a fresh instance answers for each are
compared with upstream's registration and documentation too. With ``--strict``
the exit status is non-zero when anything differs, so the report can gate a
change.

This is a development tool. The committed status record is
``port_status.json``; this script only tells which pinned names are still
absent or declared differently.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from upstream_properties import upstream_properties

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
    # So do the blocky models' collision boxes, a type's attributes and a
    # type library's types.
    ("VoxelBlockyModel", "collision_aabbs"),
    ("VoxelBlockyModelCube", "collision_aabbs"),
    ("VoxelBlockyModelEmpty", "collision_aabbs"),
    ("VoxelBlockyModelFluid", "collision_aabbs"),
    ("VoxelBlockyModelMesh", "collision_aabbs"),
    ("VoxelBlockyLibrary", "models"),
    ("VoxelBlockyType", "attributes"),
    ("VoxelBlockyTypeLibrary", "types"),
    # So does the list of a multimesh item's collider groups; the getter
    # answers a typed one.
    ("VoxelInstanceLibraryMultiMeshItem", "set_collider_group_names"),
}

# Upstream members typed with a base class that registered subclasses cannot
# stand in for: the port's classes are all direct engine subclasses, so no
# registered type accepts every subclass the base accepts upstream. These are
# counted apart from real differences. Each takes a `Resource` and checks the
# class instead.
UNTYPABLE_BASES = {
    "VoxelBlockyLibrary": {"add_model", "get_model", "get_model_index_from_resource_name"},
    "VoxelBlockyType": {
        "base_model",
        "get_attributes",
        "get_base_model",
        "get_rotation_attribute",
        "set_variant_model",
    },
    "VoxelBlockyTypeLibrary": {"get_types"},
    "VoxelGeneratorNoise": {"noise", "get_noise", "set_noise"},
    # `Curve` and the port's `ZN_Curve` are both taken.
    "VoxelGeneratorNoise2D": {"noise", "get_noise", "set_noise", "curve", "get_curve", "set_curve"},
    "VoxelInstanceLibrary": {
        "_selected_item",
        "_get_selected_item",
        "_set_selected_item",
        "add_item",
        "get_item",
        "remove_item",
        "find_item_by_name",
    },
    "VoxelInstanceLibraryItem": {"generator"},
    "VoxelInstanceLibraryMultiMeshItem": {"generator"},
    "VoxelInstanceLibrarySceneItem": {"generator"},
    "VoxelLodTerrain": {
        "get_normalmap_generator_override",
        "set_normalmap_generator_override",
    },
    "VoxelMesherBlocky": {"library"},
    "VoxelNode": {"generator", "mesher", "stream"},
    "VoxelTerrain": {"generator", "mesher", "stream"},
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


def git_batch(objects: list[str]) -> bytes:
    """The contents of git `objects`, in order, in one `git cat-file --batch`."""
    result = subprocess.run(
        ["git", "cat-file", "--batch"],
        input=("\n".join(objects) + "\n").encode(),
        check=True,
        capture_output=True,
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


def upstream_ancestors(name: str, classes: dict[str, ET.Element]) -> list[str]:
    """The module's own classes `name` inherits from, the root first."""
    chain, current = [], name
    while current in classes and current not in chain:
        chain.append(current)
        current = classes[current].attrib.get("inherits", "")
    return chain[::-1]


# Godot's `PropertyUsageFlags` and `PropertyHint` values.
USAGE_STORAGE, USAGE_EDITOR = 1 << 1, 1 << 2
HINT_ARRAY_TYPE, HINT_TYPE_STRING = 31, 23


def expected_usage(upstream: str) -> tuple[bool, bool]:
    """(saved, shown) of an upstream `PROPERTY_USAGE_*` expression."""
    tokens = upstream.split("|")
    # NO_EDITOR is STORAGE | INTERNAL: saved, and hidden from the inspector.
    saved = "STORAGE" in tokens or "NO_EDITOR" in tokens or "DEFAULT" in tokens
    shown = "EDITOR" in tokens or "DEFAULT" in tokens
    return saved, shown


def hints_agree(hint: str, hint_string: str, found: dict, upstream: str) -> str | None:
    """Why a registered hint differs from upstream's, or None when they agree.

    Godot 4.3+ types arrays as `TYPE_STRING "16:"` (an element's builtin type) or
    `"24/17:Mesh"` (its class), which is what upstream's `ARRAY_TYPE` says.
    """
    have_hint, have_string = found["hint"], found["hint_string"]
    if upstream == "ARRAY_TYPE":
        tail = have_string.rsplit(":", 1)[-1]
        agrees = have_hint in ("ARRAY_TYPE", "TYPE_STRING") and (
            tail == hint_string or hint_string.isdigit() and have_string.startswith(hint_string + ":")
        )
        return None if agrees else f'{upstream} "{hint_string}"'
    if found["type"].startswith("Packed") and have_hint == "TYPE_STRING":
        return None
    if have_hint == hint and have_string == hint_string:
        return None
    return f'{hint or "none"} "{hint_string}"'


def compare_inspector_layout(
    classes: dict[str, ET.Element], registered: dict, commit: str, only: list[str]
) -> dict[str, int]:
    """How the editor presents each property, against upstream's registration:
    whether it is saved and shown, its order, its group and its hint."""
    declared = upstream_properties(commit, git, git_batch)
    report = {"compared": 0, "usage": 0, "order": 0, "groups": 0, "hints": 0, "generic": 0}
    generic: dict[str, list[str]] = {}

    def states(hint_string: str) -> list[str]:
        return [part.strip() for part in hint_string.split(",") if part.strip()]

    def statable(hint_string: str) -> bool:
        """Whether the port can name upstream's classes as a hint. The module's
        base classes have their concrete classes registered as siblings here, so
        naming one would keep the editor from offering them; a class the port
        lacks cannot be named either."""
        for name in states(hint_string):
            if name not in classes:
                continue  # an engine class
            derived = any(c.attrib.get("inherits") == name for c in classes.values())
            if derived or name not in registered:
                return False
        return True

    for name in sorted(classes):
        if (only and name not in only) or name not in registered:
            continue
        found = registered[name]
        if "property_order" not in found or "property_info" not in found:
            continue  # a dump from before these were recorded
        order, info = found["property_order"], found["property_info"]
        expected: dict[str, dict] = {}
        for ancestor in upstream_ancestors(name, classes):
            for prop in declared.get(ancestor, {}).get("properties", []):
                expected.setdefault(prop["name"], prop)
        present = [n for n in order if n in expected]
        lines: list[str] = []
        for prop in expected.values():
            found_info = info.get(prop["name"])
            if found_info is None:
                continue
            report["compared"] += 1
            want_saved, want_shown = expected_usage(prop.get("usage", "DEFAULT"))
            have = int(found_info["usage"])
            if (bool(have & USAGE_STORAGE), bool(have & USAGE_EDITOR)) != (want_saved, want_shown):
                lines.append(
                    f"  usage    {prop['name']}: upstream {'saved' if want_saved else 'unsaved'}"
                    f" and {'shown' if want_shown else 'hidden'}, registered usage {have}"
                )
                report["usage"] += 1
            why = hints_agree(
                prop.get("hint", "NONE"), prop.get("hint_string", ""), found_info, prop.get("hint", "NONE")
            )
            if why:
                untyped_array = (
                    prop.get("hint") == "ARRAY_TYPE" and (name, prop["name"]) in UNTYPED_ARRAYS
                )
                if (prop.get("hint") in ("RESOURCE_TYPE", "ARRAY_TYPE") and not statable(
                    prop.get("hint_string", "")
                )) or untyped_array:
                    generic.setdefault(prop.get("hint_string", ""), []).append(f"{name}.{prop['name']}")
                    report["generic"] += 1
                else:
                    lines.append(f"  hint     {prop['name']}: upstream {why}")
                    report["hints"] += 1
        if present != [n for n in expected if n in present]:
            lines.append(f"  order    {', '.join(n for n in expected if n in present)}")
            report["order"] += 1
        # A group reaches until the next one begins, on both sides.
        port_groups, current = {}, None
        for entry in order:
            if info.get(entry, {}).get("type") == "Nil":
                current = entry
            else:
                port_groups[entry] = current
        upstream_groups, current = {}, None
        for prop in expected.values():
            current = prop.get("group", current)
            upstream_groups[prop["name"]] = current
        if [(n, port_groups[n]) for n in present] != [
            (n, upstream_groups[n]) for n in present if n in upstream_groups
        ]:
            lines.append("  groups   differ from upstream's")
            report["groups"] += 1
        if lines:
            print(f"{name} (inspector):")
            print("\n".join(lines))
    if generic:
        print()
        print("resource hints the port leaves generic, as the classes they name have siblings here:")
        for hint_string, members in sorted(generic.items()):
            print(f'  "{hint_string}": {", ".join(members)}')
    return report


# Properties whose default is deliberately not upstream's, with the reason.
DEFAULT_DEVIATIONS = {
    ("VoxelFormat", "_data"): (
        "[1, 1, 0, 1, 1, 0, 0, 0], the channel depths of upstream's code; its docs still say"
        " [0, 1, 1, 0, 1, 1, 0, 0, 0]"
    ),
    ("VoxelLodTerrain", "streaming_system"): (
        "the clipbox system, the only one ported; upstream defaults to its legacy octree"
    ),
    ("VoxelStreamRegionFiles", "region_size_po2"): (
        "regions of 32 blocks (po2 5), the layout this port has always written; upstream defaults to 16"
    ),
}

_NUMBER = re.compile(r"0x[0-9a-fA-F]+|[-+]?(?:\d+\.\d*|\.\d+\d*)(?:[eE][-+]?\d+)?")
_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


def default_tokens(text: str) -> list[tuple[str, float | str]]:
    """A documented or registered default as the sequence of its parts.

    Numbers come as their value, so `1`, `1.0` and `1.00000` are one; a string
    literal keeps its quotes; everything else is a word or one character. The
    `Array` of an empty `Array[]` and the `&` of a StringName literal are not
    parts of the value.
    """
    tokens: list[tuple[str, float | str]] = []
    text = text.strip()
    # A typed array comes as `Array[Element](...)`, or in the docs as `(...)`.
    if typed := re.fullmatch(r"Array\[[^\]]*\]\((.*)\)", text, re.DOTALL):
        text = typed.group(1)
    if text == "[]" or text == "Array[]":
        return []  # the empty array, typed or not
    pos = 0
    while pos < len(text):
        char = text[pos]
        if char.isspace() or char in ",()[]":
            pos += 1
            continue
        if char == "&":
            pos += 1
            continue
        match = _NUMBER.match(text, pos)
        if match and (char.isdigit() or char in "+-."):
            digits = match.group()
            # A word such as `e38` is not a number; neither is a lone sign.
            if not digits.startswith("0x") and not any(symbol.isdigit() for symbol in digits):
                tokens.append(("char", char))
                pos += 1
                continue
            tokens.append(("number", float(int(digits, 16)) if digits.startswith("0x") else float(digits)))
            pos = match.end()
            continue
        if char == '"':
            end = text.find('"', pos + 1)
            if end < 0:
                raise ValueError(f"unterminated string in a default: {text}")
            tokens.append(("string", text[pos : end + 1]))
            pos = end + 1
            continue
        match = _WORD.match(text, pos)
        if match:
            tokens.append(("word", match.group()))
            pos = match.end()
            continue
        tokens.append(("char", char))
        pos += 1
    return tokens


def defaults_agree(registered: str, upstream: str) -> bool:
    """Whether a registered default is the value upstream documents."""
    have, want = default_tokens(registered), default_tokens(upstream)
    if len(have) != len(want):
        return False
    for (kind, value), (want_kind, want_value) in zip(have, want):
        if kind == "number" and want_kind == "number":
            if math.isclose(value, want_value, rel_tol=1e-5, abs_tol=1e-6):
                continue
            return False
        if kind != want_kind or value != want_value:
            return False
    return True


def compare_defaults(
    classes: dict[str, ET.Element], registered: dict, only: list[str]
) -> tuple[int, int]:
    """What a fresh instance answers for each property, against the default
    upstream documents for it: (properties compared, defaults that differ)."""
    compared, differing = 0, 0
    for name in sorted(classes):
        if (only and name not in only) or name not in registered:
            continue
        defaults = registered[name].get("property_defaults")
        if not defaults:
            continue  # a dump from before these were recorded
        # A class re-declaring an inherited member documents its own default.
        documented: dict[str, str] = {}
        for ancestor in reversed(upstream_ancestors(name, classes)):
            for member in classes[ancestor].iter("member"):
                if "default" in member.attrib:
                    documented.setdefault(member.attrib["name"], member.attrib["default"])
        lines: list[str] = []
        for prop, want in documented.items():
            if prop not in defaults or (name, prop) in DEFAULT_DEVIATIONS:
                continue
            compared += 1
            if not defaults_agree(defaults[prop], want):
                lines.append(f"  default  {prop}: upstream {want}, registered {defaults[prop]}")
        if lines:
            print(f"{name} (defaults):")
            print("\n".join(lines))
            differing += len(lines)
    return compared, differing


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
                untyped_array = (
                    (name, member) in UNTYPED_ARRAYS
                    and member_type.endswith("[]")
                    and actual_properties[member] == "Array"
                )
                if not untyped_array:
                    lines.append(
                        f"  proptype {member}: upstream {member_type}"
                        f" vs registered {actual_properties[member]}"
                    )
                differing += differs(member) if not untyped_array else False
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
    # How the editor presents the properties: only a dump that recorded it.
    if any("property_order" in value for value in registered.values()):
        layout = compare_inspector_layout(upstream, registered, commit, arguments.only)
        print()
        print(
            f"inspector layout of {layout['compared']} upstream properties present: "
            f"{layout['usage']} with another usage (saved, shown), "
            f"{layout['order']} classes in another order, "
            f"{layout['groups']} with other groups, "
            f"{layout['hints']} with another hint, "
            f"{layout['generic']} resource hints left generic"
        )
        if layout["usage"] or layout["order"] or layout["groups"] or layout["hints"]:
            differing += 1
    # What a fresh instance answers for each property: only a dump that recorded it.
    if any("property_defaults" in value for value in registered.values()):
        compared, other = compare_defaults(upstream, registered, arguments.only)
        print()
        print(
            f"defaults of {compared} upstream properties present: "
            f"{other} with another default"
        )
        differing += other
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
        f"{differing} declarations differ, {untypable} take any Resource where"
        " upstream names a base class (the registered ones are siblings) or an engine one"
    )
    return 1 if arguments.strict and (any(missing.values()) or differing) else 0


if __name__ == "__main__":
    sys.exit(main())
