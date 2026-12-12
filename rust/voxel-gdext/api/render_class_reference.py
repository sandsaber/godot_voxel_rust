#!/usr/bin/env python3
"""Renders the class reference of the documentation from what the extension
really registers: ``doc/source/api/class_reference.md``.

The member lists come from Godot itself, so they cannot drift from the code
as a hand-written page did. Each class also tells how it stands against the
pinned upstream: which members upstream gives it that this port lacks, and
which members are this port's own.

To regenerate, build the library with the two script classes
(``run_smoke_test.sh --script-callbacks`` does, and lists the whole surface),
then:

    cd rust/voxel-gdext/smoke_test
    godot --headless --path . --script class_dump.gd -- /tmp/class_dump.json
    python3 ../api/render_class_reference.py /tmp/class_dump.json \
        > ../../../doc/source/api/class_reference.md

Needs the upstream repository as a git remote or object store, as
``compare_upstream.py`` does.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import compare_upstream as upstream_api

MANIFEST = upstream_api.MANIFEST
VOID = upstream_api.VOID

# One sentence per class: what it is for. What works and what does not is
# the status line and the manifest's, not this.
GLOSSES = {
    "VoxelBuffer": "A cube of voxels in up to eight channels: what a generator fills, a mesher reads and a tool edits.",
    "VoxelFormat": "The bit depth of each of the eight channels. `configure_buffer` and `create_buffer` give a buffer those depths.",
    "VoxelColorPalette": "The 256 colors the cubes mesher maps channel values to.",
    "VoxelCompressedData": "A byte string and the compression it is stored with; `compress_bytes` and `decompress_bytes` convert between them.",
    "VoxelBlockSerializer": "Writes the voxels of a `VoxelBuffer` to bytes and reads them back, compressed or not.",
    "VoxelRaycastResult": "What the `raycast` of a tool answers: the voxel hit, the one before it, the distance to the surface and the normal of the face entered. Read-only.",
    "VoxelBlockRaycastResult": "A raycast hit that also keeps the id of the voxel. No tool answers it yet.",
    "VoxelDataBlockEnterInfo": "What `_on_data_block_entered` gives: the position and level of the block, whether its voxels were edited, the voxels, and the peer of the viewer that asked.",
    "VoxelSaveCompletionTracker": "Tells when the modified blocks a save is writing are all written.",
    "VoxelTaskIndicator": "Counts the tasks in flight; `is_busy()` is true while there are any.",
    "VoxelTerrain": "A terrain of one level of detail. It loads, generates, meshes and unloads the blocks around each viewer, and an edit remeshes the blocks it touches.",
    "VoxelLodTerrain": "A terrain of several levels of detail, split and joined as viewers move.",
    "VoxelViewer": "What a terrain loads around: its distances set the box, and it says whether it wants meshes and colliders there. A viewer that asks for neither only keeps the data of its box loaded, as a server wants around each of its players.",
    "VoxelNode": "The base upstream gives its terrain nodes. The terrains are its siblings here and carry its members themselves; on a `VoxelNode` of its own they are kept but do nothing.",
    "VoxelEngine": "The foundation under the terrains: the threads tasks run on, with their count, stats and pending work, and the version of the module. A plain `Object`.",
    "VoxelTerrainReplicator": "Carries the edited blocks of a server's terrain to the terrains of its players, as byte frames over a transport a script provides. A server says where each peer watches and polls for its frames; a client takes them.",
    "VoxelGenerator": "The base of the generators: `generate_block` on it does nothing.",
    "VoxelGeneratorFlat": "A flat ground: every voxel below `height` is solid.",
    "VoxelGeneratorWaves": "A ground of waves, by `pattern_size` and `pattern_offset`.",
    "VoxelGeneratorNoise2D": "A heightmap terrain from a 2D noise, shaped by a curve.",
    "VoxelGeneratorNoise": "A terrain from a 3D noise: `height_start` and `height_range` pick an isosurface of it.",
    "VoxelGeneratorImage": "A terrain whose heights are the red channel of an image.",
    "VoxelGeneratorHeightmap": "A terrain from a heightmap a script provides.",
    "VoxelGeneratorGraph": "A terrain from a graph of nodes: the main function `get_main_function` hands out, built node by node, or with the port's first model of a graph (`add_node`, `get_graph_json`).",
    "VoxelGeneratorMultipass": "Generators applied one after the other in passes. It is not the deferred `VoxelGeneratorMultipassCB` of upstream.",
    "FastNoise2": "The noise of FastNoise2, sampled in 2D and 3D and as an image.",
    "ZN_FastNoiseLite": "The noise of FastNoiseLite, with the settings of upstream's own copy of it.",
    "ZN_FastNoiseLiteGradient": "The gradient of a `ZN_FastNoiseLite`, for domain warp.",
    "ZN_SpotNoise": "A noise of scattered spots: cells with a jittered point each, nearest to a position or within an area.",
    "NoisePattern2D": "A 2D noise pattern of a seed and a scale.",
    "VoxelMesher": "The base of the meshers. `build_mesh` on it answers `null`, as upstream's does.",
    "VoxelMesherTransvoxel": "The smooth mesher: triangles between the voxels an SDF surface separates, with transitions between levels.",
    "VoxelMesherCubes": "Cubes, one per voxel: greedily merged, or colored from a palette.",
    "VoxelMesherBlocky": "The mesher of blocky terrain: the model of a library for each voxel value.",
    "VoxelBlockyLibrary": "A library of blocky models, one per voxel value: the first should be empty, so that 0 is air.",
    "VoxelBlockyTypeLibrary": "A library of blocky types. A type has a model and attributes; each combination of their values is one model, and the library gives each a model index in an id map that is saved with it. Index 0 is kept for `air`.",
    "VoxelBlockyType": "One blocky type: a base model, the attributes that give it variants, and a model for each variant that has one of its own. A variant without one is the base model, turned when the attribute is a rotation.",
    "VoxelBlockyModel": "The base of the blocky models: color, transparency, collision boxes and mask, and a material and a collision switch per surface. The kinds of models are its siblings here and each carries all of it.",
    "VoxelBlockyModelCube": "A cube with a tile per face. `height` makes it shorter; the six tiles are also the dynamic properties `tile_left`, `tile_right`, `tile_bottom`, `tile_top`, `tile_back` and `tile_front`.",
    "VoxelBlockyModelEmpty": "An empty model: no block.",
    "VoxelBlockyModelMesh": "A model baked from a mesh. Build the mesh in the 0..1 box of its voxel, as upstream asks: a mesh centered on the origin is drawn half a voxel off.",
    "VoxelBlockyModelFluid": "A fluid at a level. Fluids are not meshed in this port, so it draws nothing yet.",
    "VoxelBlockyFluid": "A fluid: the material its models share and how they flow. Not meshed in this port yet.",
    "VoxelBlockyAttribute": "The base of the attributes of a type. The kinds are its siblings here and each answers its four questions itself; a bare one is a one-valued attribute named `base`.",
    "VoxelBlockyAttributeAxis": "The axis a block lies along: `x`, `y` or `z`, Z by default. A rotation: the variants without a model of their own are the base model turned onto the axis.",
    "VoxelBlockyAttributeRotation": "How a block is turned: 12 of the 24 rotations of 90° that keep `up` up, all 24 with `horizontal_only`.",
    "VoxelBlockyAttributeDirection": "The way a block faces, on six sides; `-z` by default. A rotation.",
    "VoxelBlockyAttributeCustom": "An attribute of your own: `value_count` named values, each a variant of the type.",
    "VoxelStream": "The base of the streams. On a `VoxelStream` of its own loading finds no block and saving does nothing.",
    "VoxelStreamMemory": "A stream that keeps its blocks in memory.",
    "VoxelStreamRegionFiles": "A stream that keeps its blocks in region files on disk.",
    "VoxelStreamSQLite": "Registered, but SQLite streams are deferred in this port: the path is kept and nothing is read or written.",
    "VoxelInstancer": "Scatters the items of a `VoxelInstanceLibrary` over the meshes of a terrain: one `MultiMeshInstance3D` per block for a mesh item, a scene per instance for a scene item, and a collider per instance of an item with collision shapes.",
    "VoxelInstancerRigidBody": "The collider a `VoxelInstancer` makes for an instance whose item has collision shapes: a rigid body held still, with a `CollisionShape3D` per shape. Freeing it removes the instance.",
    "VoxelInstanceLibrary": "The items an instancer places, by id.",
    "VoxelInstanceLibraryItem": "The settings every item of a library has: how dense, how large, how it sits on the ground.",
    "VoxelInstanceLibraryMultiMeshItem": "An item drawn as a `MultiMesh`, with meshes of several levels of detail and the colliders of its instances.",
    "VoxelInstanceLibrarySceneItem": "An item that is a scene, instantiated once per instance.",
    "VoxelInstanceComponent": "A component of a spawned instance. Upstream gives it no members; here it keeps whether the instance is visible.",
    "VoxelModifier": "The base of the modifiers: `operation` and `smoothness`. The kinds are its siblings here and carry both themselves.",
    "VoxelModifierSphere": "Adds or removes a sphere where it is placed, as a child of a `VoxelLodTerrain`.",
    "VoxelModifierMesh": "Adds or removes the shape of a mesh baked with `VoxelMeshSDF`.",
    "VoxelMeshSDF": "A mesh baked into a signed distance field, for `VoxelModifierMesh` and the `do_mesh` of a tool.",
    "VoxelTool": "The base of the tools. It edits nothing by itself: every brush reports an error when called on it.",
    "VoxelToolBuffer": "The tool of a `VoxelBuffer`, editing it in place.",
    "VoxelToolTerrain": "The tool of a `VoxelTerrain`: every voxel it writes is an edit of the terrain.",
    "VoxelToolLodTerrain": "The tool of a `VoxelLodTerrain`.",
    "VoxelBoxMover": "Tells how far a box-shaped character may move without crossing a voxel box.",
    "VoxelAStarGrid3D": "A* pathfinding for agents walking on blocky terrain.",
    "VoxelGraphFunction": "The graph a script edits, node by node and wire by wire: typed nodes, their parameters, and function nodes calling other functions. A generator generates from its main one.",
    "VoxelGraphNode": "The type of a node of a graph.",
    "VoxelGraphConnection": "A connection between two ports of a graph.",
    "VoxelGraphPreview": "The resolution of a preview of a graph.",
    "VoxelGraphNodesDocData": "A list of documentation entries for the kinds of graph nodes.",
    "VoxelGraphEditorWindow": "Whether the window of a graph is open, and whether the graph has unsaved changes.",
    "ZN_Curve": "A curve through points, sampled by `VoxelGeneratorNoise2D` and by graph nodes.",
    "VoxelVoxLoader": "Loads a `.vox` model of MagicaVoxel.",
    "VoxelAboutWindow": "The version the about window shows.",
    "VoxelEditorCameraCache": "Remembers one camera position for the editor.",
}

# The classes by subject, in the order of the page.
GROUPS = [
    ("Voxels and data", [
        "VoxelBuffer", "VoxelFormat", "VoxelColorPalette", "VoxelCompressedData",
        "VoxelBlockSerializer", "VoxelRaycastResult", "VoxelBlockRaycastResult",
        "VoxelDataBlockEnterInfo", "VoxelSaveCompletionTracker", "VoxelTaskIndicator",
    ]),
    ("Terrains", [
        "VoxelTerrain", "VoxelLodTerrain", "VoxelViewer", "VoxelNode", "VoxelEngine",
        "VoxelTerrainReplicator",
    ]),
    ("Generators", [
        "VoxelGenerator", "VoxelGeneratorFlat", "VoxelGeneratorWaves", "VoxelGeneratorNoise2D",
        "VoxelGeneratorNoise", "VoxelGeneratorImage", "VoxelGeneratorHeightmap",
        "VoxelGeneratorGraph", "VoxelGraphFunction", "VoxelGeneratorMultipass", "FastNoise2", "ZN_FastNoiseLite",
        "ZN_FastNoiseLiteGradient", "ZN_SpotNoise", "NoisePattern2D",
    ]),
    ("Meshers", [
        "VoxelMesher", "VoxelMesherTransvoxel", "VoxelMesherCubes", "VoxelMesherBlocky",
    ]),
    ("Blocky models and types", [
        "VoxelBlockyLibrary", "VoxelBlockyTypeLibrary", "VoxelBlockyType", "VoxelBlockyModel",
        "VoxelBlockyModelCube", "VoxelBlockyModelEmpty", "VoxelBlockyModelMesh",
        "VoxelBlockyModelFluid", "VoxelBlockyFluid", "VoxelBlockyAttribute",
        "VoxelBlockyAttributeAxis", "VoxelBlockyAttributeRotation", "VoxelBlockyAttributeDirection",
        "VoxelBlockyAttributeCustom",
    ]),
    ("Streams", [
        "VoxelStream", "VoxelStreamMemory", "VoxelStreamRegionFiles", "VoxelStreamSQLite",
    ]),
    ("Instancing", [
        "VoxelInstancer", "VoxelInstanceLibrary", "VoxelInstanceLibraryItem",
        "VoxelInstanceLibraryMultiMeshItem", "VoxelInstanceLibrarySceneItem",
        "VoxelInstancerRigidBody", "VoxelInstanceComponent",
    ]),
    ("Modifiers", [
        "VoxelModifier", "VoxelModifierSphere", "VoxelModifierMesh", "VoxelMeshSDF",
    ]),
    ("Editing tools and physics", [
        "VoxelTool", "VoxelToolBuffer", "VoxelToolTerrain", "VoxelToolLodTerrain",
        "VoxelBoxMover", "VoxelAStarGrid3D",
    ]),
    ("Graph and editor helpers", [
        "VoxelGraphNode", "VoxelGraphConnection", "VoxelGraphPreview",
        "VoxelGraphNodesDocData", "VoxelGraphEditorWindow", "ZN_Curve", "VoxelVoxLoader",
        "VoxelAboutWindow", "VoxelEditorCameraCache",
    ]),
]


# Members upstream's terrain nodes get from the engine's `GeometryInstance3D`.
# The port's nodes are plain `Node3D`, so they register these themselves: they
# are upstream's, not the port's own.
ENGINE_INHERITED = {
    "cast_shadow", "get_cast_shadow", "set_cast_shadow",
    "gi_mode", "get_gi_mode", "set_gi_mode",
    "render_layers_mask", "get_render_layers_mask", "set_render_layers_mask",
}

# `graph_data` and its accessors, which upstream registers on both graph
# classes with `PROPERTY_USAGE_INTERNAL`. Godot's doc generator leaves such a
# property out of the class XML, so the pinned reference lacks what is
# upstream's.
INTERNAL_UPSTREAM = {
    "graph_data", "_get_graph_data", "_set_graph_data",
}


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def method_line(name: str, method: dict) -> str:
    arguments = ", ".join(f"{argument['name']}: {argument['type']}" for argument in method["args"])
    if method.get("vararg"):
        arguments = f"{arguments}, ..." if arguments else "..."
    result = method["return"]
    return f"`{name}({arguments})`" if result == VOID else f"`{name}({arguments}) -> {result}`"


def upstream_method_line(name: str, method: dict) -> str:
    arguments = ", ".join(
        f"{argument or '_'}: {argument_type}"
        for argument, argument_type in zip(method["args"], method["arg_types"])
    )
    result = method["return"]
    return f"`{name}({arguments})`" if result == VOID else f"`{name}({arguments}) -> {result}`"


# Classes a plain build leaves out: they need the cargo feature
# `script-callbacks`, which guards every call from a script. This page is
# rendered from a build that has them, so it lists the whole surface.
FEATURE_CLASSES = {
    "VoxelGeneratorScript",
    "VoxelStreamScript",
}


def short(text: str, limit: int = 48) -> str:
    return text if len(text) <= limit else f"{text[:limit - 3]}..."


def render_class(name: str, registered: dict, classes: dict, statuses: dict) -> list[str]:
    chain = upstream_api.upstream_ancestors(name, classes)
    expected = {
        "methods": {},
        "properties": {},
        "accessors": {},
        "signals": {},
        "constants": {},
    }
    for ancestor in chain:
        for kind, members in upstream_api.upstream_surface(classes[ancestor]).items():
            expected[kind].update(members)
    own = name not in classes

    lines = [f"### {name}", "", f"Inherits `{registered['parent']}`."]
    status = statuses.get(name, {}).get("status")
    if own:
        lines[-1] += " This port's own class, with no counterpart upstream."
    elif status == "complete":
        lines[-1] += " **Complete**: it has every member upstream gives it."
    elif status == "partial":
        lines[-1] += " **Partial**: some of what upstream gives it is not here yet."
    else:
        lines[-1] += " **Deferred**: upstream's class is intentionally not available here."
    if name in FEATURE_CLASSES:
        lines[-1] += (
            " Only in a build with the cargo feature `script-callbacks`,"
            " `cargo build -p voxel-gdext --features script-callbacks`: the"
            " feature guards every call from a script, so a plain build leaves it out."
        )
    lines.append("")
    if name in GLOSSES:
        lines += [GLOSSES[name], ""]
    else:
        lines += [f"(No description yet: `{name}`.)", ""]

    properties = registered["properties"]
    accessors = {line[side] for line in properties.values() for side in ("setter", "getter") if side in line}
    methods = {key: value for key, value in registered["methods"].items() if key not in accessors}

    if methods:
        lines += ["**Methods**", ""]
        lines += [f"- {method_line(key, value)}" for key, value in methods.items()]
        lines.append("")
    if properties:
        lines += ["**Properties**", ""]
        for key, value in properties.items():
            default = short(value["default"]) if "default" in value else None
            if default is not None and "[" in default:
                # `Array[AABB]([])` reads as a link to a markdown parser.
                default = f"`{default}`"
            suffix = f" = {default}" if default is not None else ""
            if value.get("saved") and not value.get("shown"):
                suffix += " *(saved, not in the inspector)*"
            elif value.get("shown") and not value.get("saved"):
                suffix += " *(inspector only, not saved)*"
            lines.append(f"- `{key}: {value['type']}`{suffix}")
        lines.append("")
    if registered["signals"]:
        lines += ["**Signals**", ""]
        for key, arguments in registered["signals"].items():
            names = ", ".join(f"{argument['name']}: {argument['type']}" for argument in arguments)
            lines.append(f"- `{key}({names})`")
        lines.append("")
    if registered["constants"]:
        lines += ["**Constants**", ""]
        lines.append(
            ", ".join(f"`{key} = {value}`" for key, value in registered["constants"].items())
        )
        lines.append("")

    if own:
        return lines + [""]

    # An accessor upstream binds as a method belongs to its property.
    upstream_accessors = {accessor for pair in expected["accessors"].values() for accessor in pair}
    port_only = [
        method_line(key, value)
        for key, value in registered["methods"].items()
        if key not in expected["methods"]
        and key not in upstream_accessors
        and key not in ENGINE_INHERITED
        and key not in INTERNAL_UPSTREAM
    ]
    port_only += [
        f"`{key}`" for key in properties
        if key not in expected["properties"]
        and key not in ENGINE_INHERITED
        and key not in INTERNAL_UPSTREAM
    ]
    port_only += [f"`{key}(...)`" for key in registered["signals"] if key not in expected["signals"]]
    port_only += [f"`{key}`" for key in registered["constants"] if key not in expected["constants"]]
    if port_only:
        lines += ["**This port's own:** " + ", ".join(port_only), ""]

    missing = [
        upstream_method_line(key, value)
        for key, value in expected["methods"].items()
        if key not in registered["methods"] and key not in accessors
    ]
    missing += [
        f"`{key}: {kind}`" for key, kind in expected["properties"].items() if key not in properties
    ]
    missing += [f"`{key}(...)`" for key in expected["signals"] if key not in registered["signals"]]
    missing += [f"`{key}`" for key in expected["constants"] if key not in registered["constants"]]
    if missing:
        lines += ["**Not in this port yet:** " + ", ".join(missing), ""]
    return lines + [""]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    registered = json.loads(Path(sys.argv[1]).read_text())
    manifest = load_manifest()
    commit = manifest["upstream"]["commit"]
    statuses = {entry["name"]: entry for entry in manifest["classes"]}
    classes = upstream_api.upstream_classes(commit)

    listed = [name for _, names in GROUPS for name in names]
    unlisted = sorted(set(registered) - set(listed))
    if unlisted:
        GROUPS.append(("Other", unlisted))

    counts = {status: 0 for status in ("complete", "partial", "deferred", "own")}
    for name in registered:
        if name not in classes:
            counts["own"] += 1
        else:
            counts[statuses.get(name, {}).get("status", "partial")] += 1

    out = [
        "# Class reference",
        "",
        f"Every class the extension registers ({len(registered)}), with the members Godot",
        "sees. This page is rendered from the registered API, so it cannot drift from the",
        f"code. Against upstream `{commit[:8]}`: {counts['complete']} classes are complete,",
        f"{counts['partial']} partial, {counts['deferred']} deferred, and {counts['own']} exist",
        "only in this port.",
        "",
        "Classes have the names upstream gives them. Classes of the port cannot inherit",
        "each other: where upstream has a base class, the classes that extend it are its",
        "siblings here and each carries its members itself, and a node registers what",
        "upstream's gets from `GeometryInstance3D`.",
        "",
        "`VoxelGeneratorScript` and `VoxelStreamScript` are only in a build with the cargo",
        "feature `script-callbacks` (`cargo build -p voxel-gdext --features script-callbacks`),",
        "which guards every call from a script; this page is rendered from such a build.",
        "",
        "`rust/voxel-gdext/api/port_status.json` says per class what works and what does",
        "not, and names the test that shows it. `rust/voxel-gdext/api/render_class_reference.py`",
        "renders this page; its docstring has the commands.",
        "",
    ]
    for title, names in GROUPS:
        out += [f"## {title}", ""]
        for name in names:
            if name in registered:
                out += render_class(name, registered[name], classes, statuses)
    print("\n".join(out).rstrip() + "\n", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
