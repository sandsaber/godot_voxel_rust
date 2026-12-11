# Dumps the API surface the extension registers, for comparison with the
# pinned upstream documentation (see api/compare_upstream.py).
#
# Usage, from this directory:
#   godot --headless --path . --script api_dump.gd -- <output.json>
# With no argument the JSON is printed to stdout.
extends SceneTree

const CLASSES: Array[String] = [
	"FastNoise2",
	"VoxelAStarGrid3D",
	"VoxelBlockSerializer",
	"VoxelBlockyAttribute",
	"VoxelBlockyAttributeAxis",
	"VoxelBlockyAttributeCustom",
	"VoxelBlockyAttributeDirection",
	"VoxelBlockyAttributeRotation",
	"VoxelBlockyFluid",
	"VoxelBlockyLibrary",
	"VoxelBlockyLibraryBase",
	"VoxelBlockyModel",
	"VoxelBlockyModelCube",
	"VoxelBlockyModelEmpty",
	"VoxelBlockyModelFluid",
	"VoxelBlockyModelMesh",
	"VoxelBlockyType",
	"VoxelBlockyTypeLibrary",
	"VoxelBoxMover",
	"VoxelBuffer",
	"VoxelColorPalette",
	"VoxelDataBlockEnterInfo",
	"VoxelEngine",
	"VoxelFormat",
	"VoxelGenerator",
	"VoxelGeneratorFlat",
	"VoxelGeneratorGraph",
	"VoxelGeneratorHeightmap",
	"VoxelGeneratorImage",
	"VoxelGeneratorNoise",
	"VoxelGeneratorNoise2D",
	"VoxelGeneratorScript",
	"VoxelGeneratorWaves",
	"VoxelGraphFunction",
	"VoxelInstanceComponent",
	"VoxelInstanceGenerator",
	"VoxelInstanceLibrary",
	"VoxelInstanceLibraryItem",
	"VoxelInstanceLibraryMultiMeshItem",
	"VoxelInstanceLibrarySceneItem",
	"VoxelInstancer",
	"VoxelInstancerRigidBody",
	"VoxelLodTerrain",
	"VoxelMeshSDF",
	"VoxelMesher",
	"VoxelMesherBlocky",
	"VoxelMesherCubes",
	"VoxelMesherTransvoxel",
	"VoxelModifier",
	"VoxelModifierMesh",
	"VoxelModifierSphere",
	"VoxelNode",
	"VoxelRaycastResult",
	"VoxelSaveCompletionTracker",
	"VoxelStream",
	"VoxelStreamMemory",
	"VoxelStreamRegionFiles",
	"VoxelStreamSQLite",
	"VoxelStreamScript",
	"VoxelTerrain",
	"VoxelTerrainMultiplayerSynchronizer",
	"VoxelTool",
	"VoxelToolBuffer",
	"VoxelToolLodTerrain",
	"VoxelToolMultipassGenerator",
	"VoxelToolTerrain",
	"VoxelViewer",
	"VoxelVoxLoader",
	"ZN_FastNoiseLite",
	"ZN_FastNoiseLiteGradient",
	"ZN_SpotNoise",
	"ZN_ThreadedTask",
]


# Godot type of a parameter, return value or property: objects report their
# class, typed arrays their element as `Element[]`, and `void` is `Nil`.


func _type_name(info: Dictionary) -> String:
	if not String(info["class_name"]).is_empty():
		return String(info["class_name"])
	if int(info["type"]) == TYPE_ARRAY and int(info.get("hint", 0)) == PROPERTY_HINT_ARRAY_TYPE:
		return "%s[]" % String(info["hint_string"])
	return type_string(int(info["type"]))


func _init() -> void:
	var report: Dictionary = {}
	var missing: Array[String] = []
	for cls in CLASSES:
		if not ClassDB.class_exists(cls):
			missing.append(cls)
			continue
		var methods: Dictionary = {}
		for method in ClassDB.class_get_method_list(cls, true):
			var arguments: Array = []
			var argument_types: Array = []
			for argument in method["args"]:
				arguments.append(argument["name"])
				argument_types.append(_type_name(argument))
			methods[method["name"]] = {
				"args": arguments,
				"arg_types": argument_types,
				"return": _type_name(method["return"]),
			}
		var properties: Dictionary = {}
		for prop in ClassDB.class_get_property_list(cls, true):
			properties[prop["name"]] = _type_name(prop)
		var signals: Array = []
		for sig in ClassDB.class_get_signal_list(cls, true):
			signals.append(sig["name"])
		var constants: Dictionary = {}
		for constant in ClassDB.class_get_integer_constant_list(cls, true):
			constants[constant] = ClassDB.class_get_integer_constant(cls, constant)
		report[cls] = {
			"methods": methods,
			"properties": properties,
			"signals": signals,
			"constants": constants,
		}
	report["_unregistered"] = missing
	var arguments := OS.get_cmdline_user_args()
	var text := JSON.stringify(report, " ")
	if arguments.size() > 0:
		var file := FileAccess.open(arguments[0], FileAccess.WRITE)
		if file == null:
			push_error("Cannot write %s" % arguments[0])
			quit(1)
			return
		file.store_string(text)
		file.close()
	else:
		print(text)
	quit(0)
