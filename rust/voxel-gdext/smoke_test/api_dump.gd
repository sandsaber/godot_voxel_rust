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
	if int(info["type"]) == TYPE_ARRAY:
		var hint := int(info.get("hint", 0))
		var hint_string := String(info.get("hint_string", ""))
		if hint == PROPERTY_HINT_ARRAY_TYPE:
			return "%s[]" % hint_string
		# Godot 4.3+ types an array by its element: "16:" (a builtin, by number)
		# or "24/17:Mesh" (an object, by class).
		if hint == PROPERTY_HINT_TYPE_STRING and hint_string.contains(":"):
			var last := hint_string.get_slice(":", hint_string.get_slice_count(":") - 1)
			var first := hint_string.get_slice(":", 0)
			if last != "":
				return "%s[]" % last
			if first.is_valid_int():
				return "%s[]" % type_string(int(first))
	return type_string(int(info["type"]))


const HINT_NAMES := {
	PROPERTY_HINT_NONE: "NONE",
	PROPERTY_HINT_RANGE: "RANGE",
	PROPERTY_HINT_ENUM: "ENUM",
	PROPERTY_HINT_ENUM_SUGGESTION: "ENUM_SUGGESTION",
	PROPERTY_HINT_EXP_EASING: "EXP_EASING",
	PROPERTY_HINT_LINK: "LINK",
	PROPERTY_HINT_FLAGS: "FLAGS",
	PROPERTY_HINT_LAYERS_2D_RENDER: "LAYERS_2D_RENDER",
	PROPERTY_HINT_LAYERS_2D_PHYSICS: "LAYERS_2D_PHYSICS",
	PROPERTY_HINT_LAYERS_2D_NAVIGATION: "LAYERS_2D_NAVIGATION",
	PROPERTY_HINT_LAYERS_3D_RENDER: "LAYERS_3D_RENDER",
	PROPERTY_HINT_LAYERS_3D_PHYSICS: "LAYERS_3D_PHYSICS",
	PROPERTY_HINT_LAYERS_3D_NAVIGATION: "LAYERS_3D_NAVIGATION",
	PROPERTY_HINT_FILE: "FILE",
	PROPERTY_HINT_DIR: "DIR",
	PROPERTY_HINT_GLOBAL_FILE: "GLOBAL_FILE",
	PROPERTY_HINT_GLOBAL_DIR: "GLOBAL_DIR",
	PROPERTY_HINT_RESOURCE_TYPE: "RESOURCE_TYPE",
	PROPERTY_HINT_MULTILINE_TEXT: "MULTILINE_TEXT",
	PROPERTY_HINT_PLACEHOLDER_TEXT: "PLACEHOLDER_TEXT",
	PROPERTY_HINT_COLOR_NO_ALPHA: "COLOR_NO_ALPHA",
	PROPERTY_HINT_TYPE_STRING: "TYPE_STRING",
	PROPERTY_HINT_NODE_PATH_VALID_TYPES: "NODE_PATH_VALID_TYPES",
	PROPERTY_HINT_ARRAY_TYPE: "ARRAY_TYPE",
	PROPERTY_HINT_DICTIONARY_TYPE: "DICTIONARY_TYPE",
	PROPERTY_HINT_NODE_TYPE: "NODE_TYPE",
}


func _hint_name(hint: int) -> String:
	return HINT_NAMES.get(hint, str(hint))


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
		# How the editor presents each property: class, hint, hint string and usage.
		var property_info: Dictionary = {}
		# JSON sorts dictionary keys: the registration order needs its own list.
		var property_order: Array[String] = []
		for prop in ClassDB.class_get_property_list(cls, true):
			properties[prop["name"]] = _type_name(prop)
			property_order.append(prop["name"])
			property_info[prop["name"]] = {
				"type": type_string(int(prop["type"])),
				"class_name": String(prop["class_name"]),
				"hint": _hint_name(int(prop.get("hint", 0))),
				"hint_string": String(prop.get("hint_string", "")),
				"usage": int(prop.get("usage", 0)),
			}
		var signals: Array = []
		for sig in ClassDB.class_get_signal_list(cls, true):
			signals.append(sig["name"])
		var constants: Dictionary = {}
		for constant in ClassDB.class_get_integer_constant_list(cls, true):
			constants[constant] = ClassDB.class_get_integer_constant(cls, constant)
		# What a fresh instance answers for each property: upstream documents a
		# default for each of them.
		var defaults: Dictionary = {}
		if ClassDB.can_instantiate(cls):
			var object: Object = ClassDB.instantiate(cls)
			if object != null:
				for prop in ClassDB.class_get_property_list(cls, true):
					if int(prop["usage"]) & (PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_EDITOR) != 0:
						defaults[prop["name"]] = var_to_str(object.get(prop["name"]))
				if not object is RefCounted:
					object.free()
		report[cls] = {
			"methods": methods,
			"properties": properties,
			"property_info": property_info,
			"property_order": property_order,
			"property_defaults": defaults,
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
