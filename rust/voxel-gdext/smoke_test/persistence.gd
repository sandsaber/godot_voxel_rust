extends Node
## Persistence check: every stored property of every class the extension
## registers is saved with its resource or scene and comes back unchanged.
## (A gdext `#[var]` alone is neither shown in the inspector nor saved; a
## property none of which reach a file would be a silent loss of settings.)
## Exits with code 0 on success, 1 on any failure.

const DIRECTORY := "user://persistence/"
# Lower bounds: a class or a property that stops taking part shows up here.
const MINIMUM_CLASSES := 40
const MINIMUM_PROPERTIES := 300

## Resources a property takes when its class is left open (`Resource`), by
## property name: the abstract classes upstream names have siblings here.
const OPEN_RESOURCES := {
	"generator": "VoxelGeneratorFlat",
	"mesher": "VoxelMesherTransvoxel",
	"stream": "VoxelStreamMemory",
	"format": "VoxelFormat",
	"library": "VoxelBlockyLibrary",
	"noise": "ZN_FastNoiseLite",
	"curve": "Curve",
	"_selected_item": "VoxelInstanceLibraryMultiMeshItem",
}

var failures := 0
var compared := 0
var classes := 0
var unaffected: PackedStringArray = []


func _ok(cond: bool, msg: String) -> void:
	if cond:
		print("  PASS: ", msg)
	else:
		print("  FAIL: ", msg)
		failures += 1


func _ready() -> void:
	print("=== voxel-gdext persistence test ===")
	DirAccess.make_dir_recursive_absolute(DIRECTORY)
	var types: PackedStringArray = ClassDB.get_class_list()
	for type in types:
		# Only what the extension registers: extension classes, never the engine's.
		if int(ClassDB.class_get_api_type(type)) != ClassDB.API_EXTENSION:
			continue
		if not ClassDB.can_instantiate(type):
			continue
		var original: Object = ClassDB.instantiate(type)
		if original == null:
			continue
		if original is Resource or original is Node:
			classes += 1
			check_class(StringName(type), original)
		elif not original is RefCounted:
			# A plain `Object` is managed by hand, as the engine does it.
			original.free()
	print("  %d properties of %d classes compared, %d unchanged by their setter" % [compared, classes, unaffected.size()])
	for entry in unaffected:
		print("    unchanged %s" % entry)
	_ok(failures == 0, "%d stored properties survive a save and a load" % compared)
	_ok(classes >= MINIMUM_CLASSES, "%d classes take part (at least %d)" % [classes, MINIMUM_CLASSES])
	_ok(compared >= MINIMUM_PROPERTIES, "%d properties take part (at least %d)" % [compared, MINIMUM_PROPERTIES])
	print("=== result: %d failure(s) ===" % failures)
	get_tree().quit(1 if failures > 0 else 0)


func check_class(type: StringName, original: Object) -> void:
	var node := original is Node
	# What a fresh instance starts with.
	var defaults: Dictionary = {}
	var properties: Array[Dictionary] = []
	for p in original.get_property_list():
		if (int(p.usage) & PROPERTY_USAGE_STORAGE) == 0:
			continue
		if p.name == "script" or not _is_ours(type, p):
			continue
		properties.append(p)
		defaults[p.name] = original.get(p.name)
	# Give every stored property a value of its own.
	var changed: Dictionary = {}
	for p in properties:
		var made := _change(original, p)
		if made:
			changed[p.name] = true
	# Read everything once all the setters ran: aliases such as `height` and
	# `height_int` share one value, so the last setter decides for both.
	var expected: Dictionary = {}
	for p in properties:
		if not changed.has(p.name):
			continue
		var after: Variant = original.get(p.name)
		if _same(after, defaults[p.name]):
			unaffected.append("%s.%s" % [type, p.name])
			continue
		expected[p.name] = after
	# Save it, load it back, and compare.
	var path := "%s%s.%s" % [DIRECTORY, type, "tscn" if node else "tres"]
	var loaded: Object = null
	if node:
		var packed := PackedScene.new()
		if packed.pack(original) == OK and ResourceSaver.save(packed, path) == OK:
			var scene: PackedScene = load(path)
			if scene != null:
				loaded = scene.instantiate()
	else:
		if ResourceSaver.save(original, path) == OK:
			loaded = load(path)
	if loaded == null:
		_ok(false, "%s could not be saved and loaded back" % type)
	else:
		for name in expected:
			compared += 1
			var got: Variant = loaded.get(name)
			if not _same(got, expected[name]):
				_ok(false, "%s.%s: saved %s, loaded %s" % [type, name, expected[name], got])
		if loaded is Node:
			loaded.free()
	DirAccess.remove_absolute(path)
	if node:
		original.free()


## True if a class of the extension declares the property, or it is a dynamic
## one (listed by the instance only). The engine's own properties are not.
func _is_ours(type: StringName, p: Dictionary) -> bool:
	var cur: StringName = type
	while cur != StringName():
		var own: Array[Dictionary] = []
		own.assign(ClassDB.class_get_property_list(cur, true))
		if own.any(func(q): return q.name == p.name):
			return int(ClassDB.class_get_api_type(cur)) == ClassDB.API_EXTENSION
		cur = ClassDB.get_parent_class(cur)
	return true


## Give `p` a value of its own. Returns false when none is had for it.
func _change(obj: Object, p: Dictionary) -> bool:
	# `_id_map_data` is not read before it is set: reading it gives every
	# type of the library a slot, and a map with slots cannot be replaced.
	var current: Variant = null if p.name == "_id_map_data" else obj.get(p.name)
	var candidates: Array = []
	match int(p.type):
		TYPE_BOOL:
			candidates = [not bool(current)]
		TYPE_INT, TYPE_FLOAT:
			candidates = _numbers(p, current)
		TYPE_STRING:
			candidates = ["round trip"]
		TYPE_STRING_NAME:
			candidates = [&"round trip"]
		TYPE_VECTOR2:
			candidates = [current + Vector2(1.5, -2.25)]
		TYPE_VECTOR2I:
			candidates = [current + Vector2i(3, -4)]
		TYPE_VECTOR3:
			candidates = [current + Vector3(1.5, -2.25, 0.75)]
		TYPE_VECTOR3I:
			candidates = [current + Vector3i(3, -4, 5)]
		TYPE_RECT2:
			candidates = [Rect2(1.0, 2.0, 3.0, 4.0)]
		TYPE_RECT2I:
			candidates = [Rect2i(1, 2, 3, 4)]
		TYPE_AABB:
			candidates = [AABB(Vector3(1, 2, 3), Vector3(4, 5, 6))]
		TYPE_TRANSFORM3D:
			var transform: Transform3D = current
			transform.origin += Vector3(1.5, 2.5, 3.5)
			candidates = [transform]
		TYPE_COLOR:
			candidates = [Color(0.2, 0.4, 0.6, 0.8)]
		TYPE_NODE_PATH:
			candidates = [NodePath("A/B")]
		TYPE_OBJECT:
			var resource: Variant = _resource_for(p)
			if resource != null:
				candidates = [resource]
		TYPE_ARRAY:
			# GDScript cannot type an array at runtime: grow the property's own.
			if current is Array:
				var element: Variant = _element_for(p)
				if element != null:
					current.append(element)
					candidates = [current]
		TYPE_DICTIONARY:
			pass # the `_data` forms: saved through the properties they hold
		TYPE_PACKED_BYTE_ARRAY:
			candidates = [PackedByteArray([1, 2, 3])]
		TYPE_PACKED_INT32_ARRAY:
			candidates = [PackedInt32Array([1, 2, 3])]
		TYPE_PACKED_INT64_ARRAY:
			candidates = [PackedInt64Array([1, 2, 3])]
		TYPE_PACKED_FLOAT32_ARRAY:
			candidates = [PackedFloat32Array([1.5, 2.5])]
		TYPE_PACKED_FLOAT64_ARRAY:
			candidates = [PackedFloat64Array([1.5, 2.5])]
		TYPE_PACKED_STRING_ARRAY:
			candidates = [PackedStringArray(["one", "two"])]
		TYPE_PACKED_COLOR_ARRAY:
			candidates = [PackedColorArray([Color.RED, Color(0.2, 0.3, 0.4, 0.5)])]
		TYPE_PACKED_VECTOR2_ARRAY:
			candidates = [PackedVector2Array([Vector2(1, 2)])]
		TYPE_PACKED_VECTOR3_ARRAY:
			candidates = [PackedVector3Array([Vector3(1, 2, 3)])]
	# A value outside the property's range is refused with an error: read the
	# property back, and try the next one when it did not take.
	for candidate in candidates:
		obj.set(p.name, candidate)
		if not _same(obj.get(p.name), current):
			return true
	return false


## Numbers within a property's range hint, or near its current value.
func _numbers(p: Dictionary, current: Variant) -> Array:
	if SPECIAL_NUMBERS.has(p.name):
		return SPECIAL_NUMBERS[p.name]
	if int(p.hint) == PROPERTY_HINT_ENUM:
		# A dropdown: an item other than the current one.
		var items: PackedStringArray = String(p.hint_string).split(",", false)
		for i in items.size():
			var item: String = items[i]
			var value := int(item.get_slice(":", 0)) if ":" in item else i
			if value != int(current):
				return [value]
		return []
	if int(p.hint) == PROPERTY_HINT_RANGE:
		var parts: PackedStringArray = String(p.hint_string).split(",", false)
		if parts.size() >= 2:
			var low := float(parts[0])
			var high := float(parts[1])
			var step := float(parts[2]) if parts.size() > 2 and parts[2].is_valid_float() else 0.0
			var first := clampf(float(current) + (step if step > 0.0 else 1.0), low, high)
			if int(p.type) == TYPE_INT:
				return [int(first), int(low), int(high)]
			return [first, low, high]
	if int(p.type) == TYPE_INT:
		return [int(current) + 3, int(current) + 1, 1, 0]
	return [float(current) + 3.0, float(current) + 1.0, 1.0, 2.0, 0.0]


## Abstract engine classes a property may name, and what stands in for them.
const ENGINE_STANDINS := {"Mesh": "BoxMesh", "Material": "StandardMaterial3D"}
## Numbers a property only takes from a narrow set.
const SPECIAL_NUMBERS := {"subdivision_size": [8, 4]}


## A resource a property takes.
func _resource_for(p: Dictionary) -> Variant:
	var spec: String = String(p.hint_string)
	var cls := spec.get_slice(":", spec.get_slice_count(":") - 1).get_slice(",", 0)
	if int(p.hint) == PROPERTY_HINT_RESOURCE_TYPE and cls == "Resource":
		if not OPEN_RESOURCES.has(p.name):
			return null
		cls = OPEN_RESOURCES[p.name]
	if cls == "PackedScene":
		var holder := Node.new()
		var packed := PackedScene.new()
		packed.pack(holder)
		holder.free()
		return packed
	if cls == "Image":
		var image := Image.create(4, 4, false, Image.FORMAT_RF)
		image.fill(Color(0.5, 0.5, 0.5, 1.0))
		return image
	if cls == "VoxelBlockyLibrary":
		var library: Resource = VoxelBlockyLibrary.new()
		library.models = [VoxelBlockyModelEmpty.new(), VoxelBlockyModelCube.new()]
		return library
	if cls == "VoxelInstanceLibrary":
		var items: Resource = VoxelInstanceLibrary.new()
		items.add_item(0, VoxelInstanceLibraryMultiMeshItem.new())
		return items
	# A hint may list alternatives ("BaseMaterial3D,ShaderMaterial"): an
	# abstract one cannot be created, the next concrete one can.
	for name in spec.get_slice(":", spec.get_slice_count(":") - 1).split(","):
		if ENGINE_STANDINS.has(name):
			name = ENGINE_STANDINS[name]
		if ClassDB.can_instantiate(name):
			return ClassDB.instantiate(name)
	return null


## One element for a typed array property.
func _element_for(p: Dictionary) -> Variant:
	var spec: String = String(p.hint_string)
	# The untyped arrays each take a kind of their own; the rest take a number.
	if int(p.hint) == PROPERTY_HINT_NONE:
		match p.name:
			"models":
				return VoxelBlockyModelEmpty.new()
			"attributes":
				return VoxelBlockyAttributeDirection.new()
			"_variant_models_data":
				return [[&"axis", 1], VoxelBlockyModelCube.new()]
			_:
				return 1
	var ids: String = spec.get_slice(":", 0)
	if ids.is_valid_int():
		match int(ids):
			TYPE_AABB:
				return AABB(Vector3(0.25, 0, 0.25), Vector3(0.5, 1.0, 0.5))
			TYPE_INT:
				return 1
			TYPE_FLOAT:
				return 1.5
			TYPE_COLOR:
				return Color(0.2, 0.4, 0.6, 0.8)
			TYPE_STRING:
				return "one"
			TYPE_VECTOR3:
				return Vector3(1.0, 2.0, 3.0)
		return null
	match spec.get_slice(":", spec.get_slice_count(":") - 1):
		"VoxelBlockyType":
			var type: Resource = VoxelBlockyType.new()
			type.unique_name = &"stone"
			return type
		_:
			return VoxelBlockyAttributeDirection.new()


## Deep comparison: sub-resources come back as different objects.
func _same(a: Variant, b: Variant) -> bool:
	if a is Resource and b is Resource:
		if (a as Resource).get_class() != (b as Resource).get_class():
			return false
		for p in a.get_property_list():
			if (int(p.usage) & PROPERTY_USAGE_STORAGE) == 0 or p.name in ["resource_path", "resource_scene_unique_id", "resource_local_to_scene", "resource_name", "script", "metadata"]:
				continue
			if not _same(a.get(p.name), b.get(p.name)):
				return false
		return true
	if a is Array and b is Array:
		if a.size() != b.size():
			return false
		for i in a.size():
			if not _same(a[i], b[i]):
				return false
		return true
	if a is Dictionary and b is Dictionary:
		if a.size() != b.size():
			return false
		for key in a:
			if not b.has(key) or not _same(a[key], b[key]):
				return false
		return true
	if a is float or b is float:
		return is_equal_approx(a, b) if (a is float and b is float) else a == b
	return a == b
