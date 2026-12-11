# Dumps every class the extension registers, for the class reference of the
# documentation (see api/render_class_reference.py). Unlike api_dump.gd,
# which lists the classes upstream documents, this lists all of them, with
# the class each inherits from and the default of every property.
#
# Usage, from this directory:
#   godot --headless --path . --script class_dump.gd -- <output.json>
# With no argument the JSON is printed to stdout.
extends SceneTree

var out := {}


func describe_type(info: Dictionary) -> String:
	var type_name := type_string(int(info.get("type", TYPE_NIL)))
	var of_class: String = String(info.get("class_name", ""))
	if of_class.is_empty():
		# An untyped array or an object of any class.
		return type_name
	if type_name == "Array":
		return "%s[%s]" % [type_name, of_class]
	if int(info.get("type", TYPE_NIL)) == TYPE_OBJECT:
		return of_class
	return "%s (%s)" % [type_name, of_class]


func describe_method(method: Dictionary) -> Dictionary:
	var args: Array = []
	for arg in method["args"]:
		var type := describe_type(arg)
		if int(arg["type"]) == TYPE_NIL:
			type = "Variant"  # an argument of any type, which Godot reports as Nil
		var entry := {"name": arg["name"], "type": type}
		if arg.has("default_value"):
			entry["default"] = var_to_str(arg["default_value"])
		args.append(entry)
	return {
		"args": args,
		"return": describe_type(method["return"]),
		"const": (int(method["flags"]) & METHOD_FLAG_CONST) != 0,
		"vararg": (int(method["flags"]) & METHOD_FLAG_VARARG) != 0,
	}


func dump_class(type: StringName) -> void:
	var object: Object = ClassDB.instantiate(type)
	var entry := {
		"parent": ClassDB.get_parent_class(type),
		"abstract": not ClassDB.can_instantiate(type),
		"methods": {},
		"properties": {},
		"constants": {},
		"signals": {},
	}
	for method in ClassDB.class_get_method_list(type, true):
		entry["methods"][method["name"]] = describe_method(method)
	for definition in ClassDB.class_get_signal_list(type, true):
		var args: Array = []
		for arg in definition["args"]:
			args.append({"name": arg["name"], "type": describe_type(arg)})
		entry["signals"][definition["name"]] = args
	for name in ClassDB.class_get_integer_constant_list(type, true):
		entry["constants"][name] = ClassDB.class_get_integer_constant(type, name)
	for property in ClassDB.class_get_property_list(type, true):
		if int(property["usage"]) & (PROPERTY_USAGE_STORAGE | PROPERTY_USAGE_EDITOR) == 0:
			continue
		var line := {"type": describe_type(property)}
		if int(property["usage"]) & PROPERTY_USAGE_STORAGE:
			line["saved"] = true
		if int(property["usage"]) & PROPERTY_USAGE_EDITOR:
			line["shown"] = true
		if object != null:
			line["default"] = var_to_str(object.get(property["name"]))
		# The accessors Godot calls, where the class binds them by name.
		for side in ["setter", "getter"]:
			var accessor: String = String(property.get(side, ""))
			if not accessor.is_empty() and entry["methods"].has(accessor):
				line[side] = accessor
		entry["properties"][property["name"]] = line
	if object != null and not object is RefCounted:
		object.free()
	out[type] = entry


func _initialize() -> void:
	var types: PackedStringArray = ClassDB.get_class_list()
	types.sort()
	for type in types:
		# Only what the extension registers: extension classes, never the engine's.
		if int(ClassDB.class_get_api_type(type)) == ClassDB.API_EXTENSION:
			dump_class(type)
	var json := JSON.stringify(out, "\t")
	var arguments := OS.get_cmdline_user_args()
	if arguments.size() > 0:
		var file := FileAccess.open(arguments[0], FileAccess.WRITE)
		if file == null:
			push_error("cannot write %s" % arguments[0])
			quit(2)
			return
		file.store_string(json + "\n")
		file.close()
	else:
		print(json)
	print("dumped %d classes" % out.size())
	quit(0)
