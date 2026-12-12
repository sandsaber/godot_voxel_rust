extends SceneTree
## A helper of `run_smoke_test.sh`, not a check: says whether the library
## registers the classes a generator or a stream is written in GDScript with.
## The driver skips their check when a build leaves them out, as a plain
## build does; `run_smoke_test.sh --script-callbacks` has them.

func _initialize() -> void:
	var present: bool = (
		ClassDB.class_exists("VoxelGeneratorScript")
		and ClassDB.class_exists("VoxelStreamScript")
	)
	print("script-classes: ", "present" if present else "absent")
	quit(0)
