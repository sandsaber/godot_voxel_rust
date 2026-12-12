#!/usr/bin/env bash
# Builds the voxel-gdext library and runs the headless Godot smoke tests.
#
# The compiled `.so`/`.dylib`/`.dll` is a build artifact (git-ignored), so on a
# clean checkout it must be produced before Godot can load the GDExtension.
# This script does that, copies the artifact next to the .gdextension, then runs
# all checks. Requires `cargo` and `godot` on PATH.
#
# Usage:  ./voxel-gdext/smoke_test/run_smoke_test.sh [--release] [--script-callbacks]
#
# The two script classes of upstream, `VoxelGeneratorScript` and
# `VoxelStreamScript`, are a cargo feature that costs every call from a script;
# a plain build leaves it out and this driver skips their check. Build with the
# feature and run every check with `--script-callbacks`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_RUST="$(cd "$SCRIPT_DIR/../.." && pwd)"
PROFILE="debug"
GODOT="${GODOT:-godot}"
TIMEOUT_SECONDS="${GODOT_SMOKE_TIMEOUT_SECONDS:-180}"

if [[ ! "$TIMEOUT_SECONDS" =~ ^[1-9][0-9]*$ ]]; then
	echo "GODOT_SMOKE_TIMEOUT_SECONDS must be a positive integer" >&2
	exit 2
fi

LOG_DIR="$(mktemp -d /tmp/voxel-gdext-smoke.XXXXXX)"

cleanup_logs() {
	if [[ "$LOG_DIR" == /tmp/voxel-gdext-smoke.* ]]; then
		rm -rf -- "$LOG_DIR"
	else
		echo "refusing to remove unexpected smoke log directory: $LOG_DIR" >&2
		return 1
	fi
}
trap cleanup_logs EXIT

run_with_deadline() {
	if [[ "${GODOT_SMOKE_FORCE_WATCHDOG:-0}" != "1" ]]; then
		if command -v timeout >/dev/null 2>&1; then
			timeout "$TIMEOUT_SECONDS" "$@"
			return
		fi
		if command -v gtimeout >/dev/null 2>&1; then
			gtimeout "$TIMEOUT_SECONDS" "$@"
			return
		fi
	fi

	# Portable fallback for macOS and minimal systems without GNU coreutils.
	local deadline_marker
	deadline_marker="$(mktemp "$LOG_DIR/deadline.XXXXXX")"
	"$@" &
	local command_pid=$!
	(
		sleep "$TIMEOUT_SECONDS"
		if kill -0 "$command_pid" 2>/dev/null; then
			printf 'timed_out\n' > "$deadline_marker"
			if command -v pkill >/dev/null 2>&1; then
				pkill -TERM -P "$command_pid" 2>/dev/null || true
			fi
			kill -TERM "$command_pid" 2>/dev/null || true
			sleep 5
			if command -v pkill >/dev/null 2>&1; then
				pkill -KILL -P "$command_pid" 2>/dev/null || true
			fi
			kill -KILL "$command_pid" 2>/dev/null || true
		fi
	) >/dev/null 2>&1 &
	local watchdog_pid=$!
	local command_status
	if wait "$command_pid"; then
		command_status=0
	else
		command_status=$?
	fi
	kill "$watchdog_pid" 2>/dev/null || true
	wait "$watchdog_pid" 2>/dev/null || true
	if [[ -s "$deadline_marker" ]]; then
		return 124
	fi
	return "$command_status"
}

run_godot_check() {
	local label="$1"
	shift
	local log_file
	log_file="$(mktemp "$LOG_DIR/check.XXXXXX")"
	local -a pipeline_status

	set +e
	run_with_deadline "$@" 2>&1 | tee "$log_file"
	pipeline_status=("${PIPESTATUS[@]}")
	set -e

	if (( pipeline_status[1] != 0 )); then
		echo "smoke check '$label' could not write its diagnostic log" >&2
		return "${pipeline_status[1]}"
	fi
	if (( pipeline_status[0] != 0 )); then
		echo "smoke check '$label' exited ${pipeline_status[0]}" >&2
		return "${pipeline_status[0]}"
	fi
	if grep -E -q '\[panic |panicked at|fatal runtime error' "$log_file"; then
		echo "smoke check '$label' emitted a fatal Rust runtime diagnostic" >&2
		return 1
	fi
	# A GDScript error aborts the function it is in: the assertions after it
	# never run, so the scene would still report "0 failure(s)".
	if grep -E -q '^SCRIPT ERROR:|Parse Error:' "$log_file"; then
		echo "smoke check '$label' hit a GDScript error; later assertions were skipped" >&2
		return 1
	fi
	# A terrain that fails to shut down leaves its bookkeeping inconsistent;
	# scenes trigger other errors on purpose, which say what was refused.
	if grep -E -q 'shutdown failed|residency mismatch' "$log_file"; then
		echo "smoke check '$label' left a terrain that could not shut down" >&2
		return 1
	fi
	# Instances left behind at exit are only a warning Godot prints, while the
	# scene still reports its failures and exits 0: a handler of a signal that
	# captures what emits it, or an object the port does not let go of.
	if grep -E -q 'ObjectDB instances leaked at exit' "$log_file"; then
		echo "smoke check '$label' left instances behind at exit" >&2
		return 1
	fi
}

while [[ $# -gt 0 ]]; do
	case "$1" in
		--release) PROFILE="release"; shift;;
		--script-callbacks) SCRIPT_CALLBACKS=1; shift;;
		*) echo "unknown arg: $1" >&2; exit 2;;
	esac
done

cd "$REPO_RUST"
echo ">> building voxel-gdext ($PROFILE${SCRIPT_CALLBACKS:+, script-callbacks})..."
BUILD_ARGS=(-p voxel-gdext)
if [[ "$PROFILE" == "release" ]]; then
	BUILD_ARGS+=(--release)
fi
if [[ -n "${SCRIPT_CALLBACKS:-}" ]]; then
	BUILD_ARGS+=(--features script-callbacks)
fi
cargo build "${BUILD_ARGS[@]}"

# Copy the artifact next to the .gdextension (which points at res://libvoxel_gdext.so).
EXT="so"; [[ "$(uname -s)" == "Darwin" ]] && EXT="dylib"
SRC="$REPO_RUST/target/$PROFILE/libvoxel_gdext.$EXT"
DST="$SCRIPT_DIR/libvoxel_gdext.$EXT"
cp -f "$SRC" "$DST"
echo ">> copied $SRC -> $DST ($(wc -c < "$DST") bytes)"
ls -l "$DST" "$SCRIPT_DIR/voxel_gdext.gdextension"

echo
echo ">> [1/19] API test (class registration, func surface, property usage, hints)..."
run_godot_check "API" \
	"$GODOT" --headless --path "$SCRIPT_DIR" --verbose api_test.tscn

echo
echo ">> [2/19] runtime paging test (terrain + generator + viewer, real frames)..."
run_godot_check "runtime paging" \
	"$GODOT" --headless --path "$SCRIPT_DIR" runtime_scene.tscn

echo
echo ">> [3/19] smoke scene (VoxelTerrain node in a scene)..."
run_godot_check "smoke scene" \
	"$GODOT" --headless --path "$SCRIPT_DIR" smoke_test.tscn

echo
echo ">> [4/19] runtime correctness (remesh + unload + safety + persistence)..."
run_godot_check "runtime correctness" \
	"$GODOT" --headless --path "$SCRIPT_DIR" runtime_correctness.tscn

echo
echo ">> [5/19] 3-LOD Variable LOD integration (multi-LOD paging, split/join, negatives)..."
run_godot_check "variable lod 3" \
	"$GODOT" --headless --path "$SCRIPT_DIR" variable_lod_3.tscn

echo
echo ">> [6/19] blocky library on terrain (type channel + baked cube)..."
run_godot_check "blocky terrain" \
	"$GODOT" --headless --path "$SCRIPT_DIR" blocky_terrain.tscn

echo
echo ">> [7/19] voxel tools (buffer/terrain/LOD tools + blocky library terrain)..."
run_godot_check "voxel tools" \
	"$GODOT" --headless --path "$SCRIPT_DIR" voxel_tool.tscn

echo
echo ">> [8/19] graph function (typed nodes, wires, parameters, sub-functions, save and load)..."
run_godot_check "graph function" \
	"$GODOT" --headless --path "$SCRIPT_DIR" graph_function.tscn

echo
echo ">> [9/19] instancer streaming on terrain (per-block spawn + unload)..."
run_godot_check "instancer streaming" \
	"$GODOT" --headless --path "$SCRIPT_DIR" instancer_streaming.tscn

echo
echo ">> [10/19] instancer library (items, mesh levels, removals, edits)..."
run_godot_check "instancer library" \
	"$GODOT" --headless --path "$SCRIPT_DIR" instancer_library.tscn

echo
echo
echo ">> [11/19] instancer collision (collider bodies, distance limit, up_mode, fading)..."
run_godot_check "instancer collision" \
	"$GODOT" --headless --path "$SCRIPT_DIR" instancer_collision.tscn

echo ">> [12/19] mesher API (base paddings, transvoxel, cubes, blocky, palette)..."
run_godot_check "mesher api" \
	"$GODOT" --headless --path "$SCRIPT_DIR" mesher_api.tscn

echo
echo ">> [13/19] modifiers (sphere and mesh shapes changing a LOD terrain)..."
run_godot_check "modifiers" \
	"$GODOT" --headless --path "$SCRIPT_DIR" modifiers.tscn

echo ">> [14/19] LOD terrain API (region extent, look, collision by level, debug draw, scene dump)..."
run_godot_check "lod terrain api" \
	"$GODOT" --headless --path "$SCRIPT_DIR" lod_terrain_api.tscn

echo
echo ">> [15/19] blocky parity (cube tiles, library, model round trip, raycasts, materials, box mover)..."
run_godot_check "blocky parity" \
	"$GODOT" --headless --path "$SCRIPT_DIR" blocky_parity.tscn

echo
echo ">> [16/19] type library (attributes, ids, lookups, rotations, save and load, terrain)..."
run_godot_check "type library" \
	"$GODOT" --headless --path "$SCRIPT_DIR" type_library.tscn

echo
# A build without the feature `script-callbacks` has no script classes, and
# that check cannot even parse: the driver skips it there.
if "$GODOT" --headless --path "$SCRIPT_DIR" --script has_script_classes.gd 2>/dev/null | grep -q "script-classes: present"; then
	echo ">> [17/19] script classes (a generator and a stream written in GDScript, called on the paging threads)..."
	run_godot_check "script classes" \
		"$GODOT" --headless --path "$SCRIPT_DIR" script_classes.tscn
else
	echo ">> [17/19] script classes: skipped, this library was built without the script-callbacks feature"
fi

echo
echo ">> [18/19] replication (edited blocks of a terrain reach another as byte frames)..."
run_godot_check "replication" \
	"$GODOT" --headless --path "$SCRIPT_DIR" replication.tscn

echo ">> [19/19] persistence (every stored property of every class survives a save and a load)..."
run_godot_check "persistence" \
	"$GODOT" --headless --path "$SCRIPT_DIR" persistence.tscn

echo
echo ">> all smoke tests complete"
