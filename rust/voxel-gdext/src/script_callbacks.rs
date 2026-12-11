//! Generators and streams written in GDScript.
//!
//! `VoxelGeneratorScript` and `VoxelStreamScript` are the bases a GDScript extends to fill or
//! store voxel blocks itself. Their callbacks run on the paging threads, as upstream's do, which
//! needs the thread-safe bindings of gdext's `experimental-threads` feature.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use godot::classes::{Engine, Script};
use godot::obj::InstanceId;
use godot::prelude::*;

use voxel_core::generators::base::{GenResult, VoxelGenerator, VoxelQueryData};
use voxel_core::storage::{Allocator, SharedVoxelGenerator, VoxelBuffer};
use voxel_core::streams::{
    LoadResult, StreamResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream, VoxelStreamError,
};

use crate::streams::{
    COMPRESSION_MODE_LZ4, RESULT_BLOCK_FOUND, RESULT_BLOCK_NOT_FOUND, RESULT_ERROR,
};
use crate::voxel_buffer::VoxelBufferGD;

// ---------------------------------------------------------------------------
// Keeping a script resource alive for the paging threads
// ---------------------------------------------------------------------------

/// A reference that is let go of only when asked to: one still held when the main thread
/// ends stays, since the engine is gone by then.
struct Held(Option<Gd<Object>>);

impl Held {
    /// Hand the reference over, to be dropped here on the main thread.
    fn take(&mut self) -> Option<Gd<Object>> {
        self.0.take()
    }
}

impl Drop for Held {
    fn drop(&mut self) {}
}

thread_local! {
    /// The script resources kept for the paging threads, each under the slot of the ticket
    /// holding it.
    static KEPT: RefCell<HashMap<u64, Held>> = RefCell::new(HashMap::new());
}

/// The slots of the tickets that went, waiting for the main thread.
static RELEASES: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Whether `RELEASES` has a slot to let go.
static RELEASE_PENDING: AtomicBool = AtomicBool::new(false);

static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

/// A script resource that the paging threads call back into.
///
/// gdext keeps a `Gd` on the thread that created it: it is neither `Send` nor `Sync`. So the
/// engine holds only the instance ID, and the strong reference stays here, on the main thread,
/// as long as the engine object does. When the last of them is gone the reference is queued,
/// and [`release_kept`] lets it go the next time the main thread comes by.
pub(crate) struct ScriptTicket {
    instance: InstanceId,
    /// The slot of the reference this ticket holds in `KEPT`.
    slot: u64,
}

impl ScriptTicket {
    /// Keep `object` alive for the paging threads. Main thread.
    pub(crate) fn keep<T: Inherits<Object>>(object: &Gd<T>) -> Self {
        let slot = NEXT_SLOT.fetch_add(1, Ordering::Relaxed);
        KEPT.with(|kept| {
            kept.borrow_mut()
                .insert(slot, Held(Some(object.clone().upcast::<Object>())));
        });
        Self {
            instance: object.instance_id(),
            slot,
        }
    }

    /// Resolve the kept object on the calling thread and hand it to `with`, or answer
    /// `gone` if the object is no more, which no live ticket lets happen.
    fn with<T: GodotClass, R>(&self, with: impl FnOnce(Gd<T>) -> R, gone: impl FnOnce() -> R) -> R {
        match Gd::<T>::try_from_instance_id(self.instance) {
            Ok(object) => with(object),
            Err(_) => gone(),
        }
    }
}

impl Drop for ScriptTicket {
    fn drop(&mut self) {
        RELEASES
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .push(self.slot);
        RELEASE_PENDING.store(true, Ordering::Release);
    }
}

/// Let go of the script resources no engine object uses any more. Main thread.
pub(crate) fn release_kept() {
    if !RELEASE_PENDING.load(Ordering::Acquire) {
        return;
    }
    RELEASE_PENDING.store(false, Ordering::Release);
    let slots: Vec<u64> = RELEASES
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .drain(..)
        .collect();
    if slots.is_empty() {
        return;
    }
    let objects: Vec<_> = KEPT.with(|kept| {
        let mut kept = kept.borrow_mut();
        slots
            .into_iter()
            .filter_map(|slot| kept.remove(&slot))
            .filter_map(|mut held| held.take())
            .collect()
    });
    // Dropped outside the borrow: a script may react to its resource going away.
    drop(objects);
}

// ---------------------------------------------------------------------------
// The script on a resource
// ---------------------------------------------------------------------------

/// The script on `object`, when it is one the engine runs where it is: in the editor only a
/// `@tool` script is run. Main thread.
fn running_script(object: &Gd<impl Inherits<Object>>) -> Option<Gd<Script>> {
    let script = object
        .clone()
        .upcast::<Object>()
        .get("script")
        .try_to::<Gd<Script>>()
        .ok()?;
    if Engine::singleton().is_editor_hint() && !script.is_tool() {
        return None;
    }
    Some(script)
}

fn implements(script: &Option<Gd<Script>>, callback: &str) -> bool {
    script
        .as_ref()
        .is_some_and(|script| script.has_script_method(callback))
}

/// How a warning names the script of a resource.
fn script_name(script: &Option<Gd<Script>>) -> GString {
    script
        .as_ref()
        .and_then(|script| script.get("resource_path").try_to::<GString>().ok())
        .filter(|path| !path.is_empty())
        .unwrap_or_else(|| "the script of the resource".to_godot())
}

/// Whether the editor runs game scripts: false in a game.
fn in_editor() -> bool {
    Engine::singleton().is_editor_hint()
}

// ---------------------------------------------------------------------------
// Handing a core buffer to a script
// ---------------------------------------------------------------------------

/// Wrap a fresh buffer, made after `model` (its format, its size, its heap), for a script to
/// fill. Any thread.
fn fresh_wrapper(model: &VoxelBuffer) -> Gd<VoxelBufferGD> {
    let mut wrapper = VoxelBuffer::new(Allocator::Default);
    wrapper.copy_format(model);
    wrapper.create(model.size());
    Gd::from_init_fn(|base| VoxelBufferGD::from_core(base, wrapper))
}

/// Wrap a copy of `source` for a script to read and keep. Any thread.
fn copied_wrapper(source: &VoxelBuffer) -> Gd<VoxelBufferGD> {
    Gd::from_init_fn(|base| VoxelBufferGD::from_core(base, source.copy_to_owned()))
}

/// Take the buffer back out of a wrapper the script is done with.
fn take_buffer(wrapper: &mut Gd<VoxelBufferGD>) -> VoxelBuffer {
    std::mem::replace(
        wrapper.bind_mut().core_buffer_mut(),
        VoxelBuffer::new(Allocator::Default),
    )
}

// ---------------------------------------------------------------------------
// VoxelGeneratorScript
// ---------------------------------------------------------------------------

/// Base class for custom generators defined with a script.
///
/// The script fills blocks on the paging threads, as it does upstream, so it must keep away
/// from the scene tree and from anything else only the main thread may touch.
///
/// ```gdscript
/// extends VoxelGeneratorScript
///
/// func _generate_block(out_buffer: VoxelBuffer, origin_in_voxels: Vector3i, lod: int) -> void:
///     out_buffer.fill(1, VoxelBuffer.CHANNEL_TYPE)
/// ```
#[derive(GodotClass)]
#[class(base = Resource, tool)]
pub struct VoxelGeneratorScript {
    base: Base<Resource>,
}

#[godot_api]
impl IResource for VoxelGeneratorScript {
    fn init(base: Base<Resource>) -> Self {
        Self { base }
    }
}

#[godot_api]
impl VoxelGeneratorScript {
    /// The script fills a block: `_generate_block(out_buffer, origin_in_voxels, lod)`.
    ///
    /// `out_buffer` is a new buffer, empty as the terrain's format makes one, with the size of
    /// the block; what it holds when the script returns is the block. `origin_in_voxels` is
    /// the lower corner of the block in LOD0 voxels and `lod` its level of detail. The buffer
    /// is only good for the call: it is empty again afterwards.
    #[func(virtual, gd_self)]
    fn generate_block(
        _this: Gd<Self>,
        _out_buffer: Gd<VoxelBufferGD>,
        _origin_in_voxels: Vector3i,
        _lod: i32,
    ) {
        // A script without the callback leaves the block empty.
    }

    /// Which channels the script writes, as a bitmask: `_get_used_channels_mask()`. A script
    /// without it reports none.
    #[func(virtual, gd_self)]
    fn get_used_channels_mask(_this: Gd<Self>) -> i64 {
        0
    }

    /// The generator the paging threads go through, keeping this resource alive meanwhile.
    /// Main thread.
    pub(crate) fn create_core_generator(&self, this: &Gd<Self>) -> SharedVoxelGenerator {
        let script = running_script(this);
        if !implements(&script, "_generate_block") && !in_editor() {
            godot_warn!(
                "VoxelGeneratorScript: {} does not implement _generate_block, so nothing is generated",
                script_name(&script)
            );
        }
        Arc::new(ScriptGenerator {
            ticket: ScriptTicket::keep(this),
        })
    }
}

/// Fills `out` through the script, from a paging thread or the main thread.
fn generate_script_block(
    script: &Gd<VoxelGeneratorScript>,
    out: &mut VoxelBuffer,
    origin: Vector3i,
    lod: i32,
) {
    let mut wrapper = fresh_wrapper(out);
    VoxelGeneratorScript::generate_block(script.clone(), wrapper.clone(), origin, lod);
    *out = take_buffer(&mut wrapper);
}

/// The generator behind a `VoxelGeneratorScript`, for the paging threads.
struct ScriptGenerator {
    ticket: ScriptTicket,
}

impl VoxelGenerator for ScriptGenerator {
    fn generate_block(&self, input: VoxelQueryData<'_>) -> GenResult {
        let lod = i32::try_from(input.lod).unwrap_or(i32::MAX);
        let origin = input.origin_in_voxels;
        self.ticket.with(
            |script: Gd<VoxelGeneratorScript>| {
                generate_script_block(
                    &script,
                    input.buffer,
                    Vector3i::new(origin.x, origin.y, origin.z),
                    lod,
                )
            },
            || (),
        );
        GenResult::default()
    }

    fn used_channels_mask(&self) -> u32 {
        self.ticket
            .with(
                |script: Gd<VoxelGeneratorScript>| {
                    VoxelGeneratorScript::get_used_channels_mask(script)
                },
                || 0,
            )
            .clamp(0, i64::from(u32::MAX)) as u32
    }
}

// ---------------------------------------------------------------------------
// VoxelStreamScript
// ---------------------------------------------------------------------------

/// Base class for custom streams defined with a script.
///
/// The script loads and saves blocks on the paging threads, as it does upstream, so it must be
/// written to work from several threads at once and keep away from the scene tree.
///
/// ```gdscript
/// extends VoxelStreamScript
///
/// func _load_voxel_block(out_buffer: VoxelBuffer, position_in_blocks: Vector3i, lod: int) -> int:
///     if not has_block(position_in_blocks):
///         return RESULT_BLOCK_NOT_FOUND
///     out_buffer.fill(1, VoxelBuffer.CHANNEL_TYPE)
///     return RESULT_BLOCK_FOUND
/// ```
#[derive(GodotClass)]
#[class(base = Resource, tool)]
pub struct VoxelStreamScript {
    base: Base<Resource>,
    /// Inherited `compression_mode` (backing field): 0 None, 1 LZ4, 2 ZSTD. The script
    /// decides itself what it does with it.
    compression_mode_value: i32,
    /// The inherited `save_generator_output`, as the paging threads read it.
    save_generator_output_flag: Arc<AtomicBool>,
    /// The inherited GDScript-facing `save_generator_output` property.
    #[export]
    #[var(get = get_save_generator_output, set = set_save_generator_output)]
    save_generator_output: PhantomVar<bool>,
    /// The inherited GDScript-facing `compression_mode` property.
    #[export]
    #[var(hint = ENUM, hint_string = "None,LZ4,ZSTD", get = get_compression_mode, set = set_compression_mode)]
    compression_mode: PhantomVar<i32>,
}

#[godot_api]
impl IResource for VoxelStreamScript {
    fn init(base: Base<Resource>) -> Self {
        Self {
            base,
            compression_mode_value: COMPRESSION_MODE_LZ4,
            save_generator_output_flag: Arc::new(AtomicBool::new(false)),
            save_generator_output: PhantomVar::default(),
            compression_mode: PhantomVar::default(),
        }
    }
}

#[godot_api]
impl VoxelStreamScript {
    /// An error occurred when loading the block; the request will be aborted.
    #[constant]
    const RESULT_ERROR: i64 = RESULT_ERROR as i64;

    /// The block was not found; the requester may fall back on a generator.
    #[constant]
    const RESULT_BLOCK_NOT_FOUND: i64 = RESULT_BLOCK_NOT_FOUND as i64;

    /// The block was found.
    #[constant]
    const RESULT_BLOCK_FOUND: i64 = RESULT_BLOCK_FOUND as i64;

    /// The script loads a block: `_load_voxel_block(out_buffer, position_in_blocks, lod)`.
    ///
    /// `out_buffer` is a new, empty buffer with the format and the size blocks are loaded
    /// with. The script returns `RESULT_BLOCK_FOUND` with the block in the buffer, or
    /// `RESULT_BLOCK_NOT_FOUND`, which lets the terrain fall back on its generator. A script
    /// without the callback finds nothing.
    #[func(virtual, gd_self)]
    fn load_voxel_block(
        _this: Gd<Self>,
        _out_buffer: Gd<VoxelBufferGD>,
        _position_in_blocks: Vector3i,
        _lod: i32,
    ) -> i64 {
        RESULT_BLOCK_NOT_FOUND as i64
    }

    /// The script stores a block: `_save_voxel_block(buffer, position_in_blocks, lod)`.
    /// `buffer` is a copy the script may keep.
    #[func(virtual, gd_self)]
    fn save_voxel_block(
        _this: Gd<Self>,
        _buffer: Gd<VoxelBufferGD>,
        _position_in_blocks: Vector3i,
        _lod: i32,
    ) {
        // A script without the callback stores nothing.
    }

    /// Which channels the script stores, as a bitmask:
    /// `_get_used_channels_mask()`. A script without it reports none.
    #[func(virtual, gd_self)]
    fn get_used_channels_mask(_this: Gd<Self>) -> i64 {
        0
    }

    // ----- The surface upstream gives VoxelStream -----

    /// Does nothing: the script has no cache of the engine's to flush.
    #[func]
    fn flush(&self) {}

    /// Size of a stream block in voxels: 16³, the engine's default.
    #[func]
    fn get_block_size(&self) -> Vector3 {
        Vector3::new(16.0, 16.0, 16.0)
    }

    /// Compression algorithm the stream uses when saving blocks (0=None, 1=LZ4, 2=ZSTD).
    /// Inherited from `VoxelStream`.
    #[func]
    fn get_compression_mode(&self) -> i32 {
        self.compression_mode_value
    }

    #[func]
    fn set_compression_mode(&mut self, mode: i32) {
        if let Err(reason) = crate::streams::compression_from_mode(mode) {
            godot_error!("VoxelStreamScript.set_compression_mode: {reason}");
            return;
        }
        self.compression_mode_value = mode;
    }

    /// Whether the blocks a generator fills are kept in the stream as the terrain loads them.
    /// Inherited from `VoxelStream`.
    #[func]
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output_flag.load(Ordering::Relaxed)
    }

    #[func]
    fn set_save_generator_output(&mut self, enabled: bool) {
        self.save_generator_output_flag
            .store(enabled, Ordering::Relaxed);
    }

    /// The stream the paging threads go through, keeping this resource alive meanwhile.
    /// Main thread.
    pub(crate) fn core_stream(&self, this: &Gd<Self>) -> Arc<dyn VoxelStream> {
        let script = running_script(this);
        if !implements(&script, "_load_voxel_block")
            && !implements(&script, "_save_voxel_block")
            && !in_editor()
        {
            godot_warn!(
                "VoxelStreamScript: {} implements neither _load_voxel_block nor _save_voxel_block",
                script_name(&script)
            );
        }
        Arc::new(ScriptStream {
            ticket: ScriptTicket::keep(this),
            save_generator_output: self.save_generator_output_flag.clone(),
        })
    }
}

/// Loads a block through the script, from a paging thread or the main thread.
fn load_script_block(
    script: &Gd<VoxelStreamScript>,
    out: &mut VoxelBuffer,
    position: Vector3i,
    lod_index: u8,
) -> StreamResult<LoadResult> {
    let mut wrapper = fresh_wrapper(out);
    let code = VoxelStreamScript::load_voxel_block(
        script.clone(),
        wrapper.clone(),
        position,
        i32::from(lod_index),
    );
    let code = i32::try_from(code).unwrap_or(i32::MAX);
    match code {
        RESULT_BLOCK_FOUND => {
            *out = take_buffer(&mut wrapper);
            Ok(LoadResult::Found)
        }
        RESULT_BLOCK_NOT_FOUND => Ok(LoadResult::NotFound),
        RESULT_ERROR => Err(VoxelStreamError::Callback(
            "_load_voxel_block answered RESULT_ERROR".to_string(),
        )),
        other => Err(VoxelStreamError::Callback(format!(
            "_load_voxel_block answered {other}, which is not a RESULT_* code of VoxelStream"
        ))),
    }
}

/// Saves a block through the script, from a paging thread or the main thread.
fn save_script_block(
    script: &Gd<VoxelStreamScript>,
    buffer: &VoxelBuffer,
    position: Vector3i,
    lod_index: u8,
) -> StreamResult<()> {
    VoxelStreamScript::save_voxel_block(
        script.clone(),
        copied_wrapper(buffer),
        position,
        i32::from(lod_index),
    );
    Ok(())
}

/// The stream behind a `VoxelStreamScript`, for the paging threads.
struct ScriptStream {
    ticket: ScriptTicket,
    save_generator_output: Arc<AtomicBool>,
}

impl VoxelStream for ScriptStream {
    fn get_save_generator_output(&self) -> bool {
        self.save_generator_output.load(Ordering::Relaxed)
    }

    fn load_voxel_block(&self, query: VoxelLoadQuery<'_>) -> StreamResult<LoadResult> {
        let lod_index = query.lod_index;
        let position = query.position_in_blocks;
        self.ticket.with(
            |script: Gd<VoxelStreamScript>| {
                load_script_block(
                    &script,
                    query.voxel_buffer,
                    Vector3i::new(position.x, position.y, position.z),
                    lod_index,
                )
            },
            || {
                Err(VoxelStreamError::Callback(
                    "the script resource of the stream is gone".to_string(),
                ))
            },
        )
    }

    fn save_voxel_block(&self, query: VoxelSaveQuery<'_>) -> StreamResult<()> {
        let lod_index = query.lod_index;
        let position = query.position_in_blocks;
        self.ticket.with(
            |script: Gd<VoxelStreamScript>| {
                save_script_block(
                    &script,
                    query.voxel_buffer,
                    Vector3i::new(position.x, position.y, position.z),
                    lod_index,
                )
            },
            || {
                Err(VoxelStreamError::Callback(
                    "the script resource of the stream is gone".to_string(),
                ))
            },
        )
    }

    fn get_used_channels_mask(&self) -> u8 {
        self.ticket
            .with(
                |script: Gd<VoxelStreamScript>| VoxelStreamScript::get_used_channels_mask(script),
                || 0,
            )
            .clamp(0, 255) as u8
    }
}
