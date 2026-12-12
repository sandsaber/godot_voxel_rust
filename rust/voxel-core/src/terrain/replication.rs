//! `terrain::replication` — the edited blocks an authoritative terrain
//! sends to the clients that watch them. The decisions are recorded in
//! [doc/source/multiplayer.md](../../../../doc/source/multiplayer.md).
//!
//! - The **server** is the only one that writes. [`ReplicationServer`] keeps
//!   one interest box per peer and, when polled for a peer, hands out a
//!   snapshot of each edited block in that box whose revision the peer has
//!   not had yet. A block the generator makes is never sent: the client makes
//!   it the same way.
//! - The **client** takes a snapshot through [`ReplicationClient`]. A block
//!   its terrain holds is written in place. One it does not hold yet is kept
//!   in a cache that answers the terrain's loads before its own stream, so
//!   the block is edited the first time the client sees it, and again when it
//!   comes back after the client unloaded it.
//!
//! A message is a byte frame, for any transport: the MultiplayerAPI of a
//! game, ENet, WebSocket or UDP. Nothing here opens a connection.
//!
//! What is not here: edit deltas (an edit goes as whole blocks), blocks
//! above LOD0 (the client meshes its own) and anything a client would send
//! but a request.

use crate::math::{Box3i, Vector3i};
use crate::storage::{Allocator, VoxelBuffer};
use crate::streams::block_serializer;
use crate::streams::{
    LoadResult, StreamResult, VoxelLoadQuery, VoxelSaveQuery, VoxelStream, VoxelStreamError,
};
use crate::terrain::area_finder::{box_subtraction, AreaError, AreaId, VoxelAreaFinder};
use crate::terrain::voxel_terrain_core::VoxelTerrainCore;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

pub const PROTOCOL_VERSION: u16 = 1;

const MSG_KIND_SNAPSHOT: u8 = 1;

/// Snapshots one poll hands out for a peer at the most. The rest waits for
/// its next poll: the poll runs on the main thread, and compressing a whole
/// edited area at once would hold a frame.
pub const MAX_SNAPSHOTS_PER_POLL: usize = 128;

/// Blocks a client keeps for the terrain when it does not hold them: those
/// the server sent ahead of its paging, and those it unloads.
pub const DEFAULT_CLIENT_CACHE_BLOCKS: usize = 16384;

/// What those blocks may take in compressed form.
pub const DEFAULT_CLIENT_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Changes the server keeps for the peers to catch up on. Beyond that, a
/// peer that did not poll in time is shown every edited block instead.
const MAX_RECORDED_CHANGES: usize = 1 << 16;

/// A serialized block snapshot: one LOD0 block in the v4 serializer bytes
/// (the same envelope region files store), with its server-side revision.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSnapshot {
    pub position_in_blocks: Vector3i,
    pub lod_index: u8,
    pub block_revision: u64,
    pub payload: Vec<u8>,
}

impl BlockSnapshot {
    /// Serialize as a length-prefixed frame: `u8 kind | u16 version |
    /// i32 x | i32 y | i32 z | u8 lod | u64 revision | u32 payload_len |
    /// payload`.
    pub fn encode(&self, dst: &mut Vec<u8>) {
        use crate::io::serialization::MemoryWriter;
        let mut w = MemoryWriter::little(dst);
        w.store_8(MSG_KIND_SNAPSHOT);
        w.store_16(PROTOCOL_VERSION);
        w.store_32(self.position_in_blocks.x as u32);
        w.store_32(self.position_in_blocks.y as u32);
        w.store_32(self.position_in_blocks.z as u32);
        w.store_8(self.lod_index);
        w.store_64(self.block_revision);
        w.store_32(self.payload.len() as u32);
        w.store_buffer(&self.payload);
    }

    /// Decode one frame from `src`; returns `None` on any mismatch
    /// (malformed frame, unknown version, truncated payload).
    pub fn decode(src: &[u8]) -> Option<BlockSnapshot> {
        use crate::io::serialization::{Endianness, MemoryReader};
        let mut r = MemoryReader::new(src, Endianness::LittleEndian);
        if r.try_get_8()? != MSG_KIND_SNAPSHOT {
            return None;
        }
        if r.try_get_16()? != PROTOCOL_VERSION {
            return None;
        }
        let x = r.try_get_32()? as i32;
        let y = r.try_get_32()? as i32;
        let z = r.try_get_32()? as i32;
        let lod_index = r.try_get_8()?;
        // The boundary is LOD0-only by design (multiplayer.md); a hostile
        // or version-skewed frame must die here, not two layers down in a
        // storage assert.
        if lod_index != 0 {
            return None;
        }
        let block_revision = r.try_get_64()?;
        let len = r.try_get_32()? as usize;
        let payload = r.try_take(len)?.to_vec();
        if r.remaining() != 0 {
            return None;
        }
        Some(BlockSnapshot {
            position_in_blocks: Vector3i::new(x, y, z),
            lod_index,
            block_revision,
            payload,
        })
    }

    /// Decompress + deserialize the payload into `out` (the exact path a
    /// region-file load takes, `DecodeLimits`-guarded).
    pub fn materialize(&self, out: &mut VoxelBuffer) -> bool {
        block_serializer::decompress_and_deserialize(&self.payload, out).is_ok()
    }
}

/// The snapshots a client keeps for blocks its terrain does not hold: those
/// that arrived before the terrain loaded them, and those it unloaded. The
/// load tasks of the terrain read it and its replicator writes it, so both
/// go through the one lock. The least recently used block goes first when
/// the cache is full; a block evicted that way is the generator's again on
/// the client until the server sends it next.
#[derive(Debug)]
pub struct RemoteBlockCache {
    state: Mutex<CacheState>,
    max_blocks: usize,
    max_bytes: usize,
}

#[derive(Debug, Default)]
struct CacheState {
    blocks: HashMap<Vector3i, CachedBlock>,
    bytes: usize,
    /// Counts the uses of the entries. The lowest count is the one used
    /// longest ago.
    clock: u64,
}

#[derive(Debug)]
struct CachedBlock {
    revision: u64,
    payload: Vec<u8>,
    last_used: u64,
}

impl RemoteBlockCache {
    /// A cache of at most `max_blocks` blocks whose payloads take at most
    /// `max_bytes` together.
    pub fn new(max_blocks: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState::default()),
            max_blocks,
            max_bytes,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, CacheState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// The revision of the snapshot kept for a block, when there is one.
    pub fn revision(&self, position: Vector3i) -> Option<u64> {
        let state = self.lock();
        state.blocks.get(&position).map(|block| block.revision)
    }

    /// A copy of the snapshot kept for a block, with its revision. Reading
    /// a block counts as using it.
    pub fn payload(&self, position: Vector3i) -> Option<(u64, Vec<u8>)> {
        let mut state = self.lock();
        state.clock = state.clock.wrapping_add(1);
        let now = state.clock;
        let block = state.blocks.get_mut(&position)?;
        block.last_used = now;
        Some((block.revision, block.payload.clone()))
    }

    /// Keep the snapshot of a block, in place of the one kept for it. Not
    /// kept, and `false`, when the payload alone is half the cache: such a
    /// block would empty the cache around it.
    pub fn insert(&self, position: Vector3i, revision: u64, payload: &[u8]) -> bool {
        if self.max_blocks == 0 || payload.len() > self.max_bytes / 2 {
            return false;
        }
        let mut state = self.lock();
        state.clock = state.clock.wrapping_add(1);
        let now = state.clock;
        if let Some(old) = state.blocks.insert(
            position,
            CachedBlock {
                revision,
                payload: payload.to_vec(),
                last_used: now,
            },
        ) {
            state.bytes -= old.payload.len();
        }
        state.bytes += payload.len();
        if state.blocks.len() > self.max_blocks || state.bytes > self.max_bytes {
            evict_least_recently_used(&mut state, self.max_blocks, self.max_bytes);
        }
        true
    }

    /// Forget every snapshot.
    pub fn clear(&self) {
        let mut state = self.lock();
        state.blocks.clear();
        state.bytes = 0;
    }

    /// How many blocks the cache keeps.
    pub fn len(&self) -> usize {
        self.lock().blocks.len()
    }

    /// Whether the cache keeps no block.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Brings a full cache down to seven eighths, so that the next eviction is
/// that many blocks away and the walk over the entries is paid rarely.
fn evict_least_recently_used(state: &mut CacheState, max_blocks: usize, max_bytes: usize) {
    let keep_blocks = max_blocks - max_blocks / 8;
    let keep_bytes = max_bytes - max_bytes / 8;
    let mut order: Vec<(u64, Vector3i)> = state
        .blocks
        .iter()
        .map(|(position, block)| (block.last_used, *position))
        .collect();
    order.sort_unstable_by_key(|(last_used, _)| *last_used);
    for (_, position) in order {
        if state.blocks.len() <= keep_blocks && state.bytes <= keep_bytes {
            break;
        }
        if let Some(block) = state.blocks.remove(&position) {
            state.bytes -= block.payload.len();
        }
    }
}

/// The stream of a client terrain: the snapshots the server sent come
/// before what the terrain's own stream holds. A block comes from a snapshot
/// as loaded, which is how a block a stream held is reported: it is an edit
/// that the terrain saves and unloads like any other. Everything else is
/// the terrain's stream.
struct RemoteBlockStream {
    inner: Arc<dyn VoxelStream>,
    cache: Arc<RemoteBlockCache>,
    /// The block size of the terrain, which every snapshot kept for it has.
    block_size: i32,
}

impl RemoteBlockStream {
    /// Puts a kept snapshot into the buffer a load filled, or refuses it.
    fn decode(&self, payload: &[u8], buffer: &mut VoxelBuffer) -> StreamResult<LoadResult> {
        block_serializer::decompress_and_deserialize(payload, buffer).map_err(|error| {
            VoxelStreamError::CorruptData(format!(
                "a snapshot the server sent does not decode: {error}"
            ))
        })?;
        // A snapshot that is not a block of this terrain is a setup the
        // player has to see, not a block to quietly drop or to hand over of
        // another size than the terrain expects.
        if buffer.size() != Vector3i::splat(self.block_size) {
            return Err(VoxelStreamError::BlockFormatMismatch(format!(
                "a snapshot the server sent is a block of {:?}, where the terrain has blocks of {}",
                buffer.size(),
                self.block_size
            )));
        }
        Ok(LoadResult::Found)
    }
}

impl VoxelStream for RemoteBlockStream {
    fn load_voxel_block(&self, query: VoxelLoadQuery<'_>) -> StreamResult<LoadResult> {
        if query.lod_index == 0 {
            if let Some((_, payload)) = self.cache.payload(query.position_in_blocks) {
                return self.decode(&payload, query.voxel_buffer);
            }
        }
        self.inner.load_voxel_block(query)
    }

    fn load_voxel_blocks(
        &self,
        queries: &mut [VoxelLoadQuery<'_>],
    ) -> Vec<StreamResult<LoadResult>> {
        // The cached blocks are answered here. The rest goes to the terrain's
        // stream together, where its own batching still applies.
        let mut answers: Vec<StreamResult<LoadResult>> = Vec::with_capacity(queries.len());
        let mut rest = Vec::new();
        for (index, query) in queries.iter_mut().enumerate() {
            let cached = if query.lod_index == 0 {
                self.cache
                    .payload(query.position_in_blocks)
                    .map(|(_, payload)| self.decode(&payload, query.voxel_buffer))
            } else {
                None
            };
            match cached {
                Some(answer) => answers.push(answer),
                None => {
                    // What the stream answers takes its place below.
                    answers.push(Ok(LoadResult::NotFound));
                    rest.push(index);
                }
            }
        }
        // One mutable pass over the queries again, so that no buffer is
        // borrowed twice while the questions for the stream are gathered.
        let mut rest_queries: Vec<VoxelLoadQuery<'_>> = Vec::with_capacity(rest.len());
        let mut wanted = rest.iter();
        let mut next = wanted.next();
        for (index, query) in queries.iter_mut().enumerate() {
            if next == Some(&index) {
                next = wanted.next();
                rest_queries.push(VoxelLoadQuery {
                    voxel_buffer: query.voxel_buffer,
                    position_in_blocks: query.position_in_blocks,
                    lod_index: query.lod_index,
                });
            }
        }
        let rest_answers = self.inner.load_voxel_blocks(&mut rest_queries);
        for (index, answer) in rest.into_iter().zip(rest_answers) {
            answers[index] = answer;
        }
        // A stream that answers fewer questions than it was asked leaves the
        // rest not found.
        answers
    }

    fn save_voxel_block(&self, query: VoxelSaveQuery<'_>) -> StreamResult<()> {
        self.inner.save_voxel_block(query)
    }

    fn save_voxel_blocks(&self, queries: &[VoxelSaveQuery<'_>]) -> Vec<StreamResult<()>> {
        self.inner.save_voxel_blocks(queries)
    }

    fn get_used_channels_mask(&self) -> u8 {
        self.inner.get_used_channels_mask()
    }

    fn get_block_size_po2(&self) -> u8 {
        self.inner.get_block_size_po2()
    }

    fn get_lod_count(&self) -> u8 {
        self.inner.get_lod_count()
    }

    fn get_supported_save_mode(&self) -> crate::streams::SaveMode {
        self.inner.get_supported_save_mode()
    }

    fn get_supported_block_range(&self) -> Box3i {
        self.inner.get_supported_block_range()
    }

    fn flush(&self) -> StreamResult<()> {
        self.inner.flush()
    }

    fn get_save_generator_output(&self) -> bool {
        self.inner.get_save_generator_output()
    }
}

/// Server-side replication state: one interest box per peer, the edited
/// blocks the terrain holds, and which of them each peer was sent.
///
/// A poll does not walk the terrain. The edited blocks are looked for once
/// after each change of the terrain, and what changed since is kept for the
/// peers to catch up on; between changes a poll only looks at that.
pub struct ReplicationServer {
    interests: VoxelAreaFinder,
    peers: HashMap<AreaId, PeerOutbound>,
    /// The edited, resident blocks the last scan found, at the scan that saw
    /// them.
    edited: HashMap<Vector3i, EditedBlock>,
    /// The blocks that came or changed at each scan, oldest first, until
    /// every peer has been shown them.
    changes: VecDeque<(u64, Vector3i)>,
    /// The number the next change takes. The first is 1: a peer has seen up
    /// to the number below the first change, which is 0, where there was
    /// none to see.
    next_change: u64,
    /// The stamp of the terrain at the last scan.
    scanned: Option<u64>,
    scans: u32,
    #[cfg(test)]
    scan_count: usize,
}

#[derive(Debug)]
struct EditedBlock {
    revision: u64,
    scan: u32,
}

/// What a peer was sent, and what it has yet to be shown.
#[derive(Debug, Default)]
struct PeerOutbound {
    /// The revision each block in the peer's area was last sent at.
    sent: HashMap<(i32, i32, i32), u64>,
    /// The last change the peer was shown.
    examined: u64,
    /// Whether the peer is shown every edited block at its next poll: it is
    /// new, or its area moved.
    rescan: bool,
    /// Blocks to send, as far as they are still edited and unsent.
    pending: VecDeque<Vector3i>,
}

impl ReplicationServer {
    /// `cell_size` is in blocks; see [`VoxelAreaFinder`] for guidance
    /// (choose near the typical snapshot query size, e.g. one block).
    pub fn new(cell_size: i32) -> Self {
        Self {
            interests: VoxelAreaFinder::new(cell_size),
            peers: HashMap::new(),
            edited: HashMap::new(),
            changes: VecDeque::new(),
            next_change: 1,
            scanned: None,
            scans: 0,
            #[cfg(test)]
            scan_count: 0,
        }
    }

    /// Set (or move) a peer's interest box, in LOD0 block coordinates.
    /// Returns entered/exited block boxes so the transport can send
    /// interest updates if it wants to (snapshots are produced by
    /// [`Self::poll_outbound_for_peer`] regardless).
    pub fn set_peer_area(
        &mut self,
        peer: AreaId,
        area: Box3i,
    ) -> Result<(Vec<Box3i>, Vec<Box3i>), AreaError> {
        let previous = self.interests.area(peer);
        // `update` requires an existing peer; a new one inserts instead.
        if previous.is_some() {
            self.interests.update(peer, area)?;
        } else {
            self.interests.insert(peer, area)?;
        }
        let entered = match previous {
            Some(old) => box_subtraction(area, old),
            None => vec![area],
        };
        let exited = match previous {
            Some(old) => box_subtraction(old, area),
            None => Vec::new(),
        };
        if previous != Some(area) {
            let state = self.peers.entry(peer).or_default();
            // What was sent is forgotten where the peer left, where nothing
            // more will be sent, and in the parts just entered, which are
            // sent again: the client may have dropped them since.
            state.sent.retain(|key, _| {
                let position = Vector3i::new(key.0, key.1, key.2);
                area.contains_point(position)
                    && !entered.iter().any(|part| part.contains_point(position))
            });
            state.rescan = true;
            state.pending.clear();
        }
        Ok((entered, exited))
    }

    /// Forget a peer. Its interest box goes with it.
    pub fn remove_peer(&mut self, peer: AreaId) -> bool {
        self.peers.remove(&peer);
        self.interests.remove(peer)
    }

    /// Produce snapshots for `terrain`: for each peer, every resident LOD0
    /// block that is edited, in the peer's interest box, and at a revision
    /// the peer was not sent yet. Order is deterministic (sorted by peer id,
    /// then by the order the blocks changed). Pure generator blocks
    /// (`!is_edited()`) are never sent.
    pub fn poll_outbound(&mut self, terrain: &VoxelTerrainCore) -> Vec<(AreaId, BlockSnapshot)> {
        let mut peers: Vec<AreaId> = self.peers.keys().copied().collect();
        peers.sort_unstable();
        peers
            .into_iter()
            .flat_map(|peer| {
                self.poll_outbound_for_peer(terrain, peer)
                    .into_iter()
                    .map(move |snapshot| (peer, snapshot))
            })
            .collect()
    }

    /// Like [`Self::poll_outbound`] but for exactly one peer: a server polls
    /// each peer in turn, and must. Marking the frames of every peer sent on
    /// the first call would starve everyone else.
    pub fn poll_outbound_for_peer(
        &mut self,
        terrain: &VoxelTerrainCore,
        peer: AreaId,
    ) -> Vec<BlockSnapshot> {
        self.refresh(terrain);
        let Some(area) = self.interests.area(peer) else {
            return Vec::new();
        };
        // The number of the last change, which is none when there was none.
        let latest = self.next_change - 1;
        let Self {
            peers,
            edited,
            changes,
            ..
        } = self;
        let state = peers.entry(peer).or_default();
        if state.rescan {
            state.pending.extend(
                edited
                    .keys()
                    .filter(|position| area.contains_point(**position))
                    .copied(),
            );
            state.rescan = false;
        } else {
            let unseen = changes.partition_point(|(number, _)| *number <= state.examined);
            for (_, position) in changes.iter().skip(unseen) {
                if area.contains_point(*position) {
                    state.pending.push_back(*position);
                }
            }
        }
        state.examined = latest;

        let mut out = Vec::new();
        while out.len() < MAX_SNAPSHOTS_PER_POLL {
            let Some(position) = state.pending.pop_front() else {
                break;
            };
            // Left the terrain, or stopped being edited, since it was queued.
            let Some(block) = edited.get(&position) else {
                continue;
            };
            let key = (position.x, position.y, position.z);
            if state
                .sent
                .get(&key)
                .is_some_and(|sent| *sent >= block.revision)
            {
                continue;
            }
            let Some(payload) = serialize_block(terrain, position) else {
                continue;
            };
            state.sent.insert(key, block.revision);
            out.push(BlockSnapshot {
                position_in_blocks: position,
                lod_index: 0,
                block_revision: block.revision,
                payload,
            });
        }
        drop_changes_everyone_saw(changes, peers);
        out
    }

    /// Brings the picture of the edited blocks up to date with the terrain,
    /// if anything in it changed since the last poll. One walk of the
    /// terrain's LOD0 blocks per change, for every peer.
    fn refresh(&mut self, terrain: &VoxelTerrainCore) {
        let stamp = terrain.data().data_change_stamp(0);
        if self.scanned == Some(stamp) {
            return;
        }
        self.scanned = Some(stamp);
        self.scans = self.scans.wrapping_add(1);
        #[cfg(test)]
        {
            self.scan_count += 1;
        }
        let scan = self.scans;
        let Self {
            edited,
            changes,
            next_change,
            ..
        } = self;
        terrain
            .data()
            .for_each_edited_block(0, |position, revision, _voxels| {
                match edited.entry(position) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let block = entry.get_mut();
                        block.scan = scan;
                        if block.revision != revision {
                            block.revision = revision;
                            changes.push_back((*next_change, position));
                            *next_change += 1;
                        }
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(EditedBlock { revision, scan });
                        changes.push_back((*next_change, position));
                        *next_change += 1;
                    }
                }
            });
        // A block that left, or that is no longer edited, has nothing to
        // send. A peer that queued it finds it gone when it gets to it.
        edited.retain(|_, block| block.scan == scan);
        if changes.len() > MAX_RECORDED_CHANGES {
            for peer in self.peers.values_mut() {
                peer.rescan = true;
                peer.pending.clear();
            }
            self.changes.clear();
        }
    }
}

/// The serializer bytes of an edited block of the terrain, compressed as
/// region files compress them. `None` when the block is gone, was not
/// edited after all, or cannot be compressed.
fn serialize_block(terrain: &VoxelTerrainCore, position: Vector3i) -> Option<Vec<u8>> {
    let data = terrain.data();
    if !data.block_is_edited(position, 0) {
        return None;
    }
    data.compressed_block(position, 0)
}

/// Drops the changes every peer was shown. A peer that will look at every
/// edited block does not need them.
fn drop_changes_everyone_saw(
    changes: &mut VecDeque<(u64, Vector3i)>,
    peers: &HashMap<AreaId, PeerOutbound>,
) {
    let Some(oldest) = peers
        .values()
        .filter(|peer| !peer.rescan)
        .map(|peer| peer.examined)
        .min()
    else {
        changes.clear();
        return;
    };
    let seen = changes.partition_point(|(number, _)| *number <= oldest);
    changes.drain(..seen);
}

/// Client-side application of snapshots, and the cache the terrain's stream
/// reads. The revision of a snapshot orders it against what the client keeps
/// for the same block: an older one, or one it already has, changes nothing.
pub struct ReplicationClient {
    cache: Arc<RemoteBlockCache>,
    /// The stream this client gave its terrain, when it gave it one.
    stream: Option<Arc<RemoteBlockStream>>,
    /// Blocks whose snapshot the terrain does not hold yet. Their load may
    /// have asked the stream before the snapshot came: they are written when
    /// the terrain holds them, by [`Self::catch_up`].
    unwritten: HashSet<Vector3i>,
}

impl Default for ReplicationClient {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplicationClient {
    /// A client that keeps up to [`DEFAULT_CLIENT_CACHE_BLOCKS`] blocks of up
    /// to [`DEFAULT_CLIENT_CACHE_BYTES`] together.
    pub fn new() -> Self {
        Self::with_cache_capacity(DEFAULT_CLIENT_CACHE_BLOCKS, DEFAULT_CLIENT_CACHE_BYTES)
    }

    /// A client that keeps at most `max_blocks` blocks whose payloads take at
    /// most `max_bytes` together.
    pub fn with_cache_capacity(max_blocks: usize, max_bytes: usize) -> Self {
        Self {
            cache: Arc::new(RemoteBlockCache::new(max_blocks, max_bytes)),
            stream: None,
            unwritten: HashSet::new(),
        }
    }

    /// Apply one frame. Returns `true` when the snapshot was taken: written
    /// into the block the terrain holds, or kept for when it loads one it
    /// does not hold.
    pub fn apply_frame(&mut self, terrain: &mut VoxelTerrainCore, frame: &[u8]) -> bool {
        let Some(snapshot) = BlockSnapshot::decode(frame) else {
            return false;
        };
        self.apply_snapshot(terrain, &snapshot)
    }

    pub fn apply_snapshot(
        &mut self,
        terrain: &mut VoxelTerrainCore,
        snapshot: &BlockSnapshot,
    ) -> bool {
        let position = snapshot.position_in_blocks;
        // The boundary is LOD0-only. The client keeps nothing above it.
        if snapshot.lod_index != 0 {
            return false;
        }
        if self
            .cache
            .revision(position)
            .is_some_and(|kept| kept >= snapshot.block_revision)
        {
            // The client has that revision or a newer one: in the block, or
            // kept for when it loads.
            return false;
        }
        let mut voxels = VoxelBuffer::new(Allocator::Default);
        // A payload that does not decode is kept nowhere, nor one that is a
        // block of another size than this terrain's.
        let block_size = i32::try_from(terrain.data().block_size()).unwrap_or(0);
        if !snapshot.materialize(&mut voxels) || voxels.size() != Vector3i::splat(block_size) {
            return false;
        }
        self.give_stream(terrain);
        let kept = self
            .cache
            .insert(position, snapshot.block_revision, &snapshot.payload);
        // A block the terrain holds takes its content now. One it does not
        // hold takes it from the stream when it loads: put in the storage
        // ahead of the terrain, it would be one the terrain finds tracked
        // and absent when it comes to load or unload it.
        self.write(terrain, position, voxels);
        kept || !self.unwritten.is_empty()
    }

    /// Writes a snapshot into the block the terrain holds, and remembers the
    /// block for [`Self::catch_up`] while the terrain does not hold it.
    fn write(&mut self, terrain: &mut VoxelTerrainCore, position: Vector3i, voxels: VoxelBuffer) {
        if terrain.try_install_remote_block(position, 0, voxels) {
            self.unwritten.remove(&position);
        } else {
            self.unwritten.insert(position);
        }
    }

    /// Whether a snapshot is kept for a block the terrain did not hold yet.
    /// Such a client calls [`Self::catch_up`] every tick.
    pub fn has_unwritten_snapshots(&self) -> bool {
        !self.unwritten.is_empty()
    }

    /// Writes the snapshots the terrain did not hold when they came into the
    /// blocks it holds now. A load that asked for its block before the
    /// snapshot arrived brings the generator's block, and only this writes
    /// the snapshot into it; a load that took the snapshot from the stream
    /// is left alone, so its block is meshed once. Returns how many blocks
    /// were written.
    pub fn catch_up(&mut self, terrain: &mut VoxelTerrainCore) -> usize {
        if self.unwritten.is_empty() {
            return 0;
        }
        let Self {
            cache, unwritten, ..
        } = self;
        let mut written = 0;
        unwritten.retain(|position| {
            let data = terrain.data();
            // Not loaded yet.
            if !data.block_has_voxels(*position, 0) {
                return true;
            }
            // Evicted from the cache meanwhile: nothing left to write.
            let Some((_, payload)) = cache.payload(*position) else {
                return false;
            };
            // A load took it from the stream: the block is as the snapshot has it.
            if data
                .compressed_block(*position, 0)
                .is_some_and(|current| current == payload)
            {
                return false;
            }
            let mut voxels = VoxelBuffer::new(Allocator::Default);
            if block_serializer::decompress_and_deserialize(&payload, &mut voxels).is_err() {
                return false;
            }
            match terrain.try_install_remote_block(*position, 0, voxels) {
                true => {
                    written += 1;
                    false
                }
                false => true,
            }
        });
        written
    }

    /// Forget every snapshot and every revision. For a client that joins a
    /// server again, or whose server restarted: the revisions of that server
    /// begin again, and none of what the client kept describes its world.
    /// The blocks the terrain's own stream saved stay that stream's.
    pub fn reset(&mut self) {
        self.cache.clear();
        self.unwritten.clear();
    }

    /// The revision of the snapshot kept for a block, if the client keeps
    /// one.
    pub fn kept_revision(&self, position: Vector3i) -> Option<u64> {
        self.cache.revision(position)
    }

    /// How many blocks the client keeps for its terrain.
    pub fn cached_block_count(&self) -> usize {
        self.cache.len()
    }

    /// Makes the stream of the terrain answer from the cache first, once.
    fn give_stream(&mut self, terrain: &mut VoxelTerrainCore) {
        let current = terrain.stream();
        if let Some(mine) = &self.stream {
            let mine: Arc<dyn VoxelStream> = mine.clone();
            if Arc::ptr_eq(current, &mine) {
                return;
            }
        }
        let stream = Arc::new(RemoteBlockStream {
            inner: current.clone(),
            cache: self.cache.clone(),
            block_size: i32::try_from(terrain.data().block_size()).unwrap_or(0),
        });
        terrain.set_stream(stream.clone());
        self.stream = Some(stream);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition::ops::EditMode;
    use crate::storage::{ChannelId, MetadataValue};
    use crate::terrain::voxel_terrain_core::ViewerUpdate;

    fn viewer_at(id: u32) -> ViewerUpdate {
        ViewerUpdate {
            id,
            world_position_voxels: Vector3i::zero(),
            horizontal_view_distance_voxels: 16,
            vertical_view_distance_voxels: 16,
            demand: crate::terrain::clipbox_coordinator::MeshDemand {
                visuals: true,
                collisions: true,
            },
        }
    }

    fn make_terrain(edited: bool) -> VoxelTerrainCore {
        let mut data = crate::storage::VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        data.set_streaming_enabled(false);
        data.set_full_load_completed(true);
        let mut core = VoxelTerrainCore::legacy_variable_lod_for_parity(
            data,
            std::sync::Arc::new(crate::streams::MemoryStream::new()),
            crate::engine::MeshingDependency::new(
                std::sync::Arc::new(crate::meshers::TransvoxelMesher::new()),
                None,
            ),
            1,
        );
        if edited {
            let _ = core.try_process(&[viewer_at(1)]).unwrap();
            let _ = core
                .try_edit_box(
                    Vector3i::new(1, 1, 1),
                    Vector3i::new(4, 4, 4),
                    ChannelId::Sdf.index(),
                    EditMode::Set,
                    0,
                )
                .unwrap();
            let _ = core
                .try_edit_voxel_metadata(
                    Vector3i::new(2, 2, 2),
                    Some(MetadataValue::Text("server".into())),
                )
                .unwrap();
        }
        core
    }

    #[test]
    fn nonzero_block_replicates_to_same_position() {
        // Regression: for_each_edited_block once yielded voxel origins —
        // only block (0,0,0) ever matched its own snapshot lookup.
        let mut server = make_terrain(true);
        // A second viewer covering block (2,2,2) so the edit materializes
        // there; paging needs several ticks (task schedule + install).
        let viewer2 = ViewerUpdate {
            id: 2,
            world_position_voxels: Vector3i::splat(40),
            horizontal_view_distance_voxels: 16,
            vertical_view_distance_voxels: 16,
            demand: crate::terrain::clipbox_coordinator::MeshDemand {
                visuals: true,
                collisions: true,
            },
        };
        for _ in 0..20 {
            let _ = server.try_process(&[viewer2]).unwrap();
            if server
                .data()
                .block_snapshot(Vector3i::new(2, 2, 2), 0)
                .is_some()
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(
            server
                .try_edit_voxel(5, Vector3i::new(33, 34, 35), ChannelId::Sdf.index())
                .unwrap()
                .is_some(),
            "edit must materialize block (2,2,2)"
        );
        let mut client = make_terrain(false);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(9, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();
        let frames = protocol.poll_outbound_for_peer(&server, 9);
        assert!(
            frames
                .iter()
                .any(|s| s.position_in_blocks == Vector3i::new(2, 2, 2)),
            "block (2,2,2) must be captured, got {:?}",
            frames
                .iter()
                .map(|f| f.position_in_blocks)
                .collect::<Vec<_>>()
        );
        let mut rx = ReplicationClient::new();
        let mut installed = 0;
        for snapshot in frames {
            if rx.apply_snapshot(&mut client, &snapshot) {
                installed += 1;
            }
        }
        assert!(installed >= 1);
        assert_eq!(
            client
                .data()
                .block_snapshot(Vector3i::new(2, 2, 2), 0)
                .map(|b| b.is_edited()),
            Some(true)
        );
    }

    #[test]
    fn per_peer_poll_does_not_starve_other_peers() {
        // Regression: the all-peers poll marked every peer's frames sent on
        // the first call, so the second peer's poll came back empty.
        let server = make_terrain(true);
        let mut protocol = ReplicationServer::new(8);
        let area = Box3i::new(Vector3i::splat(-4), Vector3i::splat(8));
        protocol.set_peer_area(1, area).unwrap();
        protocol.set_peer_area(2, area).unwrap();
        assert!(!protocol.poll_outbound_for_peer(&server, 1).is_empty());
        assert!(
            !protocol.poll_outbound_for_peer(&server, 2).is_empty(),
            "peer 2 must not be starved by peer 1's poll"
        );
        // And both are quiet now.
        assert!(protocol.poll_outbound_for_peer(&server, 1).is_empty());
        assert!(protocol.poll_outbound_for_peer(&server, 2).is_empty());
    }

    #[test]
    fn frame_round_trips() {
        let snapshot = BlockSnapshot {
            position_in_blocks: Vector3i::new(-1, 2, 3),
            lod_index: 0,
            block_revision: 9,
            payload: vec![1, 2, 3, 4, 5],
        };
        let mut frame = Vec::new();
        snapshot.encode(&mut frame);
        assert_eq!(BlockSnapshot::decode(&frame), Some(snapshot.clone()));
        // Truncated / junk frames are rejected, and so is one with bytes
        // after its payload.
        assert_eq!(BlockSnapshot::decode(&frame[..frame.len() - 1]), None);
        assert_eq!(BlockSnapshot::decode(&[9, 1, 0]), None);
        let mut longer = frame.clone();
        longer.push(0);
        assert_eq!(BlockSnapshot::decode(&longer), None);
        // A frame is 31 bytes and its payload: fixed head, little endian.
        assert_eq!(frame.len(), 28 + 5);
        assert_eq!(frame[0], 1);
        assert_eq!(
            (u16::from(frame[2]) << 8) | u16::from(frame[1]),
            PROTOCOL_VERSION
        );
        let position_bytes: [u8; 4] = frame[3..7].try_into().unwrap();
        assert_eq!(i32::from_le_bytes(position_bytes), -1);
    }

    #[test]
    fn edited_blocks_reach_interested_peer_with_metadata() {
        let server = make_terrain(true);
        let mut client = make_terrain(false);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(7, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();

        let outbound = protocol.poll_outbound(&server);
        assert!(!outbound.is_empty(), "edited block must be sent");

        let (peer, snapshot) = &outbound[0];
        assert_eq!(*peer, 7);
        assert_eq!(snapshot.position_in_blocks, Vector3i::zero());
        assert!(snapshot.block_revision >= 1);

        let mut frame = Vec::new();
        snapshot.encode(&mut frame);
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_frame(&mut client, &frame));

        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into()))
        );

        // Second poll without edits sends nothing new.
        assert!(protocol.poll_outbound(&server).is_empty());
        // Re-delivering the same frame is dropped by revision ordering.
        assert!(!rx.apply_frame(&mut client, &frame));
    }

    /// A client that pages the blocks in around its viewer, as the Godot
    /// terrain does.
    fn streaming_client() -> VoxelTerrainCore {
        streaming_terrain_with(Arc::new(crate::meshers::TransvoxelMesher::new()))
    }

    /// [`streaming_client`], meshed by `mesher`.
    fn streaming_terrain_with(mesher: Arc<dyn crate::meshers::VoxelMesher>) -> VoxelTerrainCore {
        use std::sync::Arc;
        let mut data = crate::storage::VoxelData::new();
        data.set_bounds(Box3i::new(Vector3i::splat(-1024), Vector3i::splat(2048)));
        let generator: Arc<dyn crate::generators::base::VoxelGenerator> =
            Arc::new(crate::generators::simple::Flat::default());
        data.set_generator(Some(generator.clone()));
        let block_size = i32::try_from(data.block_size()).unwrap();
        let meshing = crate::engine::MeshingDependency::new(mesher, Some(generator));
        let settings = crate::terrain::lod_clipbox::LodClipboxSettings {
            data_block_size: block_size,
            mesh_block_size: block_size,
            lod_count: 1,
            lod0_distance_voxels: 48,
            secondary_distance_voxels: 96,
            unload_hysteresis_blocks: 2,
        };
        VoxelTerrainCore::new_variable_lod(
            data,
            Arc::new(crate::streams::MemoryStream::new()),
            meshing,
            settings,
        )
        .expect("a streaming client")
    }

    fn first_snapshot(server: &VoxelTerrainCore) -> BlockSnapshot {
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(7, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();
        let snapshot = protocol.poll_outbound_for_peer(server, 7).remove(0);
        assert_eq!(snapshot.position_in_blocks, Vector3i::zero());
        snapshot
    }

    #[test]
    fn a_snapshot_of_a_held_block_edits_it_in_place() {
        // Regression: the snapshot replaced the entry of a block the client
        // held, which lost the view its viewer had on it, and the terrain
        // failed to shut down over a block tracked and absent.
        let server = make_terrain(true);
        let mut client = streaming_client();
        for _ in 0..400 {
            let _ = client.try_process(&[viewer_at(1)]).unwrap();
            client.wait_for_pending_tasks();
            if client.data().block_snapshot(Vector3i::zero(), 0).is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            client.data().block_snapshot(Vector3i::zero(), 0).is_some(),
            "the client must hold the block around its viewer"
        );
        let snapshot = first_snapshot(&server);
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_snapshot(&mut client, &snapshot));
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into())),
            "the snapshot's voxels are in the held block"
        );
        // The viewer still holds it: the terrain lets go of it as usual.
        let far = ViewerUpdate {
            world_position_voxels: Vector3i::splat(800),
            ..viewer_at(1)
        };
        let mut left = false;
        for _ in 0..400 {
            let _ = client.try_process(&[far]).unwrap();
            client.wait_for_pending_tasks();
            if client.data().block_snapshot(Vector3i::zero(), 0).is_none() {
                left = true;
                break;
            }
        }
        assert!(left, "the block unloads when the viewer leaves");
        assert!(
            client.shutdown_and_flush().is_ok(),
            "the terrain shuts down with nothing tracked and absent"
        );
    }

    #[test]
    fn a_snapshot_of_a_block_the_client_does_not_hold_is_edited_when_it_can_be() {
        // A terrain whose blocks can be made up for an edit takes the
        // snapshot the same way: the block comes in edited, not as a stranger
        // in storage.
        let server = make_terrain(true);
        let mut client = make_terrain(false);
        assert!(client.data().block_snapshot(Vector3i::zero(), 0).is_none());
        let snapshot = first_snapshot(&server);
        assert!(ReplicationClient::new().apply_snapshot(&mut client, &snapshot));
        assert_eq!(
            client
                .data()
                .block_snapshot(Vector3i::zero(), 0)
                .map(|block| block.is_edited()),
            Some(true)
        );
        assert!(client.shutdown_and_flush().is_ok());
    }

    /// Pages a terrain with `viewers` until `done` holds of it, as the frames
    /// of a game would.
    fn page_until(
        terrain: &mut VoxelTerrainCore,
        viewers: &[ViewerUpdate],
        done: impl Fn(&VoxelTerrainCore) -> bool,
    ) {
        for _ in 0..600 {
            let _ = terrain.try_process(viewers).unwrap();
            terrain.wait_for_pending_tasks();
            if done(terrain) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            done(terrain),
            "the terrain never reached the expected state"
        );
    }

    fn holds_block_zero(terrain: &VoxelTerrainCore) -> bool {
        terrain.data().block_snapshot(Vector3i::zero(), 0).is_some()
    }

    #[test]
    fn a_snapshot_of_a_block_the_client_does_not_hold_waits_for_it_to_load() {
        // Regression: the snapshot used to be put in the storage ahead of
        // the terrain, as a block it did not track. When its viewer came to
        // load it, the terrain failed over a block tracked and absent.
        let server = make_terrain(true);
        let mut client = streaming_client();
        let far = ViewerUpdate {
            world_position_voxels: Vector3i::splat(800),
            ..viewer_at(1)
        };
        page_until(&mut client, &[far], |terrain| !holds_block_zero(terrain));
        let snapshot = first_snapshot(&server);
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_snapshot(&mut client, &snapshot));
        assert!(
            !holds_block_zero(&client),
            "the block is kept out of the storage until the terrain loads it"
        );
        assert_eq!(rx.cached_block_count(), 1);
        page_until(&mut client, &[viewer_at(1)], holds_block_zero);
        assert!(client.data().block_is_edited(Vector3i::zero(), 0));
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into())),
            "the block loads with the snapshot in it, the first time"
        );
        page_until(&mut client, &[viewer_at(1)], |terrain| {
            !terrain.mesh_blocks().is_empty()
        });
        // It leaves with the viewer like any other block, and comes back
        // with the edit, as a block the stream saved.
        page_until(&mut client, &[far], |terrain| !holds_block_zero(terrain));
        assert!(
            client
                .data()
                .block_positions(0)
                .iter()
                .all(|position| position.x >= 16),
            "nothing stays in the storage behind the viewer: {:?}",
            client.data().block_positions(0)
        );
        page_until(&mut client, &[viewer_at(1)], holds_block_zero);
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into()))
        );
        assert!(client.shutdown_and_flush().is_ok());
    }

    #[test]
    fn a_snapshot_that_arrives_while_the_block_loads_is_not_lost() {
        // The viewer asks for the block, and the server's answer comes while
        // the load is on its way: whichever of the two is first, the block
        // ends up edited.
        let server = make_terrain(true);
        let snapshot = first_snapshot(&server);
        for settle in [false, true] {
            let mut client = streaming_client();
            let far = ViewerUpdate {
                world_position_voxels: Vector3i::splat(800),
                ..viewer_at(1)
            };
            page_until(&mut client, &[far], |terrain| !holds_block_zero(terrain));
            let mut rx = ReplicationClient::new();
            let _ = client.try_process(&[viewer_at(1)]).unwrap();
            // Let the load task run and finish before the snapshot comes, so
            // that the block is loaded but not yet in the terrain.
            if settle {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            assert!(!holds_block_zero(&client));
            assert!(rx.apply_snapshot(&mut client, &snapshot));
            assert!(rx.has_unwritten_snapshots());
            page_until(&mut client, &[viewer_at(1)], holds_block_zero);
            // The block is there, but its load may have brought the
            // generator's block. The client writes what it kept.
            assert_eq!(rx.catch_up(&mut client), 1, "settled: {settle}");
            assert!(!rx.has_unwritten_snapshots());
            // Again writes nothing.
            assert_eq!(rx.catch_up(&mut client), 0);
            assert_eq!(
                client.voxel_metadata(Vector3i::new(2, 2, 2)),
                Some(MetadataValue::Text("server".into())),
                "settled before the snapshot: {settle}"
            );
            assert!(client.shutdown_and_flush().is_ok());
        }
    }

    #[test]
    fn a_block_a_load_took_from_the_cache_is_not_written_again() {
        // The snapshot is kept before the block is asked for. The load takes
        // it from the stream, and the client's catch-up leaves the block be:
        // no second write, and no second mesh.
        let server = make_terrain(true);
        let snapshot = first_snapshot(&server);
        let mut client = streaming_client();
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_snapshot(&mut client, &snapshot));
        assert!(rx.has_unwritten_snapshots());
        page_until(&mut client, &[viewer_at(1)], holds_block_zero);
        assert_eq!(rx.catch_up(&mut client), 0);
        assert!(!rx.has_unwritten_snapshots());
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into()))
        );
        assert!(client.shutdown_and_flush().is_ok());
    }

    #[test]
    fn an_edit_survives_the_client_unloading_and_loading_the_block_again() {
        // A client pages the blocks in and out around its viewer. The server
        // sends an edited block once, so the edit must be there again when the
        // block comes back, with nothing more from the network.
        let server = make_terrain(true);
        let mut client = streaming_client();
        page_until(&mut client, &[viewer_at(1)], holds_block_zero);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(7, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();
        let mut rx = ReplicationClient::new();
        for snapshot in protocol.poll_outbound_for_peer(&server, 7) {
            assert!(rx.apply_snapshot(&mut client, &snapshot));
        }
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into()))
        );
        let far = ViewerUpdate {
            world_position_voxels: Vector3i::splat(800),
            ..viewer_at(1)
        };
        page_until(&mut client, &[far], |terrain| !holds_block_zero(terrain));
        page_until(&mut client, &[viewer_at(1)], holds_block_zero);
        assert!(
            protocol.poll_outbound_for_peer(&server, 7).is_empty(),
            "the server already sent that revision"
        );
        assert_eq!(
            client.voxel_metadata(Vector3i::new(2, 2, 2)),
            Some(MetadataValue::Text("server".into())),
            "the edit is back with the block"
        );
        assert!(client.shutdown_and_flush().is_ok());
    }

    #[test]
    fn a_block_the_peer_left_is_sent_again_when_it_comes_back() {
        // The client may have dropped the block. So it is sent again at the
        // same revision, which a client that still keeps it ignores.
        let server = make_terrain(true);
        let here = Box3i::new(Vector3i::splat(-4), Vector3i::splat(8));
        let away = Box3i::new(Vector3i::splat(5000), Vector3i::splat(8));
        let mut protocol = ReplicationServer::new(8);
        protocol.set_peer_area(2, here).unwrap();
        let first = protocol.poll_outbound_for_peer(&server, 2).remove(0);
        assert!(protocol.poll_outbound_for_peer(&server, 2).is_empty());

        let mut client = make_terrain(false);
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_snapshot(&mut client, &first));
        assert_eq!(
            rx.kept_revision(Vector3i::zero()),
            Some(first.block_revision)
        );

        protocol.set_peer_area(2, away).unwrap();
        assert!(protocol.poll_outbound_for_peer(&server, 2).is_empty());
        protocol.set_peer_area(2, here).unwrap();
        let again = protocol.poll_outbound_for_peer(&server, 2);
        assert_eq!(again, vec![first.clone()]);
        assert!(
            !rx.apply_snapshot(&mut client, &again[0]),
            "a client that keeps the revision takes nothing from it again"
        );
        // One that forgot everything it kept takes it, as after `reset`.
        rx.reset();
        assert_eq!(rx.cached_block_count(), 0);
        assert!(rx.apply_snapshot(&mut client, &again[0]));
    }

    #[test]
    fn a_block_evicted_from_the_client_cache_is_edited_again_when_it_is_resent() {
        let mut server = make_terrain(true);
        // A second edited block, far enough for another block. The terrain
        // of the fixture makes a block up for an edit.
        assert!(server
            .try_edit_voxel(5, Vector3i::new(33, 34, 35), ChannelId::Sdf.index())
            .unwrap()
            .is_some());
        let area = Box3i::new(Vector3i::splat(-4), Vector3i::splat(16));
        let away = Box3i::new(Vector3i::splat(5000), Vector3i::splat(8));
        let mut protocol = ReplicationServer::new(8);
        protocol.set_peer_area(7, area).unwrap();
        let frames = protocol.poll_outbound_for_peer(&server, 7);
        assert_eq!(frames.len(), 2, "{frames:?}");

        // A cache of one block: the second snapshot pushes the first out.
        let mut client = streaming_client();
        let mut rx = ReplicationClient::with_cache_capacity(1, 1 << 20);
        assert!(rx.apply_snapshot(&mut client, &frames[0]));
        assert!(rx.apply_snapshot(&mut client, &frames[1]));
        assert_eq!(rx.cached_block_count(), 1);
        assert_eq!(rx.kept_revision(frames[0].position_in_blocks), None);

        // So that block loads as the generator made it, until the server
        // sends it again: the peer left it and came back.
        let viewer2 = ViewerUpdate {
            id: 2,
            world_position_voxels: Vector3i::splat(40),
            ..viewer_at(1)
        };
        let viewers = [viewer_at(1), viewer2];
        page_until(&mut client, &viewers, |terrain| {
            holds_block_zero(terrain)
                && terrain
                    .data()
                    .block_snapshot(frames[1].position_in_blocks, 0)
                    .is_some()
        });
        assert!(!client
            .data()
            .block_is_edited(frames[0].position_in_blocks, 0));
        assert!(client
            .data()
            .block_is_edited(frames[1].position_in_blocks, 0));
        protocol.set_peer_area(7, away).unwrap();
        protocol.set_peer_area(7, area).unwrap();
        let again = protocol.poll_outbound_for_peer(&server, 7);
        let resent = again
            .iter()
            .find(|snapshot| snapshot.position_in_blocks == frames[0].position_in_blocks)
            .expect("the block left out of the cache is sent again");
        assert!(rx.apply_snapshot(&mut client, resent));
        assert!(client
            .data()
            .block_is_edited(frames[0].position_in_blocks, 0));
        assert!(client.shutdown_and_flush().is_ok());
    }

    #[test]
    fn a_frame_that_does_not_decode_is_kept_nowhere() {
        let mut client = streaming_client();
        let mut rx = ReplicationClient::new();
        let garbage = BlockSnapshot {
            position_in_blocks: Vector3i::zero(),
            lod_index: 0,
            block_revision: 5,
            payload: vec![1, 2, 3],
        };
        assert!(!rx.apply_snapshot(&mut client, &garbage));
        assert_eq!(rx.cached_block_count(), 0);
        let above_lod0 = BlockSnapshot {
            lod_index: 1,
            ..garbage
        };
        assert!(!rx.apply_snapshot(&mut client, &above_lod0));
        assert!(client.shutdown_and_flush().is_ok());
    }

    #[test]
    fn the_first_edit_after_a_poll_that_sent_nothing_is_sent() {
        // Regression: the first change ever was numbered like the "seen up
        // to here" mark of a peer that had been polled before any change,
        // and was taken for one it had seen.
        let mut server = make_terrain(false);
        let area = Box3i::new(Vector3i::splat(-4), Vector3i::splat(8));
        let mut protocol = ReplicationServer::new(8);
        protocol.set_peer_area(6, area).unwrap();
        assert!(protocol.poll_outbound_for_peer(&server, 6).is_empty());
        assert!(server
            .try_edit_voxel(9, Vector3i::new(2, 2, 2), ChannelId::Sdf.index())
            .unwrap()
            .is_some());
        let frames = protocol.poll_outbound_for_peer(&server, 6);
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert_eq!(frames[0].position_in_blocks, Vector3i::zero());
        // And the one after that, to another block.
        assert!(server
            .try_edit_voxel(9, Vector3i::new(33, 34, 35), ChannelId::Sdf.index())
            .unwrap()
            .is_some());
        let frames = protocol.poll_outbound_for_peer(&server, 6);
        assert_eq!(frames.len(), 1, "{frames:?}");
        assert_eq!(frames[0].position_in_blocks, Vector3i::new(2, 2, 2));
    }

    #[test]
    fn a_poll_walks_the_terrain_once_per_change_however_many_peers_poll() {
        // Regression: every poll of every peer walked every resident block of
        // the terrain. A server with many peers spent most of its frame on it.
        let mut server = make_terrain(true);
        let area = Box3i::new(Vector3i::splat(-4), Vector3i::splat(8));
        let mut protocol = ReplicationServer::new(8);
        let peers = [1, 2, 3, 4];
        for peer in peers {
            protocol.set_peer_area(peer, area).unwrap();
        }
        for _ in 0..10 {
            for peer in peers {
                let _ = protocol.poll_outbound_for_peer(&server, peer);
            }
        }
        assert_eq!(protocol.scan_count, 1, "one walk while nothing changed");
        let _ = server
            .try_edit_voxel(9, Vector3i::new(6, 6, 6), ChannelId::Sdf.index())
            .unwrap();
        for peer in peers {
            assert_eq!(protocol.poll_outbound_for_peer(&server, peer).len(), 1);
        }
        assert_eq!(protocol.scan_count, 2, "one more walk for the edit");
    }

    #[test]
    fn a_poll_hands_out_a_bounded_number_of_snapshots() {
        let mut server = make_terrain(false);
        for i in 0..300 {
            // One voxel in each of 300 different blocks.
            let position = Vector3i::new(
                (i % 20) * 32 + 3,
                ((i / 20) % 4) * 32 + 3,
                (i / 80) * 32 + 3,
            );
            assert!(server
                .try_edit_voxel(9, position, ChannelId::Sdf.index())
                .unwrap()
                .is_some());
        }
        let mut protocol = ReplicationServer::new(64);
        protocol
            .set_peer_area(5, Box3i::new(Vector3i::splat(-2), Vector3i::splat(600)))
            .unwrap();
        let first = protocol.poll_outbound_for_peer(&server, 5);
        assert_eq!(first.len(), MAX_SNAPSHOTS_PER_POLL);
        let mut all: Vec<BlockSnapshot> = first;
        loop {
            let more = protocol.poll_outbound_for_peer(&server, 5);
            if more.is_empty() {
                break;
            }
            all.extend(more);
        }
        assert_eq!(all.len(), 300);
        let mut positions: Vec<Vector3i> = all
            .iter()
            .map(|snapshot| snapshot.position_in_blocks)
            .collect();
        positions.sort_unstable_by_key(|position| (position.x, position.y, position.z));
        positions.dedup();
        assert_eq!(positions.len(), 300, "each edited block once");
        for snapshot in &all {
            assert_eq!(
                BlockSnapshot::decode(&{
                    let mut frame = Vec::new();
                    snapshot.encode(&mut frame);
                    frame
                }),
                Some(snapshot.clone())
            );
        }
    }

    #[test]
    fn the_client_cache_keeps_the_least_recently_used_blocks_out() {
        let at = |x: i32| Vector3i::new(x, 0, 0);
        let cache = RemoteBlockCache::new(2, 1024);
        assert!(cache.is_empty());
        assert!(cache.insert(at(0), 1, &[1]));
        assert!(cache.insert(at(1), 1, &[2]));
        assert!(cache.payload(at(0)).is_some(), "used again");
        assert!(cache.insert(at(2), 1, &[3]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.revision(at(1)), None, "used longest ago");
        assert_eq!(cache.revision(at(0)), Some(1));
        assert_eq!(cache.payload(at(2)), Some((1, vec![3])));
        // A snapshot that replaces the one kept for its block is counted once.
        assert!(cache.insert(at(2), 2, &[3, 3]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.payload(at(2)), Some((2, vec![3, 3])));

        // The bytes limit.
        let cache = RemoteBlockCache::new(10, 100);
        assert!(
            !cache.insert(at(0), 1, &[0; 51]),
            "half the cache is too much"
        );
        assert_eq!(cache.len(), 0);
        for x in 0..4 {
            assert!(cache.insert(at(x), 1, &[0; 30]));
        }
        // 120 bytes over 100: down to 88, which drops the two oldest.
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.revision(at(0)), None);
        assert_eq!(cache.revision(at(1)), None);
        assert_eq!(cache.revision(at(3)), Some(1));
        cache.clear();
        assert!(cache.is_empty());

        // Nothing kept.
        let cache = RemoteBlockCache::new(0, 1024);
        assert!(!cache.insert(at(0), 1, &[1]));
    }

    #[test]
    fn the_client_stream_answers_from_the_cache_and_else_from_the_terrain_stream() {
        use crate::streams::compressed_data::Compression;
        use crate::streams::{MemoryStream, SaveMode, VoxelSaveQuery};
        let block = |value: u64| {
            let mut buffer = VoxelBuffer::with_size(Vector3i::splat(16));
            buffer.set_voxel(value, 1, 2, 3, ChannelId::Sdf.index());
            buffer
        };
        let payload = |buffer: &VoxelBuffer| {
            let mut bytes = Vec::new();
            block_serializer::serialize_and_compress(buffer, &mut bytes, Compression::Lz4).unwrap();
            bytes
        };
        let stored = block(7);
        let inner = Arc::new(MemoryStream::new());
        inner
            .save_voxel_block(VoxelSaveQuery::new(&stored, Vector3i::new(3, 0, 0), 0))
            .unwrap();
        let cache = Arc::new(RemoteBlockCache::new(16, 1 << 20));
        assert!(cache.insert(Vector3i::new(5, 0, 0), 4, &payload(&block(9))));
        let stream = RemoteBlockStream {
            inner: inner.clone(),
            cache: cache.clone(),
            block_size: 16,
        };
        let mut buffer = VoxelBuffer::new(Allocator::Default);
        let cached = Vector3i::new(5, 0, 0);
        assert_eq!(
            stream
                .load_voxel_block(VoxelLoadQuery::new(&mut buffer, cached, 0))
                .unwrap(),
            LoadResult::Found
        );
        assert_eq!(buffer.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 9);
        // Reading it counts as using it: it is the most recently used now.
        assert_eq!(
            stream
                .load_voxel_block(VoxelLoadQuery::new(&mut buffer, Vector3i::new(3, 0, 0), 0))
                .unwrap(),
            LoadResult::Found
        );
        assert_eq!(buffer.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 7);
        assert_eq!(
            stream
                .load_voxel_block(VoxelLoadQuery::new(&mut buffer, Vector3i::new(9, 0, 0), 0))
                .unwrap(),
            LoadResult::NotFound
        );
        // Above LOD0 the cache is not asked.
        assert_eq!(
            stream
                .load_voxel_block(VoxelLoadQuery::new(&mut buffer, cached, 1))
                .unwrap(),
            LoadResult::NotFound
        );

        // A batch: the cached block, a missing one and a stored one.
        let mut a = VoxelBuffer::new(Allocator::Default);
        let mut b = VoxelBuffer::new(Allocator::Default);
        let mut c = VoxelBuffer::new(Allocator::Default);
        let results = stream.load_voxel_blocks(&mut [
            VoxelLoadQuery::new(&mut a, cached, 0),
            VoxelLoadQuery::new(&mut b, Vector3i::new(9, 0, 0), 0),
            VoxelLoadQuery::new(&mut c, Vector3i::new(3, 0, 0), 0),
        ]);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].as_ref().unwrap(), &LoadResult::Found);
        assert_eq!(results[1].as_ref().unwrap(), &LoadResult::NotFound);
        assert_eq!(results[2].as_ref().unwrap(), &LoadResult::Found);
        drop(results);
        assert_eq!(a.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 9);
        assert_eq!(c.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 7);
        // Nothing cached: the batch is the stream's own.
        let mut d = VoxelBuffer::new(Allocator::Default);
        let results =
            stream.load_voxel_blocks(&mut [VoxelLoadQuery::new(&mut d, Vector3i::new(3, 0, 0), 0)]);
        assert_eq!(results[0].as_ref().unwrap(), &LoadResult::Found);
        drop(results);
        assert_eq!(d.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 7);

        // Saves, and what the stream says of itself, are the stream's.
        let saved = block(11);
        stream
            .save_voxel_block(VoxelSaveQuery::new(&saved, Vector3i::new(4, 0, 0), 0))
            .unwrap();
        let mut e = VoxelBuffer::new(Allocator::Default);
        inner
            .load_voxel_block(VoxelLoadQuery::new(&mut e, Vector3i::new(4, 0, 0), 0))
            .unwrap();
        assert_eq!(e.get_voxel(1, 2, 3, ChannelId::Sdf.index()), 11);
        assert_eq!(
            stream.get_supported_save_mode(),
            inner.get_supported_save_mode()
        );
        assert_eq!(stream.get_supported_save_mode(), SaveMode::Memory);
        assert_eq!(stream.get_lod_count(), inner.get_lod_count());
        assert_eq!(stream.get_block_size_po2(), inner.get_block_size_po2());
        assert_eq!(
            stream.get_used_channels_mask(),
            inner.get_used_channels_mask()
        );
        assert_eq!(
            stream.get_supported_block_range(),
            inner.get_supported_block_range()
        );
        assert_eq!(
            stream.get_save_generator_output(),
            inner.get_save_generator_output()
        );
        stream.flush().unwrap();

        // A kept snapshot that does not decode is an error, not a block
        // quietly missing. So is one of another block size than the terrain's.
        assert!(cache.insert(Vector3i::new(6, 0, 0), 1, &[1, 2, 3]));
        let mut buffer = VoxelBuffer::with_size(Vector3i::splat(16));
        assert!(matches!(
            stream.load_voxel_block(VoxelLoadQuery::new(&mut buffer, Vector3i::new(6, 0, 0), 0)),
            Err(VoxelStreamError::CorruptData(_))
        ));
        let mut small_block = VoxelBuffer::with_size(Vector3i::splat(8));
        small_block.set_voxel(1, 1, 1, 1, ChannelId::Sdf.index());
        assert!(cache.insert(Vector3i::new(7, 0, 0), 1, &payload(&small_block)));
        assert!(matches!(
            stream.load_voxel_block(VoxelLoadQuery::new(&mut buffer, Vector3i::new(7, 0, 0), 0)),
            Err(VoxelStreamError::BlockFormatMismatch(_))
        ));
    }

    #[test]
    fn unedited_blocks_are_never_sent() {
        let server = make_terrain(false);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(1, Box3i::new(Vector3i::splat(-8), Vector3i::splat(16)))
            .unwrap();
        assert!(
            protocol.poll_outbound(&server).is_empty(),
            "pure generator blocks replicate as nothing"
        );
    }

    #[test]
    fn peer_area_exit_stops_sending() {
        let server = make_terrain(true);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(2, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();
        assert!(!protocol.poll_outbound(&server).is_empty());
        // Edit again -> revision advances; move the peer away first.
        let mut server = server;
        protocol
            .set_peer_area(
                2,
                Box3i::new(Vector3i::new(5000, 5000, 5000), Vector3i::splat(8)),
            )
            .unwrap();
        let _ = server
            .try_edit_voxel(9, Vector3i::new(6, 6, 6), ChannelId::Sdf.index())
            .unwrap();
        assert!(
            protocol.poll_outbound(&server).is_empty(),
            "blocks outside the interest box are not sent"
        );
    }

    #[test]
    fn later_revision_wins_on_reordered_delivery() {
        let mut server = make_terrain(true);
        let mut client = make_terrain(false);
        let mut protocol = ReplicationServer::new(8);
        protocol
            .set_peer_area(3, Box3i::new(Vector3i::splat(-4), Vector3i::splat(8)))
            .unwrap();
        let first = protocol.poll_outbound(&server).remove(0).1;

        // Server edits again; second snapshot carries a higher revision.
        let _ = server
            .try_edit_voxel_metadata(Vector3i::new(3, 3, 3), Some(MetadataValue::Int(42)))
            .unwrap();
        let second = protocol.poll_outbound(&server).remove(0).1;
        assert!(second.block_revision > first.block_revision);

        // Deliver out of order: newer first, stale second must be dropped.
        let mut rx = ReplicationClient::new();
        assert!(rx.apply_snapshot(&mut client, &second));
        assert!(!rx.apply_snapshot(&mut client, &first));
        assert_eq!(
            client.voxel_metadata(Vector3i::new(3, 3, 3)),
            Some(MetadataValue::Int(42))
        );
    }

    /// A mesher that counts its builds and makes nothing.
    struct CountingMesher(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl crate::meshers::VoxelMesher for CountingMesher {
        fn build(
            &self,
            _output: &mut crate::meshers::MesherOutput,
            _input: &crate::meshers::MesherInput<'_>,
        ) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }

        fn supports_lod(&self) -> bool {
            true
        }
    }

    fn builds_for_a_viewer(demand: crate::terrain::clipbox_coordinator::MeshDemand) -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let builds = std::sync::Arc::new(AtomicUsize::new(0));
        let mut terrain = streaming_terrain_with(Arc::new(CountingMesher(builds.clone())));
        let viewer = ViewerUpdate {
            id: 3,
            demand,
            ..viewer_at(1)
        };
        page_until(&mut terrain, &[viewer], |terrain| {
            terrain.data().block_positions(0).len() >= 32
        });
        for _ in 0..40 {
            let _ = terrain.try_process(&[viewer]).unwrap();
            terrain.wait_for_pending_tasks();
        }
        assert!(terrain.shutdown_and_flush().is_ok());
        builds.load(Ordering::SeqCst)
    }

    #[test]
    fn a_viewer_that_asks_for_no_mesh_gets_none() {
        // Regression: a block was meshed when its data arrived although no
        // viewer had asked a mesh of it. A server keeps such a viewer over
        // each of its players only to load the blocks of their areas, and
        // meshing them is the largest expense there is, for meshes nobody
        // sees.
        use crate::terrain::clipbox_coordinator::MeshDemand;
        assert_eq!(
            builds_for_a_viewer(MeshDemand {
                visuals: false,
                collisions: false
            }),
            0
        );
        assert!(
            builds_for_a_viewer(MeshDemand {
                visuals: true,
                collisions: true
            }) > 0
        );
    }

    #[test]
    fn a_mesh_is_built_once_a_viewer_asks_for_it() {
        // The same terrain, with a viewer that starts asking for meshes
        // after the blocks are loaded: they are meshed then.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let builds = std::sync::Arc::new(AtomicUsize::new(0));
        let mut terrain = streaming_terrain_with(Arc::new(CountingMesher(builds.clone())));
        use crate::terrain::clipbox_coordinator::MeshDemand;
        let asking = ViewerUpdate {
            id: 3,
            ..viewer_at(1)
        };
        let silent = ViewerUpdate {
            id: 3,
            demand: MeshDemand {
                visuals: false,
                collisions: false,
            },
            ..viewer_at(1)
        };
        page_until(&mut terrain, &[silent], |terrain| {
            terrain.data().block_positions(0).len() >= 32
        });
        for _ in 0..10 {
            let _ = terrain.try_process(&[silent]).unwrap();
            terrain.wait_for_pending_tasks();
        }
        assert_eq!(builds.load(Ordering::SeqCst), 0);
        for _ in 0..10 {
            let _ = terrain.try_process(&[asking]).unwrap();
            terrain.wait_for_pending_tasks();
        }
        assert!(builds.load(Ordering::SeqCst) > 0, "meshed once asked");
        // And left alone again when the viewer stops asking.
        let built = builds.load(Ordering::SeqCst);
        for _ in 0..10 {
            let _ = terrain.try_process(&[silent]).unwrap();
            terrain.wait_for_pending_tasks();
        }
        assert_eq!(builds.load(Ordering::SeqCst), built);
        // An edit under a viewer that asks for no mesh does not mesh either.
        assert!(terrain
            .try_edit_voxel(9, Vector3i::new(2, 2, 2), ChannelId::Sdf.index())
            .unwrap()
            .is_some());
        for _ in 0..10 {
            let _ = terrain.try_process(&[silent]).unwrap();
            terrain.wait_for_pending_tasks();
        }
        assert_eq!(builds.load(Ordering::SeqCst), built);
        assert!(terrain.shutdown_and_flush().is_ok());
    }
}
