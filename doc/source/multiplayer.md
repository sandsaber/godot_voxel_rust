# Multiplayer

Status: **replication without a transport**. `VoxelTerrainReplicator`, a
`Node` of this port (upstream has no such class), takes the edited blocks of
a server's `VoxelTerrain` to the terrains of the players. It makes no
connection: the frames are bytes, and a script of the game carries them over
whatever it uses. It is checked by `rust/voxel-gdext/smoke_test/replication.tscn`
(47 checks through Godot) and by the tests of
`rust/voxel-core/src/terrain/replication.rs`.

The C++ engine had nothing of the kind: a game wrote its own from the viewer
notifications, which are here too (see [Writing your own](#writing-your-own)).

## The rules

- **The server is the only one that writes.** A client never sends a voxel.
  What players ask of the world goes to the server by the game's own means,
  and the server edits as it would locally.
- **Only edited blocks cross.** A block the generator makes is made the same
  way on every client, so it is never sent. A block is edited once a tool
  wrote it or a stream loaded it.
- **Each peer watches an area.** The server is told where each peer is; it
  sends that peer the edited blocks inside that area and none outside.
- **Each revision goes once**, until the peer leaves the area and comes back:
  then the blocks are sent again, for a client that dropped them.
- **Whole blocks, at LOD 0.** An edit goes as the complete block it touched,
  compressed the way region files are, never as the shape of the brush. A
  client meshes its own blocks and makes its own coarser ones.

## Using it

A replicator is a child of the terrain it serves. `role` picks what it does:
`ROLE_SERVER` (0, the default) under the terrain every player edits,
`ROLE_CLIENT` (1) under the terrain of one player. A method of the other role
is refused with an error.

Server, with a node for each remote player that has a replicator at the path
the player's own has:

```gdscript
extends Node

@onready var replicator: VoxelTerrainReplicator = $ServerTerrain/Replicator

func _process(_delta: float) -> void:
    for peer_id in multiplayer.get_peers():
        # Where that player is, and how far around them they watch.
        replicator.set_peer_area(peer_id, puppets[peer_id].global_position, 6)
        for frame in replicator.poll_outbound(peer_id):
            puppets[peer_id].replicator.take_frame.rpc_id(peer_id, frame)
```

Client, on the player's replicator:

```gdscript
extends VoxelTerrainReplicator

func _ready() -> void:
    role = ROLE_CLIENT

func take_frame(frame: PackedByteArray) -> void:
    receive_frame(frame)
```

The lines that move a frame are an ordinary Godot setup, shown to say where
the frames go; they are not part of this port, and the smoke scene moves its
frames from hand to hand instead.

`set_peer_area` does two things. It tells the replicator where the peer
watches: the blocks within `radius_blocks` data blocks of the block `center`
is in, on each axis, cut where the terrain stops loading
(`max_view_distance`, 128 voxels by default, so a radius of more than 7
blocks is cut there). And it puts a `VoxelViewer` on the server terrain for
that peer, named `ReplicatorPeer<id>`, asking for no mesh: the terrain then
loads the blocks of the area, edited or not, so a server without a player of
its own has them to send. The viewer goes when the peer is removed or the
replicator leaves the tree. The terrain must be in the scene tree: out of
it, `set_peer_area` is refused and makes no viewer, for the area is found
from the terrain's place in the world.

Call `poll_outbound` every frame or every network tick, for each peer in
turn. It gives at most 128 frames a call, the rest at the next; and it walks
the terrain once after a change, not once per peer per call. A full 128
frames cost about 2 ms of compression on the main thread, with 16³ blocks and
a 32-bit SDF (measured in release on Linux x86_64).

## `VoxelTerrainReplicator`

| Member | Role | What it does |
|---|---|---|
| `role` | | `ROLE_SERVER` (0) or `ROLE_CLIENT` (1). Saved with the scene. |
| `set_peer_area(peer_id: int, center: Vector3, radius_blocks: int)` | server | Where a peer watches, and the viewer that loads it. |
| `remove_peer(peer_id: int)` | server | Forgets a peer; its viewer goes. |
| `poll_outbound(peer_id: int) -> Array` | server | The frames for that peer, each a `PackedByteArray`. |
| `receive_frame(frame: PackedByteArray) -> bool` | client | Takes one frame. `true` when the snapshot was taken. |
| `reset_client()` | client | Forgets every snapshot. For joining again. |
| `get_role() -> int`, `set_role(role: int)` | | `role`; a role that is neither of the two is refused. |

## What a client does with a frame

A frame is one LOD 0 block: 28 bytes (kind, version 1, position, LOD,
revision, payload length) and the block in the v4 serializer bytes under LZ4,
the same as a region file holds.

- **A block the terrain holds** is written in place, like an edit: meshed
  again, and saved by the terrain's stream when it unloads.
- **A block the terrain does not hold yet** is kept by the client, and served
  when the terrain loads it, so the block is right the first time the player
  sees it. This is the usual case when a player arrives somewhere: the server
  sends as soon as the peer's area covers an edited block, before the
  client's own viewer reaches it.
- **A frame that arrives while the block is loading** is kept the same way
  and written into the block once it is there. The replicator does that in
  its `_process`, and only while something is waiting.
- **An older frame, or one the client already has**, changes nothing and
  gives `false`. A frame that is not a snapshot, is cut short, has bytes
  after its payload, is above LOD 0 or does not decode is refused the same
  way, and kept nowhere.
- **Unloaded and loaded again**, a block comes back edited: the terrain's
  stream saved it, and the client still keeps it.

The client keeps at most 16384 blocks and 64 MB of them, the least recently
used going first. A block dropped from there is edited again when the server
next sends it: when the peer's area comes back over it, or the block changes.

The revisions are the server's own and begin again with its process. A
client that joins again, or whose server restarted, calls `reset_client()`
first. That forgets what the replicator keeps; the blocks the terrain's own
stream saved are that stream's still, so a rejoining client gets a fresh
terrain or a fresh stream.

## Writing your own

A game that wants another protocol (deltas, a budget of its own, encryption)
writes it from the notifications `VoxelTerrain` gives, as games did with the
C++ engine. They are on `VoxelTerrain`, not on `VoxelLodTerrain`.

| Member | What it gives |
|---|---|
| `VoxelViewer.network_peer_id` | The peer a viewer stands for; `0` when it is not networked. |
| `VoxelViewer.requires_data_block_notifications` | The terrain tells that viewer of each data block entering its reach. |
| `block_enter_notification_enabled`, `set_block_enter_notification_enabled(enabled)` | On: every block the terrain loads is reported, to peer `0`. Off by default. |
| `_on_data_block_entered(info: VoxelDataBlockEnterInfo)` | Override in a script. `info.get_network_peer_id()` is the peer to tell, `are_voxels_edited()` whether there is anything to send, `get_block_x()`, `get_block_y()`, `get_block_z()` and `get_lod_index()` where, and `get_voxels()` a `VoxelBuffer` copy of the block. |
| `area_edit_notification_enabled`, `set_area_edit_notification_enabled(enabled)` | On: each committed edit is reported. Off by default. |
| `_on_area_edited(area_origin: Vector3i, area_size: Vector3i)` | Override in a script. The box an edit touched. |
| `get_viewer_network_peer_ids_in_area(area_origin: Vector3i, area_size: Vector3i) -> PackedInt32Array` | The peers of the viewers whose reach meets a box. |

A server of that kind puts a `VoxelViewer` on its terrain for each player,
with `network_peer_id` set, and moves it as the player moves. A viewer with
`requires_visuals` and `requires_collisions` off only keeps the data of its
box loaded; no mesh is built for it.

For either way, the client's viewer is given a slightly smaller view distance
than the server's area for that peer, so that an edited block reaches the
client before the client loads it.

## Limits

- **No transport, and no security of its own.** A frame is not signed or
  encrypted. A client takes the content of a frame on the trust it has in
  whoever sent it; the decode is bounded (`DecodeLimits`, as for a file), so
  a malformed frame is refused and cannot ask for more than a block's worth
  of memory. Use a transport you trust.
- **Server and client share a block size.** A snapshot that is a block of
  another size is refused.
- **Under a `VoxelTerrain` only.** The parent must be a `VoxelTerrain`;
  `VoxelLodTerrain` has no notifications and no replicator.
- **Not replicated:** instances (trees, rocks and their removals), modifiers,
  generator and stream settings. A game syncs those as it did with the C++
  engine, by giving every peer the same resources.
- **`VoxelTerrainMultiplayerSynchronizer`** is not registered.

## What is checked

`replication.tscn` runs two servers and two clients in one process and moves
the frames by hand. It checks: only edited blocks are sent, two for a brush
at a block's edge; each revision once; a peer outside the area gets nothing;
a peer that leaves and returns is sent the blocks again and a client that
keeps them ignores them; garbage is refused; `reset_client`; the roles; the
viewer a server makes for a peer and where `remove_peer` takes it; a server
with no player of its own sends the edits of a peer's area and builds no
mesh, and holds nothing while it has no viewer; a peer area is refused while
its terrain is out of the tree; a client keeps the frames of blocks it does
not hold, and they are edited when its player gets there and after the player
leaves and comes back; and every terrain shuts down.

The tests in `voxel-core` add what Godot cannot show: the poll walks the
terrain once per change however many peers poll; a poll gives at most 128
frames; the cache evicts the least recently used; a snapshot arriving while
its block loads is not lost, and one a load took is not written twice; the
stream answers from the cache before the terrain's own; and a viewer that
asks for no mesh gets none, until it asks.
