//! The collider node a `VoxelInstancer` makes for an instance whose item has
//! collision shapes.

use godot::builtin::{StringName, Vector3};
use godot::classes::notify::Node3DNotification;
use godot::classes::rigid_body_3d::FreezeMode;
use godot::classes::{IRigidBody3D, MultiMeshInstance3D, RigidBody3D};
use godot::prelude::*;
use voxel_core::math::{Vector3f, Vector3i};

/// A Godot `RigidBody3D`, held still, that a `VoxelInstancer` makes for an
/// instance of an item with collision shapes: the instance then collides,
/// although a MultiMesh draws it. Its children are a `CollisionShape3D` per
/// shape of the item. Freeing the node removes the instance from the
/// instancer as well.
#[derive(GodotClass)]
#[class(base = RigidBody3D, rename = VoxelInstancerRigidBody)]
pub struct VoxelInstancerRigidBodyGD {
    base: Base<RigidBody3D>,
    /// The instancer that made the node and the instance it is for, while the
    /// two are attached. The instancer detaches a body it frees itself, so
    /// that freeing it does not remove the instance.
    attachment: Option<Attachment>,
}

/// What a body is to its instancer: the block its instance is in, and which
/// instance of which item it is.
pub(crate) struct Attachment {
    pub(crate) instancer: Gd<crate::voxel_buffer::VoxelInstancerGD>,
    pub(crate) block: Vector3i,
    pub(crate) lod: u8,
    pub(crate) item_index: usize,
    /// Where the instance stands.
    pub(crate) position: Vector3f,
    /// The id of the item in the library of the instancer.
    pub(crate) item_id: i64,
}

#[godot_api]
impl IRigidBody3D for VoxelInstancerRigidBodyGD {
    fn init(base: Base<RigidBody3D>) -> Self {
        // Held still, as upstream's constructor holds it: a collider never
        // moves on its own.
        let mut body = base.to_init_gd();
        body.set_freeze_mode(FreezeMode::STATIC);
        body.set_freeze_enabled(true);
        Self {
            base,
            attachment: None,
        }
    }

    fn on_notification(&mut self, what: Node3DNotification) {
        // Out of the tree: freed by the user, most likely.
        if what == Node3DNotification::UNPARENTED {
            self.tell_the_instancer();
        }
    }
}

#[godot_api]
impl VoxelInstancerRigidBodyGD {
    /// The id in the library of the instancer of the item whose instance the
    /// body is for, or -1 when no instancer owns the body any more.
    #[func]
    fn get_library_item_id(&self) -> i64 {
        self.attachment
            .as_ref()
            .map(|attachment| attachment.item_id)
            .unwrap_or(-1)
    }

    /// Free the body at the end of the frame, and tell the instancer now, so
    /// the instance goes with it. For a script that frees bodies from within
    /// a callback of the instancer, where `queue_free` would tell it only
    /// when it is too late to add nodes under the instancer.
    #[func]
    fn queue_free_and_notify_instancer(&mut self) {
        self.base_mut().queue_free();
        self.tell_the_instancer();
    }
}

impl VoxelInstancerRigidBodyGD {
    /// Tie the body to the instancer that made it, for `instance`.
    pub(crate) fn attach(&mut self, attachment: Attachment) {
        self.attachment = Some(attachment);
    }

    /// Untie the body from its instancer: the instancer frees it itself, and
    /// the instance stays.
    pub(crate) fn detach(&mut self) {
        self.attachment = None;
    }

    /// Tell the instancer that the instance of the body went. At the end of
    /// the frame, since the body leaves the tree while the instancer may be
    /// running.
    fn tell_the_instancer(&mut self) {
        let Some(attachment) = self.attachment.take() else {
            return;
        };
        let mut instancer = attachment.instancer;
        let _ = instancer.try_call_deferred(
            &StringName::from("_body_released"),
            &[
                godot::builtin::Vector3i::new(
                    attachment.block.x,
                    attachment.block.y,
                    attachment.block.z,
                )
                .to_variant(),
                i64::from(attachment.lod).to_variant(),
                (attachment.item_index as i64).to_variant(),
                Vector3::new(
                    attachment.position.x,
                    attachment.position.y,
                    attachment.position.z,
                )
                .to_variant(),
            ],
        );
    }
}

/// The instance shader parameter a fading MultiMesh animates. A material
/// that fades its instances declares `instance uniform vec2 u_lod_fade`.
pub(crate) const LOD_FADE_PARAMETER: &str = "u_lod_fade";

/// Where the fade of a MultiMesh stands: how far it went from 0 to 1, and
/// whether its instances appear (the block loaded) or vanish (it unloaded).
pub(crate) fn set_lod_fade(node: &mut Gd<MultiMeshInstance3D>, progress: f32, appearing: bool) {
    node.set_instance_shader_parameter(
        &StringName::from(LOD_FADE_PARAMETER),
        &Vector2::new(progress, f32::from(appearing)).to_variant(),
    );
}
