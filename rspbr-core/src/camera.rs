//! Ch 5 — Cameras.
//!
//! v1 scope: perspective camera only (see docs/pbrt-chapter-map.md open decisions).

use crate::geometry::Transform;

#[derive(Clone, Copy, Debug)]
pub struct PerspectiveCamera {
    pub camera_to_world: Transform,
    pub fov_y_radians: f32,
}
