//! Ch 6 — Shapes.
//!
//! v1 scope: triangle meshes only (+ maybe sphere for quick test scenes). Every
//! additional analytic shape is another hand-written WGSL intersection branch —
//! see docs/pbrt-chapter-map.md.

use glam::Vec3;

/// Host-side triangle mesh, flattened to buffers before upload to the GPU.
pub struct TriangleMesh {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub indices: Vec<u32>,
}
