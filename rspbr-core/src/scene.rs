//! Scene assembly: host-side representation that gets flattened into GPU buffers.
//!
//! This is the primary embedding surface — a host application (CLI scene-file
//! loader, Blender plugin exporter, etc.) builds a `Scene` via this API without
//! knowing anything about wgpu or WGSL.

use crate::accel::{NaiveAggregate, Primitive};
use crate::camera::PerspectiveCamera;
use crate::light::Light;

#[derive(Default)]
pub struct Scene {
    pub camera: Option<PerspectiveCamera>,
    pub aggregate: NaiveAggregate,
    pub lights: Vec<Box<dyn Light>>,
}

impl Scene {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_camera(&mut self, camera: PerspectiveCamera) -> &mut Self {
        self.camera = Some(camera);
        self
    }

    pub fn add_primitive(&mut self, primitive: Box<dyn Primitive>) -> &mut Self {
        self.aggregate.primitives.push(primitive);
        self
    }

    pub fn add_light(&mut self, light: Box<dyn Light>) -> &mut Self {
        self.lights.push(light);
        self
    }
}
