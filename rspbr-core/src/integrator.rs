//! Ch 12 (Light Transport I) + Ch 15 (Wavefront Rendering on GPUs).
//!
//! The one integrator this project implements: a unidirectional path tracer
//! equivalent to pbrt's `PathIntegrator` (next-event estimation + MIS + Russian
//! roulette), restructured as a sequence of wavefront kernels over queues instead
//! of pbrt's single recursive `Li()` call:
//!
//!   generate camera rays -> intersect -> shade / sample BSDF -> trace shadow rays
//!   -> accumulate -> repeat per bounce
//!
//! Ch 15 is pbrt's own CUDA/OptiX version of this same restructuring and is the
//! primary reference while building this module.

use crate::gpu::GpuContext;
use crate::scene::Scene;

pub struct PathIntegrator {
    // Wavefront kernel pipelines and queue buffers land here as chapters are
    // implemented; see docs/pbrt-chapter-map.md.
}

impl PathIntegrator {
    pub fn new(_gpu: &GpuContext, _scene: &Scene) -> Self {
        Self {}
    }
}
