//! Top-level embeddable renderer API.
//!
//! This is the primary entry point for host applications: construct a `Renderer`,
//! call `render`, get back a `Film`. No CLI/filesystem/windowing assumptions live
//! here — a Blender plugin or other embedder should be able to use exactly this
//! surface.

use crate::error::RenderError;
use crate::film::RgbFilm;
use crate::gpu::GpuContext;
use crate::integrator::PathIntegrator;
use crate::scene::Scene;

#[derive(Clone, Copy, Debug)]
pub struct RenderSettings {
    pub width: u32,
    pub height: u32,
    pub samples_per_pixel: u32,
    pub max_depth: u32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 640,
            height: 480,
            samples_per_pixel: 16,
            max_depth: 5,
        }
    }
}

pub struct Renderer {
    gpu: GpuContext,
}

impl Renderer {
    /// Requests a dedicated GPU device. Async because device acquisition is
    /// async in wgpu; embedders on a sync host can drive this with `pollster`
    /// (see rspbr-cli) or their own executor.
    pub async fn new() -> Result<Self, RenderError> {
        Ok(Self {
            gpu: GpuContext::new().await?,
        })
    }

    pub fn render(&self, scene: &Scene, settings: RenderSettings) -> Result<RgbFilm, RenderError> {
        let _integrator = PathIntegrator::new(&self.gpu, scene);
        // Wavefront kernel dispatch loop lands here as chapters are implemented.
        Ok(RgbFilm::new(settings.width, settings.height))
    }
}
