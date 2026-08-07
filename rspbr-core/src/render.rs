//! Top-level embeddable renderer API.
//!
//! This is the primary entry point for host applications: construct a `Renderer`,
//! call `render`, get back a `Film`. No CLI/filesystem/windowing assumptions live
//! here — a Blender plugin or other embedder should be able to use exactly this
//! surface.

use crate::camera::{Camera, CameraSample};
use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};
use crate::error::RenderError;
use crate::film::{Film, RgbFilm};
use crate::gpu::GpuContext;
use crate::integrator::{Integrator, SimplePathIntegrator};
use crate::sampling::{IndependentSampler, Sampler};
use crate::scene::Scene;
use crate::spectrum::{SampledSpectrum, SampledWavelengths};
use glam::{IVec2, Vec2};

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

    /// pbrt's `ImageTileIntegrator::Render`, narrowed to a single-threaded,
    /// single-wave loop: no tile-parallel dispatch (`ParallelFor2D`), no
    /// progressive sample "waves" for checkpointing, no per-thread
    /// `Sampler`/`ScratchBuffer` (one `Sampler`, mutated in place — safe here
    /// since `start_pixel_sample` fully reseeds it every iteration, and
    /// there's no scratch arena to reset). Real parallelism/tiling is a
    /// performance concern, not a correctness one, and belongs with the GPU
    /// wavefront port (Ch 15) this project is building toward — see
    /// `integrator.rs`'s module doc comment.
    ///
    /// Also narrowed vs. `RayIntegrator::EvaluatePixelSample`: no ray
    /// differentials (matches `Camera`'s v0 narrowing), no reconstruction
    /// filter importance sampling (§8.5) — jitter is uniform within the
    /// pixel, weight always 1, matching `film.rs`'s box-filter v0 note. The
    /// film written to is owned by `Renderer::render`, not `Camera`'s own
    /// (unused) `film` field: pbrt reaches the mutable film *through* the
    /// camera (`camera.GetFilm().AddSample(...)`), but doing that here would
    /// require mutating through `&Scene`, which Rust's borrow checker won't
    /// allow without interior mutability. NaN/Inf guarding is kept — a
    /// real, easy-to-hit failure mode (e.g. a near-zero BSDF pdf), not just
    /// pbrt-fidelity theater.
    ///
    /// `on_pixel_done` is called once per finished pixel (after all of its
    /// samples) — not a pbrt concept, just a hook so a host (e.g. the CLI)
    /// can drive its own progress UI (a terminal bar, a GUI callback, ...)
    /// without this crate depending on any particular one. Pass `|| {}` to
    /// ignore it.
    pub fn render(
        &self,
        scene: &Scene,
        settings: RenderSettings,
        mut on_pixel_done: impl FnMut(),
    ) -> Result<RgbFilm, RenderError> {
        let camera = scene
            .camera
            .as_ref()
            .ok_or_else(|| RenderError::InvalidScene("scene has no camera set".into()))?;
        let integrator = SimplePathIntegrator::new(settings.max_depth, true, true);
        let mut sampler = IndependentSampler::new(0, settings.samples_per_pixel);
        let mut film = RgbFilm::new(settings.width, settings.height);

        for y in 0..settings.height {
            for x in 0..settings.width {
                let p_pixel = IVec2::new(x as i32, y as i32);

                for sample_index in 0..settings.samples_per_pixel {
                    sampler.start_pixel_sample(p_pixel, sample_index, 0);

                    let mut lambda =
                        SampledWavelengths::sample_uniform(sampler.get_sample_1d(), LAMBDA_MIN, LAMBDA_MAX);

                    let jitter = sampler.get_pixel_2d();
                    let camera_sample = CameraSample {
                        p_film: Vec2::new(x as f32, y as f32) + jitter.0,
                    };

                    let Some(camera_ray) = camera.generate_ray(camera_sample, &mut lambda) else {
                        continue;
                    };

                    let mut l = integrator.li(camera_ray.ray, &mut lambda, scene, &mut sampler);
                    l = l * camera_ray.weight;
                    if !l.0.is_finite() {
                        l = SampledSpectrum::BLACK;
                    }

                    film.add_sample(p_pixel, l, &lambda, 1.0);
                }

                on_pixel_done();
            }
        }

        Ok(film)
    }
}
