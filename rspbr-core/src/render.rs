//! Top-level embeddable renderer API.
//!
//! This is the primary entry point for host applications: construct a `Renderer`,
//! call `render`, get back a `Film`. No CLI/filesystem/windowing assumptions live
//! here — a Blender plugin or other embedder should be able to use exactly this
//! surface.

use crate::camera::{Camera, CameraSample};
use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};
use crate::error::RenderError;
use crate::film::RgbFilm;
use crate::gpu::GpuContext;
use crate::gpu_accel::GpuScene;
use crate::integrator::{Integrator, SimplePathIntegrator};
use crate::parallel::{parallel_for_2d, TileBounds};
use crate::sampling::{IndependentSampler, Sampler};
use crate::scene::Scene;
use crate::spectrum::{SampledSpectrum, SampledWavelengths};
use crate::wavefront::{WaveConfig, WavefrontState};
use glam::{IVec2, Vec2, Vec3};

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

    /// pbrt's `ImageTileIntegrator::Render` (§B.6): one rayon task per tile,
    /// merged into `film` after. `on_pixel_done` is `Fn + Sync` since tiles
    /// call it concurrently.
    pub fn render(
        &self,
        scene: &Scene,
        settings: RenderSettings,
        on_pixel_done: impl Fn() + Sync,
    ) -> Result<RgbFilm, RenderError> {
        let camera = scene
            .camera
            .as_ref()
            .ok_or_else(|| RenderError::InvalidScene("scene has no camera set".into()))?;
        let integrator = SimplePathIntegrator::new(settings.max_depth, true, true);
        let mut film = RgbFilm::new(settings.width, settings.height);

        let render_tile = |tile: TileBounds| -> Vec<(IVec2, Vec3, f32)> {
            let mut sampler = IndependentSampler::new(0, settings.samples_per_pixel);

            tile.pixels()
                .map(|p_pixel| {
                    let mut rgb_sum = Vec3::ZERO;
                    let mut weight_sum = 0.0f32;

                    for sample_index in 0..settings.samples_per_pixel {
                        sampler.start_pixel_sample(p_pixel, sample_index, 0);

                        let mut lambda = SampledWavelengths::sample_uniform(
                            sampler.get_sample_1d(),
                            LAMBDA_MIN,
                            LAMBDA_MAX,
                        );

                        let jitter = sampler.get_pixel_2d();
                        let camera_sample = CameraSample {
                            p_film: Vec2::new(p_pixel.x as f32, p_pixel.y as f32) + jitter.0,
                        };

                        let Some(camera_ray) = camera.generate_ray(camera_sample, &mut lambda) else {
                            continue;
                        };

                        let mut l = integrator.li(camera_ray.ray, &mut lambda, scene, &mut sampler);
                        l = l * camera_ray.weight;
                        if !l.0.is_finite() {
                            l = SampledSpectrum::BLACK;
                        }

                        rgb_sum += film.sensor().to_sensor_rgb(l, &lambda).0;
                        weight_sum += 1.0;
                    }

                    on_pixel_done();
                    (p_pixel, rgb_sum, weight_sum)
                })
                .collect()
        };

        let tiles = parallel_for_2d(settings.width, settings.height, render_tile);
        for tile_results in tiles {
            for (p_pixel, rgb_sum, weight_sum) in tile_results {
                film.accumulate_rgb(p_pixel, rgb_sum, weight_sum);
            }
        }

        Ok(film)
    }

    /// The GPU wavefront path — same signature/contract as `render`, so
    /// callers can pick either. v0 fixes `samples_per_wave == width * height`
    /// (one wave = one sample per pixel), so this just loops
    /// `samples_per_pixel` waves; decoupling wave size from image size to
    /// match pbrt's memory-budget model is still open (Ch 8 in the chapter
    /// map). `on_pixel_done` fires once per wave, not per pixel.
    pub fn render_gpu(
        &self,
        scene: &Scene,
        settings: RenderSettings,
        on_pixel_done: impl Fn() + Sync,
    ) -> Result<RgbFilm, RenderError> {
        if scene.camera.is_none() {
            return Err(RenderError::InvalidScene("scene has no camera set".into()));
        }

        let gpu_scene = GpuScene::from_scene(&self.gpu, scene);

        let mut config = WaveConfig {
            samples_per_wave: settings.width * settings.height,
            image_width: settings.width,
            image_height: settings.height,
            max_depth: settings.max_depth,
            light_count: gpu_scene.acceleration.light_count,
            base_seed_hi: 0,
            base_seed_lo: 0,
            sample_index: 0,
        };
        let state = WavefrontState::new(&self.gpu, config, &gpu_scene);

        for sample_index in 0..settings.samples_per_pixel {
            config.sample_index = sample_index;
            state.dispatch_wave(&self.gpu, config);
            on_pixel_done();
        }

        let pixels = state.read_film(&self.gpu);
        Ok(RgbFilm::from_gpu_pixels(settings.width, settings.height, &pixels))
    }
}
