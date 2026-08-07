//! Ch 5 §5.1 — Camera Interface, §5.2 — Perspective Camera (Projective Camera Models).
//!
//! Read §5.1 first for why the interface looks the way it does (it's built to also
//! serve orthographic/spherical/realistic lens cameras, ray differentials, depth of
//! field, and motion blur — v0 uses none of that, but the shape of `CameraSample`
//! and `Camera` below leaves room for it). Then §5.2.1 "Camera Coordinate Spaces"
//! for the space definitions (camera space, screen space, NDC, raster space) before
//! touching the transform math, then §5.2.2 "Perspective Camera" for the projection
//! itself.
//!
//! v0 narrowing (see docs/pbrt-chapter-map.md, Step 1): pinhole only (no lens
//! sampling / depth of field, §5.2.3), no ray differentials, no time sampling
//! (motion blur). Add those to `CameraSample` and `Camera::generate_ray` later
//! without changing the trait's shape.

use crate::film::Film;
use crate::geometry::{Bounds2, Point3, Ray, Transform, Vector3};
use crate::spectrum::{SampledSpectrum, SampledWavelengths};
use glam::Vec2;

/// A sample position in continuous film/raster space — e.g. (12.5, 340.2) for pixel
/// (12, 340) with sub-pixel jitter. See §5.1, `CameraSample`.
///
/// pbrt's real `CameraSample` also carries `pLens` (depth of field) and `time`
/// (motion blur). Both are cut for v0.
pub struct CameraSample {
    pub p_film: Vec2,
}

/// A generated ray plus its contribution weight. See §5.1, `CameraRay`.
///
/// `weight` is a `SampledSpectrum`, not a scalar — pbrt's real `CameraRay::weight`
/// is spectral because some camera models (e.g. `RealisticCamera`, simulating an
/// actual lens system) weight rays chromatically, not just by a single brightness
/// factor. v0's only camera (`PerspectiveCamera`) always produces
/// `SampledSpectrum::ONE` — the field stays spectral in the interface so a camera
/// model that needs real chromatic weighting later doesn't change this struct's
/// shape.
pub struct CameraRay {
    pub ray: Ray,
    pub weight: SampledSpectrum,
}

pub struct CameraTransform {
    // pub render_from_camera: AnimatedTransform, // For later when we have motion blur.
    pub render_from_camera: Transform,
    pub world_from_render: Transform,
}

impl CameraTransform {
    fn new(render_from_camera: Transform) -> Self {
        Self {
            render_from_camera,
            world_from_render: Transform::IDENTITY,
        }
    }
}

/// pbrt §5.1 — Camera Interface.
///
/// The one thing every camera implementation must do: turn a film-space sample into
/// a world-space ray. Returns `Option<CameraRay>` because pbrt's real interface
/// returns `pstd::optional<CameraRay>` — some camera models (e.g. realistic lens
/// systems) can legitimately fail to produce a ray for a given sample (it misses the
/// aperture). v0's `PerspectiveCamera` always succeeds with weight 1.0, but the
/// interface keeps `Option`/`weight` so a later camera model doesn't force a
/// signature change here.
///
/// `lambda: &mut SampledWavelengths` mirrors pbrt's `GenerateRay(CameraSample,
/// SampledWavelengths &lambda)` — it's mutable because some camera models (chromatic
/// dispersion in a lens system) can call `lambda.terminate_secondary()`. v0's
/// `PerspectiveCamera` never touches it, but the parameter stays so this signature
/// doesn't need to change once a camera model that does exists.
pub trait Camera {
    fn generate_ray(
        &self,
        sample: CameraSample,
        lambda: &mut SampledWavelengths,
    ) -> Option<CameraRay>;
    fn get_film(&self) -> &dyn Film;
    fn get_transform(&self) -> &CameraTransform;
}

/// pbrt §5.2 — Perspective Camera.
pub struct PerspectiveCamera {
    film: Box<dyn Film>,
    transform: CameraTransform,
    screen_from_camera: Transform,
    raster_from_screen: Transform,
    screen_from_raster: Transform,
    camera_from_raster: Transform,
}

impl PerspectiveCamera {
    pub fn new(
        world_from_camera: Transform,
        film: Box<dyn Film>,
        fov: f32,
        screen_window: Bounds2,
    ) -> Self {
        let ndc_from_screen = Transform::scale(Vector3::new(
            1.0 / (screen_window.max.x - screen_window.min.x),
            1.0 / (screen_window.max.y - screen_window.min.y),
            1.0,
        )) * Transform::translate(Vector3::new(
            -screen_window.min.x,
            -screen_window.max.y,
            0.0,
        ));

        let raster_from_ndc = Transform::scale(Vector3::new(
            film.full_resolution().x as f32,
            -(film.full_resolution().y as f32),
            1.0,
        ));

        let raster_from_screen = raster_from_ndc * ndc_from_screen;
        let screen_from_raster = raster_from_screen.inverse();
        let screen_from_camera = Transform::perspective(fov, 1e-2, 1000.0);
        let camera_from_raster = screen_from_camera.inverse() * screen_from_raster;

        Self {
            film,
            transform: CameraTransform::new(world_from_camera),
            screen_from_camera,
            raster_from_screen,
            screen_from_raster,
            camera_from_raster,
        }
    }
}

impl Camera for PerspectiveCamera {
    fn generate_ray(
        &self,
        sample: CameraSample,
        _lambda: &mut SampledWavelengths,
    ) -> Option<CameraRay> {
        let p_film = Point3::new(sample.p_film.x, sample.p_film.y, 0.0);
        let p_camera = self.camera_from_raster.apply_point(p_film);

        let ray = self.transform.render_from_camera.apply_ray(Ray {
            origin: Point3::ZERO,
            direction: (p_camera - Point3::ZERO).normalize(),
            // t_max: sample.time,
        });

        Some(CameraRay {
            ray,
            weight: SampledSpectrum::ONE,
        })
    }

    fn get_film(&self) -> &dyn Film {
        self.film.as_ref()
    }

    fn get_transform(&self) -> &CameraTransform {
        &self.transform
    }
}

impl PerspectiveCamera {
    /// Raster space -> camera space, the one matrix `gpu_accel.rs` needs to
    /// port `generate_ray`'s `camera_from_raster.apply_point(p_film)` step to
    /// `shaders/wavefront.wgsl`'s `generate_camera_rays` kernel — the rest of
    /// that method (`render_from_camera`) is already public via
    /// `get_transform()`.
    pub fn camera_from_raster(&self) -> &Transform {
        &self.camera_from_raster
    }
}
