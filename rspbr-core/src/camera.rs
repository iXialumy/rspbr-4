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

use crate::geometry::Ray;
use crate::spectrum::SampledSpectrum;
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

/// pbrt §5.1 — Camera Interface.
///
/// The one thing every camera implementation must do: turn a film-space sample into
/// a world-space ray. Returns `Option<CameraRay>` because pbrt's real interface
/// returns `pstd::optional<CameraRay>` — some camera models (e.g. realistic lens
/// systems) can legitimately fail to produce a ray for a given sample (it misses the
/// aperture). v0's `PerspectiveCamera` always succeeds with weight 1.0, but the
/// interface keeps `Option`/`weight` so a later camera model doesn't force a
/// signature change here.
pub trait Camera {
    fn generate_ray(&self, sample: CameraSample) -> Option<CameraRay>;
}

/// pbrt §5.2 — Perspective Camera.
///
/// TODO(you): what fields does this need to go from a film-space sample to a
/// world-space ray? You'll want something that captures the camera-to-world
/// transform (§5.2.1) and enough about the field of view / image resolution to
/// build the raster-to-camera mapping (§5.2.2, look at how `screenWindow` and the
/// perspective transform combine). `Transform` from `crate::geometry` is your
/// building block — don't reimplement matrix math.
pub struct PerspectiveCamera {
    // TODO(you)
}

impl Camera for PerspectiveCamera {
    fn generate_ray(&self, sample: CameraSample) -> Option<CameraRay> {
        let _ = sample;
        todo!("§5.2.2 — map sample.p_film through raster -> camera -> world space")
    }
}
