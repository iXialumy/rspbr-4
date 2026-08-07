//! Ch 13 — Light Transport I: Surface Reflection.
//!
//! pbrt splits this into a small class hierarchy: `Integrator` (owns the
//! scene: aggregate + lights), `ImageTileIntegrator` (implements the
//! pixel/tile/sample loop, deferring each sample to `EvaluatePixelSample`),
//! `RayIntegrator` (implements that by generating the camera ray and calling
//! the one method concrete integrators differ on: `Li`). Only the last cut
//! point matters here — this project has exactly one integrator trait, and
//! the pixel/sample loop (pbrt's `ImageTileIntegrator::Render`) lives once in
//! `render.rs`, not duplicated per implementation.
//!
//! `Li`'s signature is narrowed from pbrt's real
//! `Li(RayDifferential, SampledWavelengths&, Sampler, ScratchBuffer&, VisibleSurface*)`:
//! `RayDifferential` -> `Ray` (no ray differentials yet, matches `Camera`'s v0
//! narrowing); `ScratchBuffer` is a C++ arena-allocation optimization with no
//! Rust equivalent needed (ordinary allocation is fine here); `VisibleSurface*`
//! is an AOV/denoising output cut as a whole missing subsystem, same as
//! before. `Scene` is added explicitly since Rust `dyn Trait` objects can't
//! hold borrowed scene data the way pbrt's `Integrator` base class fields do
//! (see `PrimitiveIntersection`'s doc comment in `accel.rs` for the same
//! trade-off).

use crate::bxdf::{BSDF, BxDfReflTransFlags, TransportMode};
use crate::geometry::{Normal3, Point3, Ray, Vector3};
use crate::light::LightSampleContext;
use crate::material::MaterialEvalContext;
use crate::sampling::Sampler;
use crate::scene::Scene;
use crate::spectrum::{SampledSpectrum, SampledWavelengths};

/// pbrt §6.8.6's `ShadowEpsilon` role: since v0 has no `Point3fi` error
/// tracking (see docs/pbrt-chapter-map.md's open decision), ray origins are
/// offset by a fixed amount along the surface normal instead of a
/// precision-correct bound, to avoid self-intersection ("shadow acne").
const SHADOW_EPSILON: f32 = 1e-3;

/// Offsets `p` along `n`, on the side that faces `d` — pbrt's
/// `OffsetRayOrigin`, minus the `Point3fi` error-bound math (see
/// `SHADOW_EPSILON`).
fn offset_ray_origin(p: Point3, n: Normal3, d: Vector3) -> Point3 {
    let sign = if n.0.dot(d.0) > 0.0 { 1.0 } else { -1.0 };
    p + Vector3(n.0 * (SHADOW_EPSILON * sign))
}

/// pbrt's `Interaction::SpawnRay(wi)` — continues a path in direction `wi`
/// after a BSDF sample.
fn spawn_ray(p: Point3, n: Normal3, wi: Vector3) -> Ray {
    Ray {
        origin: offset_ray_origin(p, n, wi),
        direction: wi,
    }
}

/// pbrt's `Interaction::SpawnRayTo(p2)` + `Integrator::Unoccluded` — a shadow
/// ray from `p_from` to `p_to`, stopping just short of `p_to` (`t_max = 1 -
/// ShadowEpsilon`, matching pbrt's convention for an un-normalized `SpawnRayTo`
/// direction) so the ray doesn't re-hit the light's own endpoint.
fn unoccluded(scene: &Scene, p_from: Point3, n: Normal3, p_to: Point3) -> bool {
    let origin = offset_ray_origin(p_from, n, p_to - p_from);
    let direction = p_to - origin;
    !scene.aggregate.intersect_p(
        &Ray { origin, direction },
        1.0 - SHADOW_EPSILON,
    )
}

/// pbrt §13.1's `RayIntegrator::Li` cut point — the one method every
/// integrator implements. See the module doc comment for what's narrowed out
/// of the real signature and why.
pub trait Integrator {
    fn li(
        &self,
        ray: Ray,
        lambda: &mut SampledWavelengths,
        scene: &Scene,
        sampler: &mut dyn Sampler,
    ) -> SampledSpectrum;
}

/// pbrt §13.4 — A Simple Path Integrator: unidirectional path tracing with no
/// MIS and no Russian roulette (unlike the full `PathIntegrator`), toggling
/// light sampling (next-event estimation) and/or BSDF sampling independently
/// via `sample_lights`/`sample_bsdf`.
///
/// pbrt's real version also holds a `LightSampler lightSampler` (§12.5,
/// usually `UniformLightSampler`). v0 has exactly one sampling strategy
/// (uniform) and no scene ever needs to swap it, so it's inlined directly in
/// `li` rather than introduced as its own trait — nothing behavioral is lost,
/// since `UniformLightSampler` would do the same thing.
///
/// Also narrowed vs. the book: no emitted-light bookkeeping
/// (`specularBounce`/`Le` on hit surfaces) — v0 has no area or infinite
/// lights (Step 6's only light is `PointLight`, a delta light with no `Le`),
/// so that entire code path is currently unreachable, not just simplified.
pub struct SimplePathIntegrator {
    pub max_depth: u32,
    pub sample_lights: bool,
    pub sample_bsdf: bool,
}

impl SimplePathIntegrator {
    pub fn new(max_depth: u32, sample_lights: bool, sample_bsdf: bool) -> Self {
        Self {
            max_depth,
            sample_lights,
            sample_bsdf,
        }
    }
}

impl Integrator for SimplePathIntegrator {
    fn li(
        &self,
        mut ray: Ray,
        lambda: &mut SampledWavelengths,
        scene: &Scene,
        sampler: &mut dyn Sampler,
    ) -> SampledSpectrum {
        let mut l = SampledSpectrum::BLACK;
        let mut beta = SampledSpectrum::ONE;
        let mut depth = 0;

        loop {
            let Some(hit) = scene.aggregate.intersect(&ray, f32::INFINITY) else {
                // No infinite lights in v0 (see the struct doc comment) — a
                // miss contributes nothing.
                break;
            };
            let isect = &hit.intr;

            let ctx = MaterialEvalContext::from(isect);
            let bxdf = hit.material.get_bxdf(&ctx, lambda);
            let bsdf = BSDF::new_from_normal(isect.n, bxdf);

            if depth == self.max_depth {
                break;
            }
            depth += 1;

            let wo = Vector3(-ray.direction.0);

            if self.sample_lights && !scene.lights.is_empty() {
                let light_count = scene.lights.len();
                let light_index =
                    ((sampler.get_sample_1d() * light_count as f32) as usize).min(light_count - 1);
                let light_pmf = 1.0 / light_count as f32;
                let light = &scene.lights[light_index];

                let u_light = sampler.get_sample_2d();
                let light_ctx = LightSampleContext::from(isect);
                if let Some(ls) = light.sample_li(light_ctx, u_light, *lambda, false) {
                    if !ls.l.is_black() && ls.pdf > 0.0 {
                        let f =
                            bsdf.f(wo, ls.wi, TransportMode::Radiance) * ls.wi.0.dot(isect.n.0).abs();
                        if !f.is_black() && unoccluded(scene, isect.p, isect.n, ls.p_light) {
                            l += beta * f * (ls.l / (light_pmf * ls.pdf));
                        }
                    }
                }
            }

            if !self.sample_bsdf {
                break;
            }
            let Some(bs) = bsdf.sample_f(
                wo,
                sampler.get_sample_1d(),
                sampler.get_sample_2d(),
                TransportMode::Radiance,
                BxDfReflTransFlags::All,
            ) else {
                break;
            };

            beta = beta * bs.f * (bs.wi.0.dot(isect.n.0).abs() / bs.pdf);
            if beta.is_black() {
                break;
            }
            ray = spawn_ray(isect.p, isect.n, bs.wi);
        }

        l
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accel::{GeometricPrimitive, Primitive};
    use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};
    use crate::geometry::Transform;
    use crate::light::{Light, PointLight};
    use crate::material::{DiffuseMaterial, Material};
    use crate::sampling::IndependentSampler;
    use crate::shapes::{Shape, Sphere};
    use crate::spectrum::{ConstantSpectrum, Spectrum};
    use glam::Vec4;
    use std::f32::consts::PI;

    fn lambda() -> SampledWavelengths {
        SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX)
    }

    /// A unit sphere at the origin plus a point light on the +z axis, `light_z`
    /// units out. The camera ray below hits the sphere's near pole at
    /// `(0, 0, 1)`, so the light sits `light_z - 1` units from the hit point,
    /// straight along the surface normal.
    fn sphere_scene(reflectance: f32, light_z: f32, intensity: f32) -> Scene {
        let mut scene = Scene::new();
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(1.0, Transform::IDENTITY)),
            Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(reflectance)))),
        )));
        scene.add_light(Light::Point(PointLight::new(
            Transform::translate(Vector3::new(0.0, 0.0, light_z)),
            Spectrum::Constant(ConstantSpectrum::new(intensity)),
            1.0,
        )));
        scene
    }

    fn camera_ray() -> Ray {
        Ray {
            origin: Point3::new(0.0, 0.0, 5.0),
            direction: Vector3::new(0.0, 0.0, -1.0),
        }
    }

    fn assert_spectrum_approx_eq(a: SampledSpectrum, b: SampledSpectrum) {
        assert!((a.0 - b.0).length() < 1e-4, "{a:?} != {b:?}");
    }

    #[test]
    fn li_is_black_when_ray_misses_everything() {
        let scene = Scene::new();
        let integrator = SimplePathIntegrator::new(5, true, true);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let ray = Ray {
            origin: Point3::new(0.0, 0.0, 5.0),
            direction: Vector3::new(0.0, 1.0, 0.0),
        };
        let l = integrator.li(ray, &mut lambda, &scene, &mut sampler);
        assert!(l.is_black());
    }

    #[test]
    fn li_accumulates_direct_lighting_from_a_point_light() {
        let scene = sphere_scene(0.8, 10.0, 1.0);
        // sample_bsdf: false — isolates the light-sampling (NEE) term, since a
        // continued bounce off a convex sphere with no other geometry always
        // misses and contributes nothing anyway; this keeps the expected value
        // exact instead of "exact up to a term that happens to be zero."
        let integrator = SimplePathIntegrator::new(5, true, false);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let l = integrator.li(camera_ray(), &mut lambda, &scene, &mut sampler);

        // f = reflectance/pi, cos_theta = 1 (wi runs straight along n), light
        // pmf = 1 (only light), light pdf = 1 (delta light), falloff = 1/9^2.
        let expected = 0.8 / PI / 81.0;
        assert_spectrum_approx_eq(l, SampledSpectrum(Vec4::splat(expected)));
    }

    #[test]
    fn li_is_black_when_the_light_is_occluded() {
        let mut scene = sphere_scene(0.8, 10.0, 1.0);
        // A second, opaque sphere sits between the hit point (z=1) and the
        // light (z=10) — but *behind* the camera ray's origin (z=5), so it
        // blocks the shadow ray without also being the first thing the
        // camera ray itself hits.
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(0.3, Transform::translate(Vector3::new(0.0, 0.0, 7.0)))),
            Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(0.5)))),
        )));
        let integrator = SimplePathIntegrator::new(5, true, false);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let l = integrator.li(camera_ray(), &mut lambda, &scene, &mut sampler);
        assert!(l.is_black());
    }

    #[test]
    fn li_is_black_when_light_sampling_is_disabled() {
        // No area/infinite lights in v0, so with NEE off there's no way to
        // gather any radiance, even with a bright, unoccluded light.
        let scene = sphere_scene(0.8, 10.0, 1.0);
        let integrator = SimplePathIntegrator::new(5, false, true);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let l = integrator.li(camera_ray(), &mut lambda, &scene, &mut sampler);
        assert!(l.is_black());
    }

    #[test]
    fn li_is_black_at_max_depth_zero() {
        // The depth == max_depth check fires before light sampling ever runs.
        let scene = sphere_scene(0.8, 10.0, 1.0);
        let integrator = SimplePathIntegrator::new(0, true, true);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let l = integrator.li(camera_ray(), &mut lambda, &scene, &mut sampler);
        assert!(l.is_black());
    }

    #[test]
    fn li_is_black_when_scene_has_no_lights() {
        let mut scene = Scene::new();
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(1.0, Transform::IDENTITY)),
            Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(0.8)))),
        )));
        let integrator = SimplePathIntegrator::new(5, true, true);
        let mut sampler = IndependentSampler::new(0, 1);
        let mut lambda = lambda();

        let l = integrator.li(camera_ray(), &mut lambda, &scene, &mut sampler);
        assert!(l.is_black());
    }
}
