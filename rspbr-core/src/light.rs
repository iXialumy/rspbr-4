//! Ch 12 — Light Sources.
//!
//! pbrt's `TaggedPointer` polymorphism becomes a Rust `enum` host-side and an
//! integer-tag `switch` in WGSL — same dispatch pattern used for `bxdf` and
//! `texture`.

use crate::geometry::{Normal3, Point2, Point3, Transform, Vector3};
use crate::shapes::SurfaceInteraction;
use crate::spectrum::{SampledSpectrum, SampledWavelengths, Spectrum};
use std::f32::consts::PI;

/// pbrt's `LightLiSample::pLight` is a full `Interaction` (surface info for
/// MIS on area lights). Narrowed to a bare `Point3` for v0 — the only light
/// (`PointLight`) has no surface to describe, just a position for the shadow
/// ray's far endpoint.
pub struct LightLiSample {
    pub l: SampledSpectrum,
    pub wi: Vector3,
    pub pdf: f32,
    pub p_light: Point3,
}

pub enum LightType {
    DeltaPosition,
    DeltaDirection,
    Area,
    Infinite,
}

impl LightType {
    pub fn is_delta_light(&self) -> bool {
        match self {
            LightType::DeltaPosition | LightType::DeltaDirection => true,
            _ => false,
        }
    }
}

pub struct LightSampleContext {
    pub pi: Point3,
    pub n: Normal3,
    pub ns: Normal3,
}

impl LightSampleContext {
    pub fn new(pi: Point3, n: Normal3, ns: Normal3) -> Self {
        Self { pi, n, ns }
    }

    /// pbrt's `Point3f p() const { return Point3f(pi); }` — narrows the
    /// (here, already-plain) position out of `pi`. Kept as a method rather
    /// than inlining `ctx.pi` at call sites so a future `Point3fi` upgrade
    /// (see docs/pbrt-chapter-map.md's open decision) only touches this one
    /// line, not every caller.
    pub fn p(&self) -> Point3 {
        self.pi
    }
}

// pbrt also overloads this ctor for a bare `Interaction` (no normal) and for
// an explicit `Point3fi`/`n`/`ns` triple where `n != ns` (area-light shading
// normal vs. geometric normal). v0's `SurfaceInteraction` doesn't carry a
// separate `Interaction` base type or a shading normal yet, so both collapse
// into this one conversion.
impl From<&SurfaceInteraction> for LightSampleContext {
    fn from(si: &SurfaceInteraction) -> Self {
        Self::new(si.p, si.n, si.n)
    }
}

/// pbrt §12.1 — Light Interface, narrowed to the methods v0 actually calls.
///
/// `enum`, not `dyn Trait`: same reasoning as `shapes::Shape`/`material::Material`/
/// `spectrum::Spectrum` — `gpu_accel.rs` needs to read a light's concrete data
/// (position, intensity spectrum, scale) back out to build its GPU light
/// buffer, which `TaggedPointer`'s tagged-union nature supports and `dyn
/// Trait` doesn't. Only `PointLight` exists today; a second light type adds a
/// variant here and a GPU light-tag dispatch in `shaders/wavefront.wgsl`, not
/// a restructuring.
pub enum Light {
    Point(PointLight),
}

impl Light {
    pub fn phi(&self, lambda: SampledWavelengths) -> SampledSpectrum {
        match self {
            Light::Point(l) => l.phi(lambda),
        }
    }

    pub fn light_type(&self) -> LightType {
        match self {
            Light::Point(l) => l.light_type(),
        }
    }

    pub fn sample_li(
        &self,
        ctx: LightSampleContext,
        u: Point2,
        lambda: SampledWavelengths,
        allow_incomplete_pdf: bool, // Default false
    ) -> Option<LightLiSample> {
        match self {
            Light::Point(l) => l.sample_li(ctx, u, lambda, allow_incomplete_pdf),
        }
    }

    pub fn pdf_li(&self, ctx: LightSampleContext, wi: Vector3, allow_incomplete_pdf: bool) -> f32 {
        match self {
            Light::Point(l) => l.pdf_li(ctx, wi, allow_incomplete_pdf),
        }
    }
}

/// §12.2 — a light that emits uniformly in all directions from a single
/// point, with no surface to sample: `SampleLi`'s direction and distance are
/// fully determined by `ctx`, so its "pdf" is always 1 (a delta distribution)
/// and `PDF_Li` is always 0 (a BSDF-sampled ray can never hit a point with
/// zero measure).
///
/// pbrt stores a `Spectrum I`, sampled against `lambda` inside `SampleLi`/
/// `Phi` (`I->Sample(lambda)`), plus a separate `scale` factor. Per
/// [[dyn_over_generics]], `Spectrum` — not a generic — matches
/// pbrt's `TaggedPointer<Spectrum>` dispatch.
pub struct PointLight {
    pub(crate) render_from_light: Transform,
    pub(crate) intensity: Spectrum,
    pub(crate) scale: f32,
}

impl PointLight {
    pub fn new(render_from_light: Transform, intensity: Spectrum, scale: f32) -> Self {
        Self {
            render_from_light,
            intensity,
            scale,
        }
    }
}

impl PointLight {
    fn phi(&self, lambda: SampledWavelengths) -> SampledSpectrum {
        // Total power radiated over the sphere of directions: 4*Pi steradians.
        self.intensity.sample(&lambda) * (4.0 * PI * self.scale)
    }

    fn light_type(&self) -> LightType {
        LightType::DeltaPosition
    }

    fn sample_li(
        &self,
        ctx: LightSampleContext,
        _u: Point2,
        lambda: SampledWavelengths,
        _allow_incomplete_pdf: bool,
    ) -> Option<LightLiSample> {
        let p = self.render_from_light.apply_point(Point3::ZERO);
        let d = p - ctx.p();
        let dist_sq = d.length_squared();
        if dist_sq == 0.0 {
            return None;
        }
        let wi = d.normalize();
        let l = self.intensity.sample(&lambda) * (self.scale / dist_sq);
        Some(LightLiSample {
            l,
            wi,
            pdf: 1.0,
            p_light: p,
        })
    }

    fn pdf_li(&self, _ctx: LightSampleContext, _wi: Vector3, _allow_incomplete_pdf: bool) -> f32 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};
    use crate::spectrum::ConstantSpectrum;
    use glam::Vec4;

    fn lambda() -> SampledWavelengths {
        SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX)
    }

    fn ctx_at(p: Point3) -> LightSampleContext {
        LightSampleContext::new(p, Normal3::ZERO, Normal3::ZERO)
    }

    #[test]
    fn light_type_is_delta_position() {
        let light = PointLight::new(Transform::IDENTITY, Spectrum::Constant(ConstantSpectrum::new(1.0)), 1.0);
        assert!(matches!(light.light_type(), LightType::DeltaPosition));
        assert!(light.light_type().is_delta_light());
    }

    #[test]
    fn phi_totals_power_over_the_sphere_of_directions() {
        let light = PointLight::new(Transform::IDENTITY, Spectrum::Constant(ConstantSpectrum::new(1.0)), 2.0);
        let phi = light.phi(lambda());
        let expected = SampledSpectrum(Vec4::splat(4.0 * PI * 2.0));
        assert_eq!(phi, expected);
    }

    #[test]
    fn sample_li_points_toward_the_light_with_inverse_square_falloff() {
        let light = PointLight::new(Transform::IDENTITY, Spectrum::Constant(ConstantSpectrum::new(1.0)), 1.0);
        let ctx = ctx_at(Point3::new(0.0, 0.0, 5.0));

        let bs = light
            .sample_li(ctx, Point2::ZERO, lambda(), false)
            .expect("light and reference point are not coincident");

        assert_eq!(bs.wi, Vector3::new(0.0, 0.0, -1.0));
        assert_eq!(bs.pdf, 1.0);
        assert_eq!(bs.p_light, Point3::ZERO);
        assert_eq!(bs.l, SampledSpectrum(Vec4::splat(1.0 / 25.0)));
    }

    #[test]
    fn sample_li_follows_the_light_s_transform() {
        let light = PointLight::new(
            Transform::translate(Vector3::new(3.0, 0.0, 0.0)),
            Spectrum::Constant(ConstantSpectrum::new(1.0)),
            1.0,
        );
        let ctx = ctx_at(Point3::ZERO);

        let bs = light
            .sample_li(ctx, Point2::ZERO, lambda(), false)
            .expect("light and reference point are not coincident");

        assert_eq!(bs.wi, Vector3::new(1.0, 0.0, 0.0));
        assert_eq!(bs.p_light, Point3::new(3.0, 0.0, 0.0));
        assert_eq!(bs.l, SampledSpectrum(Vec4::splat(1.0 / 9.0)));
    }

    #[test]
    fn sample_li_returns_none_when_coincident_with_the_light() {
        let light = PointLight::new(Transform::IDENTITY, Spectrum::Constant(ConstantSpectrum::new(1.0)), 1.0);
        let ctx = ctx_at(Point3::ZERO);

        assert!(light.sample_li(ctx, Point2::ZERO, lambda(), false).is_none());
    }

    #[test]
    fn pdf_li_is_always_zero() {
        let light = PointLight::new(Transform::IDENTITY, Spectrum::Constant(ConstantSpectrum::new(1.0)), 1.0);
        let ctx = ctx_at(Point3::new(0.0, 0.0, 5.0));
        assert_eq!(light.pdf_li(ctx, Vector3::new(0.0, 0.0, -1.0), false), 0.0);
    }
}
