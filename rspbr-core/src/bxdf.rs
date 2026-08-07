//! Ch 9 — Reflection Models (BxDFs).
//!
//! Dispatch pattern: Rust `enum` host-side, integer-tag `switch` in WGSL — see
//! docs/pbrt-chapter-map.md.

use crate::constants::INV_PI;
use crate::geometry::{Frame, Normal3, Point2, Vector3};
use crate::sampling::{
    cosine_hemisphere_pdf, sample_cosine_hemisphere, sample_uniform_hemisphere,
    uniform_hemisphere_pdf,
};
use crate::spectrum::SampledSpectrum;
use bitflags::bitflags;
use std::any::Any;
use std::f32::consts::PI;

bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct BxDFFlags: u8 {
        const Unset = 0;
        const Reflection = 1 << 0;
        const Transmission = 1 << 1;
        const Diffuse = 1 << 2;
        const Glossy = 1 << 3;
        const Specular = 1 << 4;
        const DiffuseReflection = Self::Diffuse.bits() | Self::Reflection.bits();
        const DiffuseTransmission = Self::Diffuse.bits() | Self::Transmission.bits();
        const GlossyReflection = Self::Glossy.bits() | Self::Reflection.bits();
        const GlossyTransmission = Self::Glossy.bits() | Self::Transmission.bits();
        const SpecularReflection = Self::Specular.bits() | Self::Reflection.bits();
        const SpecularTransmission = Self::Specular.bits() | Self::Transmission.bits();
        const All = Self::Diffuse.bits() | Self::Glossy.bits() | Self::Specular.bits()
            | Self::Reflection.bits() | Self::Transmission.bits();
    }
}
impl BxDFFlags {
    fn is_reflective(&self) -> bool {
        self.contains(Self::Reflection)
    }

    fn is_transmissive(&self) -> bool {
        self.contains(Self::Transmission)
    }

    fn is_diffuse(&self) -> bool {
        self.contains(Self::Diffuse)
    }

    fn is_glossy(&self) -> bool {
        self.contains(Self::Glossy)
    }

    fn is_specular(&self) -> bool {
        self.contains(Self::Specular)
    }

    fn is_non_specular(&self) -> bool {
        self.contains(BxDFFlags::Diffuse | BxDFFlags::Glossy)
    }
}

#[derive(Clone, Copy)]
pub enum TransportMode {
    Radiance,
    Importance,
}

pub struct BSDFSample {
    pub f: SampledSpectrum,
    pub wi: Vector3,
    pub pdf: f32,
    pub bxdf_flags: BxDFFlags,
    pub eta: f32,                  // Default 1
    pub pdf_is_proportional: bool, // Default false
}

bitflags! {
    pub struct BxDfReflTransFlags: u8 {
        const Unset = 0;
        const Reflection = 1 << 0;
        const Transmission = 1 << 1;
        const All = Self::Reflection.bits() | Self::Transmission.bits();
    }
}

pub struct BSDF {
    bxdf: Box<dyn BxDF>,
    frame: Frame,
}

impl BSDF {
    pub fn new(ns: Normal3, dpdus: Vector3, bxdf: Box<dyn BxDF>) -> Self {
        Self {
            bxdf,
            frame: Frame::from_xz(dpdus.normalize(), ns.into()),
        }
    }

    /// Builds the shading frame from the normal alone (pbrt's `Frame::FromZ`),
    /// for surfaces that don't carry a tangent (`dpdu`) yet — v0's `Sphere`
    /// doesn't compute one (§6.2.2's parametric u/v equations aren't
    /// implemented). Picks an arbitrary (but valid) tangent basis; revisit
    /// once a shape needs anisotropic reflection, which does depend on a
    /// real `dpdu`.
    pub fn new_from_normal(ns: Normal3, bxdf: Box<dyn BxDF>) -> Self {
        Self {
            bxdf,
            frame: Frame::from_z(ns.into()),
        }
    }

    pub fn flags(&self) -> BxDFFlags {
        self.bxdf.flags()
    }

    fn render_to_local(&self, v: Vector3) -> Vector3 {
        self.frame.to_local(v)
    }

    fn local_to_render(&self, v: Vector3) -> Vector3 {
        self.frame.from_local(v)
    }

    pub fn f(&self, wo_render: Vector3, wi_render: Vector3, mode: TransportMode) -> SampledSpectrum {
        let wi = self.render_to_local(wi_render);
        let wo = self.render_to_local(wo_render);

        if wo.z == 0.0 {
            return SampledSpectrum::BLACK;
        }
        self.bxdf.f(wo, wi, mode)
    }

    /// Same as [`BSDF::f`], but for callers that already know the concrete
    /// `BxDF` type (e.g. wavefront kernels dispatching per-type queues) and
    /// want to skip the vtable call through `dyn BxDF`. Downcasts via `Any`
    /// instead of pbrt's `TaggedPointer::CastOrNullptr` — like pbrt's version,
    /// this trusts the caller to have the type right rather than handling a
    /// mismatch gracefully.
    fn f_specialized<B: BxDF>(
        &self,
        wo_render: Vector3,
        wi_render: Vector3,
        mode: TransportMode,
    ) -> SampledSpectrum {
        let wi = self.render_to_local(wi_render);
        let wo = self.render_to_local(wo_render);

        if wo.z == 0.0 {
            return SampledSpectrum::BLACK;
        }
        let specific_bxdf = (&*self.bxdf as &dyn Any)
            .downcast_ref::<B>()
            .expect("caller must know the actual BxDF type");
        specific_bxdf.f(wo, wi, mode)
    }

    pub fn sample_f(
        &self,
        wo_render: Vector3,
        u: f32,
        u2: Point2,
        mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> Option<BSDFSample> {
        let wo = self.render_to_local(wo_render);
        if wo.z == 0.0 || (self.bxdf.flags().bits() & sample_flags.bits()) == 0 {
            return None;
        }
        let mut bs = self.bxdf.sample_f(wo, u, u2, mode, sample_flags)?;
        if bs.f.is_black() || bs.pdf == 0.0 || bs.wi.z == 0.0 {
            return None;
        }
        bs.wi = self.local_to_render(bs.wi);
        Some(bs)
    }

    pub fn pdf(
        &self,
        wo_render: Vector3,
        wi_render: Vector3,
        mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> f32 {
        let wo = self.render_to_local(wo_render);
        let wi = self.render_to_local(wi_render);
        if wo.z == 0.0 {
            return 0.0;
        }
        self.bxdf.pdf(wo, wi, mode, sample_flags)
    }

    /// Hemispherical-hemispherical reflectance, no `wo` transform needed —
    /// `wo` is sampled internally, in local space, by `bxdf.rho`.
    fn rho(&self, u1: &[Point2], uc: &[f32], u2: &[Point2]) -> SampledSpectrum {
        self.bxdf.rho(u1, uc, u2)
    }
}

/// [§ 9.1.2](https://pbr-book.org/4ed/Reflection_Models/BSDF_Representation#BxDFInterface)
///
/// `: Any` lets [`BSDF::f_specialized`] downcast the erased `Box<dyn BxDF>`
/// back to a concrete type — the Rust equivalent of pbrt's
/// `BxDF::CastOrNullptr`, which relies on `TaggedPointer`'s runtime type tag.
pub trait BxDF: Any {
    fn flags(&self) -> BxDFFlags;
    fn f(&self, wo: Vector3, wi: Vector3, mode: TransportMode) -> SampledSpectrum;
    fn sample_f(
        &self,
        wo: Vector3,
        uc: f32,
        u: Point2,
        mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> Option<BSDFSample>;
    fn pdf(
        &self,
        wo: Vector3,
        wi: Vector3,
        mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> f32;

    /// Hemispherical-hemispherical reflectance: Monte Carlo estimate of the
    /// fraction of light incident from *all* directions that's reflected
    /// back out in *all* directions. `wo` isn't a parameter — each term
    /// samples its own `wo` uniformly over the hemisphere via `u1`. Defined
    /// once here purely in terms of `sample_f` (no stored per-`BxDF` state
    /// needed), matching pbrt's default; specific `BxDF`s may still override
    /// it with a closed form when one exists (e.g. `Diffuse`'s reflectance
    /// is just `R`, no Monte Carlo needed).
    fn rho(&self, u1: &[Point2], uc: &[f32], u2: &[Point2]) -> SampledSpectrum {
        let mut r = SampledSpectrum::BLACK;
        for i in 0..u1.len() {
            let wo = sample_uniform_hemisphere(u1[i]);
            if wo.z == 0.0 {
                continue;
            }
            let pdf_o = uniform_hemisphere_pdf();
            if let Some(bs) = self.sample_f(
                wo,
                uc[i],
                u2[i],
                TransportMode::Radiance,
                BxDfReflTransFlags::All,
            ) {
                if bs.pdf > 0.0 {
                    r += bs.f * (bs.wi.z.abs() * wo.z.abs() / (pdf_o * bs.pdf));
                }
            }
        }
        r / (PI * u1.len() as f32)
    }
}

/// pbrt's `AbsCosTheta` — `w`'s cosine-with-the-normal in local shading
/// space, where `z` *is* the normal.
fn abs_cos_theta(w: Vector3) -> f32 {
    w.0.z.abs()
}

pub struct DiffuseBxDF {
    reflectance: SampledSpectrum,
}

impl DiffuseBxDF {
    pub fn new(reflectance: SampledSpectrum) -> Self {
        Self { reflectance }
    }
}

impl BxDF for DiffuseBxDF {
    fn flags(&self) -> BxDFFlags {
        if !self.reflectance.is_black() { BxDFFlags::DiffuseReflection } else { BxDFFlags::Unset }
    }

    fn f(&self, wo: Vector3, wi: Vector3, mode: TransportMode) -> SampledSpectrum {
        if !wo.same_hemisphere(wi) {
            return SampledSpectrum::BLACK;
        }
        self.reflectance * INV_PI
    }

    fn sample_f(
        &self,
        wo: Vector3,
        _uc: f32,
        u: Point2,
        _mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> Option<BSDFSample> {
        if !sample_flags.contains(BxDfReflTransFlags::Reflection) {
            return None;
        }
        let mut wi = sample_cosine_hemisphere(u);
        if wo.z < 0.0 {
            wi.z *= -1.0;
        }
        let pdf = cosine_hemisphere_pdf(abs_cos_theta(wi));

        Some(BSDFSample {
            f: self.reflectance * INV_PI,
            wi,
            pdf,
            bxdf_flags: BxDFFlags::DiffuseReflection,
            eta: 1.0,
            pdf_is_proportional: false,
        })
    }

    fn pdf(
        &self,
        wo: Vector3,
        wi: Vector3,
        _mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> f32 {
        if !sample_flags.contains(BxDfReflTransFlags::Reflection) || !wo.same_hemisphere(wi) {
            return 0.0;
        }
        cosine_hemisphere_pdf(abs_cos_theta(wi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    fn gray() -> SampledSpectrum {
        SampledSpectrum(Vec4::splat(0.8))
    }

    #[test]
    fn flags_depend_on_reflectance() {
        let black = DiffuseBxDF {
            reflectance: SampledSpectrum::BLACK,
        };
        assert_eq!(black.flags(), BxDFFlags::Unset);

        let non_black = DiffuseBxDF { reflectance: gray() };
        assert_eq!(non_black.flags(), BxDFFlags::DiffuseReflection);
    }

    #[test]
    fn f_is_lambertian_within_one_hemisphere() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let wi = Vector3::new(0.3, 0.4, 0.866);

        assert_eq!(bxdf.f(wo, wi, TransportMode::Radiance), gray() * INV_PI);
    }

    #[test]
    fn f_is_black_across_hemispheres() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let wi = Vector3::new(0.3, 0.4, -0.866);

        assert!(bxdf.f(wo, wi, TransportMode::Radiance).is_black());
    }

    #[test]
    fn sample_f_rejects_non_reflective_flags() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);

        let bs = bxdf.sample_f(
            wo,
            0.5,
            Point2::new(0.3, 0.7),
            TransportMode::Radiance,
            BxDfReflTransFlags::Transmission,
        );
        assert!(bs.is_none());
    }

    #[test]
    fn sample_f_keeps_wi_in_wo_hemisphere() {
        let bxdf = DiffuseBxDF { reflectance: gray() };

        for wo_z in [1.0_f32, -1.0] {
            let wo = Vector3::new(0.0, 0.0, wo_z);
            let bs = bxdf
                .sample_f(
                    wo,
                    0.5,
                    Point2::new(0.3, 0.7),
                    TransportMode::Radiance,
                    BxDfReflTransFlags::All,
                )
                .expect("cosine-hemisphere sampling should always succeed here");

            assert!(wo.same_hemisphere(bs.wi));
            assert_eq!(bs.f, gray() * INV_PI);
            assert_eq!(bs.bxdf_flags, BxDFFlags::DiffuseReflection);
            assert_eq!(bs.eta, 1.0);
            assert!(!bs.pdf_is_proportional);
        }
    }

    #[test]
    fn sample_f_pdf_matches_pdf_method() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let bs = bxdf
            .sample_f(
                wo,
                0.5,
                Point2::new(0.3, 0.7),
                TransportMode::Radiance,
                BxDfReflTransFlags::All,
            )
            .unwrap();

        let pdf = bxdf.pdf(wo, bs.wi, TransportMode::Radiance, BxDfReflTransFlags::All);
        assert_eq!(pdf, bs.pdf);
    }

    #[test]
    fn pdf_is_zero_across_hemispheres() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let wi = Vector3::new(0.0, 0.0, -1.0);

        assert_eq!(bxdf.pdf(wo, wi, TransportMode::Radiance, BxDfReflTransFlags::All), 0.0);
    }

    #[test]
    fn pdf_is_zero_without_reflection_flag() {
        let bxdf = DiffuseBxDF { reflectance: gray() };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let wi = Vector3::new(0.0, 0.0, 1.0);

        assert_eq!(
            bxdf.pdf(wo, wi, TransportMode::Radiance, BxDfReflTransFlags::Transmission),
            0.0
        );
    }
}
