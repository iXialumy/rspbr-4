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
use glam::Vec4;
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

    fn f(&self, wo: Vector3, wi: Vector3, _mode: TransportMode) -> SampledSpectrum {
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

/// pbrt's `FrDielectric` (§9.3): Fresnel reflectance at a real-IOR interface.
/// Flips to `1/eta` when `cos_theta_i < 0` (leaving the medium rather than
/// entering it). Returns 1 (full reflection) past the total-internal-reflection angle.
fn fr_dielectric(cos_theta_i: f32, eta: f32) -> f32 {
    let mut cos_theta_i = cos_theta_i.clamp(-1.0, 1.0);
    let mut eta = eta;
    if cos_theta_i < 0.0 {
        eta = 1.0 / eta;
        cos_theta_i = -cos_theta_i;
    }
    let sin2_theta_i = 1.0 - cos_theta_i * cos_theta_i;
    let sin2_theta_t = sin2_theta_i / (eta * eta);
    if sin2_theta_t >= 1.0 {
        return 1.0;
    }
    let cos_theta_t = (1.0 - sin2_theta_t).max(0.0).sqrt();
    let r_parl = (eta * cos_theta_i - cos_theta_t) / (eta * cos_theta_i + cos_theta_t);
    let r_perp = (cos_theta_i - eta * cos_theta_t) / (cos_theta_i + eta * cos_theta_t);
    (r_parl * r_parl + r_perp * r_perp) / 2.0
}

/// pbrt's `Refract`: refracts `wi` through an interface with normal `n` and
/// IOR ratio `eta` (transmitted-side / incident-side). `None` on total
/// internal reflection. Returns the refracted direction plus the (possibly
/// flipped) relative IOR used, needed to scale radiance across the boundary.
fn refract(wi: Vector3, mut n: Vector3, mut eta: f32) -> Option<(Vector3, f32)> {
    let mut cos_theta_i = n.0.dot(wi.0);
    if cos_theta_i < 0.0 {
        eta = 1.0 / eta;
        cos_theta_i = -cos_theta_i;
        n = Vector3(-n.0);
    }
    let sin2_theta_i = (1.0 - cos_theta_i * cos_theta_i).max(0.0);
    let sin2_theta_t = sin2_theta_i / (eta * eta);
    if sin2_theta_t >= 1.0 {
        return None;
    }
    let cos_theta_t = (1.0 - sin2_theta_t).sqrt();
    let wt = -wi.0 / eta + (cos_theta_i / eta - cos_theta_t) * n.0;
    Some((Vector3(wt), eta))
}

/// Minimal complex arithmetic for `fr_complex1` — not worth a public `Complex`
/// type for one use site.
type Cplx = (f32, f32);

fn cx_add(a: Cplx, b: Cplx) -> Cplx {
    (a.0 + b.0, a.1 + b.1)
}
fn cx_sub(a: Cplx, b: Cplx) -> Cplx {
    (a.0 - b.0, a.1 - b.1)
}
fn cx_mul(a: Cplx, b: Cplx) -> Cplx {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}
fn cx_div(a: Cplx, b: Cplx) -> Cplx {
    let denom = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / denom, (a.1 * b.0 - a.0 * b.1) / denom)
}
fn cx_norm(a: Cplx) -> f32 {
    a.0 * a.0 + a.1 * a.1
}
fn cx_sqrt(a: Cplx) -> Cplx {
    let r = (a.0 * a.0 + a.1 * a.1).sqrt();
    let re = ((r + a.0) * 0.5).max(0.0).sqrt();
    let im = ((r - a.0) * 0.5).max(0.0).sqrt();
    (re, if a.1 < 0.0 { -im } else { im })
}

/// pbrt's `FrComplex` (§9.4): Fresnel reflectance at a conductor interface,
/// where the IOR `eta - i*k` is complex — `k` (the extinction coefficient) is
/// what makes metals reflective at all angles instead of just grazing ones,
/// and its wavelength dependence is what tints the reflection (e.g. copper's
/// red-shifted `k`).
fn fr_complex1(cos_theta_i: f32, eta: f32, k: f32) -> f32 {
    let cos_theta_i = cos_theta_i.clamp(0.0, 1.0);
    let sin2_theta_i = 1.0 - cos_theta_i * cos_theta_i;
    let eta_c: Cplx = (eta, k);
    let sin2_theta_t = cx_div((sin2_theta_i, 0.0), cx_mul(eta_c, eta_c));
    let cos_theta_t = cx_sqrt(cx_sub((1.0, 0.0), sin2_theta_t));

    let cos_i_c: Cplx = (cos_theta_i, 0.0);
    let r_parl = cx_div(cx_sub(cx_mul(eta_c, cos_i_c), cos_theta_t), cx_add(cx_mul(eta_c, cos_i_c), cos_theta_t));
    let r_perp = cx_div(cx_sub(cos_i_c, cx_mul(eta_c, cos_theta_t)), cx_add(cos_i_c, cx_mul(eta_c, cos_theta_t)));
    (cx_norm(r_parl) + cx_norm(r_perp)) * 0.5
}

fn fr_complex(cos_theta_i: f32, eta: SampledSpectrum, k: SampledSpectrum) -> SampledSpectrum {
    SampledSpectrum(Vec4::new(
        fr_complex1(cos_theta_i, eta.0.x, k.0.x),
        fr_complex1(cos_theta_i, eta.0.y, k.0.y),
        fr_complex1(cos_theta_i, eta.0.z, k.0.z),
        fr_complex1(cos_theta_i, eta.0.w, k.0.w),
    ))
}

/// pbrt §9.6 — Conductor BRDF, narrowed to the perfectly smooth case (no
/// `TrowbridgeReitzDistribution` roughness yet — a mirror, not brushed metal).
/// Its tint comes entirely from `eta`/`k`'s wavelength dependence via
/// `fr_complex`, not a stored reflectance color.
pub struct ConductorBxDF {
    eta: SampledSpectrum,
    k: SampledSpectrum,
}

impl ConductorBxDF {
    pub fn new(eta: SampledSpectrum, k: SampledSpectrum) -> Self {
        Self { eta, k }
    }
}

impl BxDF for ConductorBxDF {
    fn flags(&self) -> BxDFFlags {
        BxDFFlags::SpecularReflection
    }

    /// Specular: all reflectance is concentrated at the one mirror direction
    /// `sample_f` picks, so `f` (evaluated at an arbitrary `wi`) is always 0.
    fn f(&self, _wo: Vector3, _wi: Vector3, _mode: TransportMode) -> SampledSpectrum {
        SampledSpectrum::BLACK
    }

    fn sample_f(
        &self,
        wo: Vector3,
        _uc: f32,
        _u: Point2,
        _mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> Option<BSDFSample> {
        if !sample_flags.contains(BxDfReflTransFlags::Reflection) {
            return None;
        }
        let wi = Vector3::new(-wo.0.x, -wo.0.y, wo.0.z);
        let fr = fr_complex(abs_cos_theta(wi), self.eta, self.k);
        Some(BSDFSample {
            f: fr * (1.0 / abs_cos_theta(wi)),
            wi,
            pdf: 1.0,
            bxdf_flags: BxDFFlags::SpecularReflection,
            eta: 1.0,
            pdf_is_proportional: false,
        })
    }

    fn pdf(&self, _wo: Vector3, _wi: Vector3, _mode: TransportMode, _sample_flags: BxDfReflTransFlags) -> f32 {
        0.0
    }
}

/// pbrt §9.5 — Dielectric BSDF, narrowed to the perfectly smooth case (clear
/// glass, no `TrowbridgeReitzDistribution` roughness — frosted glass would
/// need that). Stochastically chooses reflection vs. transmission per sample,
/// weighted by `fr_dielectric`; on the transmission branch, `sample_f` scales
/// `f` by `1/etap²` in radiance-transport mode (§9.5.2's non-symmetric
/// scaling for solid-angle compression across the boundary), so the
/// integrator needs no separate eta-tracking to get that right.
///
/// v0 skips pbrt's `eta == 1` "no-op interface" case entirely — a
/// `DielectricMaterial` always has a real IOR (glass, water, ...), so it's
/// never reachable through this crate's material system.
pub struct DielectricBxDF {
    eta: f32,
}

impl DielectricBxDF {
    pub fn new(eta: f32) -> Self {
        Self { eta }
    }
}

impl BxDF for DielectricBxDF {
    fn flags(&self) -> BxDFFlags {
        BxDFFlags::Reflection | BxDFFlags::Transmission | BxDFFlags::Specular
    }

    fn f(&self, _wo: Vector3, _wi: Vector3, _mode: TransportMode) -> SampledSpectrum {
        SampledSpectrum::BLACK
    }

    fn sample_f(
        &self,
        wo: Vector3,
        uc: f32,
        _u: Point2,
        mode: TransportMode,
        sample_flags: BxDfReflTransFlags,
    ) -> Option<BSDFSample> {
        let r = fr_dielectric(wo.0.z, self.eta);
        let t = 1.0 - r;
        let pr = if sample_flags.contains(BxDfReflTransFlags::Reflection) { r } else { 0.0 };
        let pt = if sample_flags.contains(BxDfReflTransFlags::Transmission) { t } else { 0.0 };
        if pr == 0.0 && pt == 0.0 {
            return None;
        }

        if uc < pr / (pr + pt) {
            let wi = Vector3::new(-wo.0.x, -wo.0.y, wo.0.z);
            let fr = r / abs_cos_theta(wi);
            Some(BSDFSample {
                f: SampledSpectrum(Vec4::splat(fr)),
                wi,
                pdf: pr / (pr + pt),
                bxdf_flags: BxDFFlags::SpecularReflection,
                eta: 1.0,
                pdf_is_proportional: false,
            })
        } else {
            let (wi, etap) = refract(wo, Vector3::new(0.0, 0.0, 1.0), self.eta)?;
            let mut ft = t / abs_cos_theta(wi);
            if matches!(mode, TransportMode::Radiance) {
                ft /= etap * etap;
            }
            Some(BSDFSample {
                f: SampledSpectrum(Vec4::splat(ft)),
                wi,
                pdf: pt / (pr + pt),
                bxdf_flags: BxDFFlags::SpecularTransmission,
                eta: etap,
                pdf_is_proportional: false,
            })
        }
    }

    fn pdf(&self, _wo: Vector3, _wi: Vector3, _mode: TransportMode, _sample_flags: BxDfReflTransFlags) -> f32 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn fr_dielectric_matches_normal_incidence_formula() {
        // At normal incidence, Fresnel reflectance reduces to ((eta-1)/(eta+1))^2.
        let eta: f32 = 1.5;
        let expected = ((eta - 1.0) / (eta + 1.0)).powi(2);
        assert!((fr_dielectric(1.0, eta) - expected).abs() < 1e-5);
    }

    #[test]
    fn fr_dielectric_is_total_past_critical_angle() {
        // Going from glass (eta=1.5) back out to air: critical angle is
        // asin(1/1.5) ~= 41.8deg, so cos_theta_i = 0.5 (~60deg) is well past it.
        assert_eq!(fr_dielectric(0.5, 1.0 / 1.5), 1.0);
    }

    #[test]
    fn conductor_sample_f_reflects_about_the_normal() {
        let bxdf = ConductorBxDF {
            eta: SampledSpectrum(Vec4::splat(0.2)),
            k: SampledSpectrum(Vec4::splat(3.0)),
        };
        let wo = Vector3::new(0.3, 0.4, 0.866);
        let bs = bxdf
            .sample_f(wo, 0.5, Point2::new(0.5, 0.5), TransportMode::Radiance, BxDfReflTransFlags::All)
            .expect("conductor sampling is deterministic, should always succeed");

        assert_eq!(bs.wi, Vector3::new(-wo.0.x, -wo.0.y, wo.0.z));
        assert_eq!(bs.pdf, 1.0);
        assert_eq!(bs.bxdf_flags, BxDFFlags::SpecularReflection);
        assert!(!bs.f.is_black());
    }

    #[test]
    fn conductor_f_is_black_specular_has_no_spread() {
        let bxdf = ConductorBxDF {
            eta: SampledSpectrum(Vec4::splat(0.2)),
            k: SampledSpectrum(Vec4::splat(3.0)),
        };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        assert!(bxdf.f(wo, wo, TransportMode::Radiance).is_black());
    }

    #[test]
    fn dielectric_sample_f_at_normal_incidence_transmits_mostly() {
        // Low Fresnel reflectance at normal incidence (~4% for eta=1.5), so
        // sampling with uc near 1 should overwhelmingly pick transmission.
        let bxdf = DielectricBxDF { eta: 1.5 };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let bs = bxdf
            .sample_f(wo, 0.99, Point2::new(0.5, 0.5), TransportMode::Radiance, BxDfReflTransFlags::All)
            .expect("normal-incidence transmission should never hit TIR");

        assert_eq!(bs.bxdf_flags, BxDFFlags::SpecularTransmission);
        // Straight-through transmission at normal incidence: wi stays along -z.
        assert!((bs.wi.0 - glam::Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5);
        assert!(!bs.f.is_black());
    }

    #[test]
    fn dielectric_sample_f_forces_reflection_past_critical_angle() {
        // Inside glass (eta=1/1.5, i.e. exiting into air) beyond the critical
        // angle: transmission must be unreachable, only reflection remains.
        let bxdf = DielectricBxDF { eta: 1.0 / 1.5 };
        let wo = Vector3::new(0.866, 0.0, 0.5); // ~60deg from normal
        let bs = bxdf
            .sample_f(wo, 0.01, Point2::new(0.5, 0.5), TransportMode::Radiance, BxDfReflTransFlags::All)
            .expect("total internal reflection still yields a reflection sample");

        assert_eq!(bs.bxdf_flags, BxDFFlags::SpecularReflection);
        assert_eq!(bs.wi, Vector3::new(-wo.0.x, -wo.0.y, wo.0.z));
    }

    #[test]
    fn dielectric_sample_f_rejects_when_both_flags_disabled() {
        let bxdf = DielectricBxDF { eta: 1.5 };
        let wo = Vector3::new(0.0, 0.0, 1.0);
        let bs = bxdf.sample_f(wo, 0.5, Point2::new(0.5, 0.5), TransportMode::Radiance, BxDfReflTransFlags::Unset);
        assert!(bs.is_none());
    }
}
