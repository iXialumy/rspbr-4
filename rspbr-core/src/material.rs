//! Ch 10 — Materials (the material half; textures live in `texture.rs`, §10.1–10.4,
//! and are deferred entirely — see below).
//!
//! pbrt's real `Material::GetBxDF` is a template over `TextureEvaluator`
//! (`BasicTextureEvaluator`/`UniversalTextureEvaluator`), letting wavefront
//! kernels choose a fast-but-incomplete texture evaluator vs. a slow-but-complete
//! one per queue. That split only matters once a texture system exists; v0 has
//! none (§10.1–10.4 cut as a whole missing subsystem, same as area lights before
//! `PointLight`), so `get_bxdf` takes no evaluator parameter at all.
//!
//! Also cut, same "whole missing subsystem" reasoning: normal/bump mapping
//! (`Material::GetNormalMap`/`GetDisplacement`), `BSSRDF` (subsurface
//! scattering), and `MixMaterial` (stochastic blend of two materials). None of
//! those are a narrowing of `Material::GetBxDF` itself — they're separate
//! methods/materials this crate doesn't have yet.

use crate::bxdf::{BxDF, ConductorBxDF, DielectricBxDF, DiffuseBxDF};
use crate::geometry::{Normal3, Point3};
use crate::shapes::SurfaceInteraction;
use crate::spectrum::{SampledWavelengths, Spectrum};

/// pbrt's `MaterialEvalContext` narrowed to what `SurfaceInteraction` actually
/// carries today. Real pbrt also has `wo`, `dpdus`, and `uv` — needed for
/// texture lookups and anisotropic frames, neither of which v0 has (see the
/// module doc comment, and [`crate::bxdf::BSDF::new_from_normal`]).
pub struct MaterialEvalContext {
    pub p: Point3,
    pub n: Normal3,
    pub ns: Normal3,
}

impl From<&SurfaceInteraction> for MaterialEvalContext {
    fn from(si: &SurfaceInteraction) -> Self {
        Self {
            p: si.p,
            n: si.n,
            ns: si.n,
        }
    }
}

/// pbrt §10.5 — Material Interface, narrowed to its one essential method for
/// v0: turning a hit point into a local reflectance model. `lambda` is `&`
/// (not `&mut`) since no v0 material simulates wavelength-dependent effects
/// that would need to call `lambda.terminate_secondary()` — unlike
/// `Camera::generate_ray`, which keeps that door open for a future dispersive
/// lens model.
///
/// `enum`, not `dyn Trait`: same reasoning as `shapes::Shape` — `gpu_accel.rs`
/// needs to read a primitive's concrete material data back out to build its
/// GPU metadata buffer, which `TaggedPointer`'s tagged-union nature supports
/// and `dyn Trait` doesn't. See that module's doc comment.
#[derive(Clone)]
pub enum Material {
    Diffuse(DiffuseMaterial),
    Conductor(ConductorMaterial),
    Dielectric(DielectricMaterial),
}

impl Material {
    /// pbrt's `GetBxDF` — evaluates this material's textures (v0: none, just a
    /// stored constant) at `ctx` and returns the resulting local reflectance
    /// model.
    pub fn get_bxdf(&self, ctx: &MaterialEvalContext, lambda: &SampledWavelengths) -> Box<dyn BxDF> {
        match self {
            Material::Diffuse(m) => m.get_bxdf(ctx, lambda),
            Material::Conductor(m) => m.get_bxdf(lambda),
            Material::Dielectric(m) => m.get_bxdf(),
        }
    }
}

/// pbrt §10.5.3 — Diffuse Material, narrowed to a constant reflectance: real
/// pbrt's `DiffuseMaterial` holds a `SpectrumTexture reflectance`, sampled per
/// hit point; v0 has no texture system (module doc comment), so this is
/// always the same `Spectrum` everywhere on the surface.
#[derive(Clone)]
pub struct DiffuseMaterial {
    pub reflectance: Spectrum,
}

impl DiffuseMaterial {
    pub fn new(reflectance: Spectrum) -> Self {
        Self { reflectance }
    }
}

impl DiffuseMaterial {
    fn get_bxdf(&self, _ctx: &MaterialEvalContext, lambda: &SampledWavelengths) -> Box<dyn BxDF> {
        Box::new(DiffuseBxDF::new(self.reflectance.sample(lambda)))
    }
}

/// pbrt §10.5.4 — Conductor Material, narrowed to `ConductorBxDF`'s smooth-only
/// scope (no roughness texture). `eta`/`k` are the metal's complex IOR, same
/// as pbrt's `metal-*-eta`/`metal-*-k` spectra.
#[derive(Clone)]
pub struct ConductorMaterial {
    pub eta: Spectrum,
    pub k: Spectrum,
}

impl ConductorMaterial {
    pub fn new(eta: Spectrum, k: Spectrum) -> Self {
        Self { eta, k }
    }

    fn get_bxdf(&self, lambda: &SampledWavelengths) -> Box<dyn BxDF> {
        Box::new(ConductorBxDF::new(self.eta.sample(lambda), self.k.sample(lambda)))
    }
}

/// pbrt §10.5.5 — Dielectric Material, narrowed to `DielectricBxDF`'s
/// smooth-only scope. `eta` is a plain `f32`, not a `Spectrum`: v0 has no
/// dispersive (wavelength-dependent) glass, matching `PerspectiveCamera`'s
/// non-dispersive lens narrowing.
#[derive(Clone, Copy)]
pub struct DielectricMaterial {
    pub eta: f32,
}

impl DielectricMaterial {
    pub fn new(eta: f32) -> Self {
        Self { eta }
    }

    fn get_bxdf(&self) -> Box<dyn BxDF> {
        Box::new(DielectricBxDF::new(self.eta))
    }
}
