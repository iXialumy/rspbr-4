//! Ch 4 — Radiometry, Spectra, and Color.
//!
//! pbrt's `SampledSpectrum` (4 hero-wavelength samples) maps directly to `vec4<f32>`
//! on the GPU side; we mirror that host-side rather than introducing a generic
//! N-sample type.

use std::ops::Index;
use glam::{Vec3, Vec4};

/// A tristimulus color, in some RGB working space. See `PixelSensor::to_sensor_rgb`
/// (§5.4.2) for how a spectral sample becomes one of these.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RGB(pub Vec3);

impl Index<usize> for RGB {
    type Output = f32;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledSpectrum(pub Vec4);

impl SampledSpectrum {
    pub const BLACK: Self = Self(Vec4::ZERO);
    pub const ONE: Self = Self(Vec4::ONE);

    pub fn is_black(&self) -> bool {
        self.0 == Vec4::ZERO
    }
}

impl std::ops::Add for SampledSpectrum {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

impl std::ops::AddAssign for SampledSpectrum {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}

/// Component-wise product — pbrt's `SampledSpectrum::operator*(SampledSpectrum)`.
impl std::ops::Mul for SampledSpectrum {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self(self.0 * rhs.0)
    }
}

impl std::ops::Mul<f32> for SampledSpectrum {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self {
        Self(self.0 * rhs)
    }
}

impl std::ops::Div<f32> for SampledSpectrum {
    type Output = Self;

    fn div(self, rhs: f32) -> Self {
        Self(self.0 / rhs)
    }
}

/// §4.5 — Representing Spectral Distributions: a hero-wavelength sample set.
///
/// pbrt's `SampledWavelengths` holds `NSpectrumSamples` (= 4, matching
/// `SampledSpectrum`) wavelength values plus their sampling PDFs, and tracks whether
/// the "secondary" wavelengths (indices 1..3) have been collapsed onto the hero
/// wavelength (index 0) — needed by camera models that simulate chromatic dispersion,
/// which is why `Camera::generate_ray` takes `&mut SampledWavelengths` (see §5.1).
///
/// v0 scope: `sample_uniform`, `pdf`, `terminate_secondary`/`secondary_terminated`.
/// `sample_visible` (importance-sampled against the human visual-response
/// curve) is deferred — same "deepen later" relationship as
/// `IndependentSampler` vs. `StratifiedSampler`.
#[derive(Clone, Copy)]
pub struct SampledWavelengths {
    pub lambda: [f32; 4],
    pub pdf: [f32; 4],
}

impl SampledWavelengths {
    /// §4.5.1 — one uniform sample `u`, stratified into 4 equally-spaced
    /// wavelengths across `[lambda_min, lambda_max]` (wrapping around if an
    /// offset overflows the range), rather than 4 independent draws — better
    /// stratification for one random number spent.
    pub fn sample_uniform(u: f32, lambda_min: f32, lambda_max: f32) -> Self {
        let mut lambda = [0.0; 4];
        lambda[0] = lambda_min + u * (lambda_max - lambda_min);

        let delta = (lambda_max - lambda_min) / 4.0;
        for i in 1..4 {
            lambda[i] = lambda[i - 1] + delta;
            if lambda[i] > lambda_max {
                lambda[i] = lambda_min + (lambda[i] - lambda_max);
            }
        }

        let pdf = [1.0 / (lambda_max - lambda_min); 4];
        Self { lambda, pdf }
    }

    pub fn pdf(&self) -> SampledSpectrum {
        SampledSpectrum(Vec4::from_array(self.pdf))
    }

    /// Collapses the secondary wavelengths (indices 1..3) onto the hero
    /// wavelength (index 0) by zeroing their pdf — used by camera models that
    /// simulate chromatic dispersion, once a dispersive ray has committed to a
    /// single wavelength. No-op if already terminated.
    pub fn terminate_secondary(&mut self) {
        if self.secondary_terminated() {
            return;
        }
        for p in &mut self.pdf[1..] {
            *p = 0.0;
        }
        self.pdf[0] /= 4.0;
    }

    pub fn secondary_terminated(&self) -> bool {
        self.pdf[1..].iter().all(|&p| p == 0.0)
    }
}

/// §4.5.4 — a continuous spectral distribution function. pbrt dispatches over
/// several concrete types via `TaggedPointer`; per [[dyn_over_generics]] this
/// becomes a Rust `dyn Trait`, not a generic parameter, so any type storing a
/// `Spectrum` (e.g. `PointLight::intensity`) can hold whichever concrete
/// implementation without itself becoming generic.
///
/// v0 scope: this trait plus `ConstantSpectrum` only. `DenselySampledSpectrum`/
/// `PiecewiseLinearSpectrum`/`BlackbodySpectrum` slot in later as more `impl`s
/// behind this same trait — no interface change needed. The RGB-to-spectrum
/// types (`RGBAlbedoSpectrum` et al.) depend on a large precomputed
/// Jakob–Hanika coefficient table this repo doesn't have; deferred as a
/// genuinely separate, data-dependent subsystem.
pub trait Spectrum {
    /// pbrt's `Float operator()(Float lambda) const` — evaluate at one
    /// wavelength (nm).
    fn eval(&self, lambda: f32) -> f32;

    fn max_value(&self) -> f32;

    /// Evaluate at all 4 hero wavelengths. Default impl calls `eval` per
    /// wavelength; concrete types are free to override with something
    /// cheaper (e.g. a single table lookup covering all 4 at once).
    fn sample(&self, lambda: &SampledWavelengths) -> SampledSpectrum {
        SampledSpectrum(Vec4::new(
            self.eval(lambda.lambda[0]),
            self.eval(lambda.lambda[1]),
            self.eval(lambda.lambda[2]),
            self.eval(lambda.lambda[3]),
        ))
    }
}

/// §4.5.2 — the same value at every wavelength.
pub struct ConstantSpectrum {
    pub c: f32,
}

impl ConstantSpectrum {
    pub fn new(c: f32) -> Self {
        Self { c }
    }
}

impl Spectrum for ConstantSpectrum {
    fn eval(&self, _lambda: f32) -> f32 {
        self.c
    }

    fn max_value(&self) -> f32 {
        self.c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};

    #[test]
    fn sample_uniform_hero_wavelength_matches_lerp() {
        let swl = SampledWavelengths::sample_uniform(0.25, LAMBDA_MIN, LAMBDA_MAX);
        let expected = LAMBDA_MIN + 0.25 * (LAMBDA_MAX - LAMBDA_MIN);
        assert!((swl.lambda[0] - expected).abs() < 1e-4);
    }

    #[test]
    fn sample_uniform_is_equally_spaced_within_range() {
        let swl = SampledWavelengths::sample_uniform(0.1, LAMBDA_MIN, LAMBDA_MAX);
        let delta = (LAMBDA_MAX - LAMBDA_MIN) / 4.0;
        for i in 1..4 {
            let diff = swl.lambda[i] - swl.lambda[i - 1];
            // Either the plain spacing, or wrapped around the range once.
            assert!(
                (diff - delta).abs() < 1e-4 || (diff + (LAMBDA_MAX - LAMBDA_MIN) - delta).abs() < 1e-4,
                "unexpected spacing between lambda[{}] and lambda[{}]: {diff}",
                i - 1,
                i
            );
        }
    }

    #[test]
    fn sample_uniform_wraps_around_range() {
        // u close to 1 pushes lambda[0] near lambda_max, forcing later
        // samples to wrap back around to lambda_min.
        let swl = SampledWavelengths::sample_uniform(0.9, LAMBDA_MIN, LAMBDA_MAX);
        for &l in &swl.lambda {
            assert!((LAMBDA_MIN..=LAMBDA_MAX).contains(&l), "{l} out of range");
        }
    }

    #[test]
    fn sample_uniform_pdf_is_reciprocal_of_range() {
        let swl = SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX);
        let expected = 1.0 / (LAMBDA_MAX - LAMBDA_MIN);
        for &p in &swl.pdf {
            assert!((p - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn pdf_method_matches_pdf_field() {
        let swl = SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX);
        assert_eq!(swl.pdf(), SampledSpectrum(Vec4::from_array(swl.pdf)));
    }

    #[test]
    fn terminate_secondary_zeroes_secondary_pdfs_and_scales_hero() {
        let mut swl = SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX);
        let hero_pdf_before = swl.pdf[0];
        assert!(!swl.secondary_terminated());

        swl.terminate_secondary();

        assert!(swl.secondary_terminated());
        assert_eq!(swl.pdf[1], 0.0);
        assert_eq!(swl.pdf[2], 0.0);
        assert_eq!(swl.pdf[3], 0.0);
        assert!((swl.pdf[0] - hero_pdf_before / 4.0).abs() < 1e-6);
    }

    #[test]
    fn terminate_secondary_is_idempotent() {
        let mut swl = SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX);
        swl.terminate_secondary();
        let after_first = swl.pdf;
        swl.terminate_secondary();
        assert_eq!(swl.pdf, after_first);
    }

    #[test]
    fn constant_spectrum_evaluates_to_same_value_everywhere() {
        let spectrum = ConstantSpectrum::new(0.75);
        assert_eq!(spectrum.eval(400.0), 0.75);
        assert_eq!(spectrum.eval(700.0), 0.75);
        assert_eq!(spectrum.max_value(), 0.75);
    }

    #[test]
    fn constant_spectrum_sample_fills_all_four_wavelengths() {
        let spectrum = ConstantSpectrum::new(0.5);
        let swl = SampledWavelengths::sample_uniform(0.3, LAMBDA_MIN, LAMBDA_MAX);
        assert_eq!(spectrum.sample(&swl), SampledSpectrum(Vec4::splat(0.5)));
    }
}
