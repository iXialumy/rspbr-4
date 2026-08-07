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

    /// Mean of the 4 hero-wavelength components — pbrt's `Average()`, used by
    /// `PixelSensor::to_sensor_rgb` to collapse a per-wavelength response
    /// times radiance product into a single Monte Carlo estimate.
    pub fn average(&self) -> f32 {
        (self.0.x + self.0.y + self.0.z + self.0.w) * 0.25
    }

    /// pbrt's `SafeDiv` — component-wise division that returns 0 wherever
    /// the divisor is 0, instead of propagating NaN/Inf. Needed because
    /// dividing by `SampledWavelengths::pdf()` is legitimate even after
    /// `terminate_secondary` has zeroed some of its components.
    pub fn safe_div(self, rhs: Self) -> Self {
        fn f(a: f32, b: f32) -> f32 {
            if b != 0.0 { a / b } else { 0.0 }
        }
        Self(Vec4::new(
            f(self.0.x, rhs.0.x),
            f(self.0.y, rhs.0.y),
            f(self.0.z, rhs.0.z),
            f(self.0.w, rhs.0.w),
        ))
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
/// several concrete types via `TaggedPointer` — a tagged union, not a vtable
/// (see [[dyn_over_generics]]'s 2026-08-07 refinement) — so this is a Rust
/// `enum` dispatching via `match`, not `dyn Trait`: real pbrt's `Spectrum` is
/// itself a small, closed `TaggedPointer` set (`Constant`/`DenselySampled`/
/// `PiecewiseLinear`/`Blackbody`/three `RGB*` spectra), the same shape
/// `Shape`/`Material` already moved to for the identical reason (`gpu_accel.rs`
/// needs to read concrete spectrum data — e.g. `ConstantSpectrum::c` — back out).
///
/// v0 scope: `Constant` and `PiecewiseLinear` variants only.
/// `DenselySampledSpectrum`/`BlackbodySpectrum` slot in as new variants later —
/// no interface change needed, same as adding a match arm always is. The
/// RGB-to-spectrum types (`RGBAlbedoSpectrum` et al.) depend on a large
/// precomputed Jakob–Hanika coefficient table this repo doesn't have;
/// deferred as a genuinely separate, data-dependent subsystem.
#[derive(Clone)]
pub enum Spectrum {
    Constant(ConstantSpectrum),
    PiecewiseLinear(PiecewiseLinearSpectrum),
}

impl Spectrum {
    /// pbrt's `Float operator()(Float lambda) const` — evaluate at one
    /// wavelength (nm).
    pub fn eval(&self, lambda: f32) -> f32 {
        match self {
            Spectrum::Constant(s) => s.eval(lambda),
            Spectrum::PiecewiseLinear(s) => s.eval(lambda),
        }
    }

    pub fn max_value(&self) -> f32 {
        match self {
            Spectrum::Constant(s) => s.max_value(),
            Spectrum::PiecewiseLinear(s) => s.max_value(),
        }
    }

    /// Evaluate at all 4 hero wavelengths — pbrt's default `Sample`, calling
    /// `eval` once per wavelength. No variant currently overrides this with
    /// something cheaper (e.g. a single table lookup covering all 4 at once);
    /// add one if a future variant needs it.
    pub fn sample(&self, lambda: &SampledWavelengths) -> SampledSpectrum {
        SampledSpectrum(Vec4::new(
            self.eval(lambda.lambda[0]),
            self.eval(lambda.lambda[1]),
            self.eval(lambda.lambda[2]),
            self.eval(lambda.lambda[3]),
        ))
    }
}

/// §4.5.2 — the same value at every wavelength.
#[derive(Clone, Copy)]
pub struct ConstantSpectrum {
    pub c: f32,
}

impl ConstantSpectrum {
    pub fn new(c: f32) -> Self {
        Self { c }
    }
}

impl ConstantSpectrum {
    fn eval(&self, _lambda: f32) -> f32 {
        self.c
    }

    fn max_value(&self) -> f32 {
        self.c
    }
}

/// §4.5.3 — linearly interpolates between explicit `(wavelength, value)`
/// sample pairs, zero outside their range. The first genuinely
/// wavelength-*dependent* `Spectrum` in this crate — `ConstantSpectrum`
/// can't produce color at all (same value everywhere means every hero
/// wavelength sample comes back equal, so `PixelSensor`'s RGB pass-through
/// collapses to grayscale).
///
/// pbrt's real reflectance/illuminant spectra come from measured data or the
/// Jakob–Hanika RGB-to-spectrum solver — this repo has neither (see the
/// trait doc comment), so callers currently hand-author illustrative sample
/// points instead (see e.g. `rspbr-cli`'s hardcoded scene). The
/// interpolation algorithm itself is the real pbrt one; only the input data
/// is a placeholder, same as `ConstantSpectrum` before it and `DiffuseMaterial`
/// before that.
#[derive(Clone)]
pub struct PiecewiseLinearSpectrum {
    /// Strictly increasing.
    lambdas: Vec<f32>,
    values: Vec<f32>,
}

impl PiecewiseLinearSpectrum {
    pub fn new(lambdas: Vec<f32>, values: Vec<f32>) -> Self {
        assert_eq!(lambdas.len(), values.len(), "lambdas/values must be the same length");
        assert!(lambdas.len() >= 2, "need at least two samples to interpolate between");
        assert!(
            lambdas.windows(2).all(|w| w[0] < w[1]),
            "lambdas must be strictly increasing"
        );
        Self { lambdas, values }
    }
}

impl PiecewiseLinearSpectrum {
    /// `(lambdas, values)` sample pairs, in order — `gpu_accel.rs` needs
    /// these to upload a GPU-side copy of this spectrum (see that module's
    /// `GpuSpectrumDesc`), the same way `ConstantSpectrum::c` is already
    /// public for the same reason.
    pub fn samples(&self) -> impl Iterator<Item = (f32, f32)> + '_ {
        self.lambdas.iter().copied().zip(self.values.iter().copied())
    }

    fn eval(&self, lambda: f32) -> f32 {
        if lambda < self.lambdas[0] || lambda > *self.lambdas.last().unwrap() {
            return 0.0;
        }

        // Rightmost sample index `o` with `lambdas[o] <= lambda`, clamped so
        // `o + 1` stays in bounds — pbrt's `FindInterval`.
        let o = (self.lambdas.partition_point(|&l| l <= lambda).saturating_sub(1))
            .min(self.lambdas.len() - 2);

        let t = (lambda - self.lambdas[o]) / (self.lambdas[o + 1] - self.lambdas[o]);
        self.values[o] + t * (self.values[o + 1] - self.values[o])
    }

    fn max_value(&self) -> f32 {
        self.values.iter().cloned().fold(f32::MIN, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};

    #[test]
    fn average_is_the_mean_of_the_four_components() {
        let s = SampledSpectrum(Vec4::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(s.average(), 2.5);
    }

    #[test]
    fn safe_div_divides_componentwise() {
        let a = SampledSpectrum(Vec4::new(1.0, 4.0, 9.0, 16.0));
        let b = SampledSpectrum(Vec4::splat(2.0));
        assert_eq!(a.safe_div(b), SampledSpectrum(Vec4::new(0.5, 2.0, 4.5, 8.0)));
    }

    #[test]
    fn safe_div_returns_zero_for_zero_divisor_instead_of_nan() {
        let a = SampledSpectrum(Vec4::new(1.0, 2.0, 3.0, 4.0));
        let b = SampledSpectrum(Vec4::new(0.0, 1.0, 0.0, 2.0));
        assert_eq!(a.safe_div(b), SampledSpectrum(Vec4::new(0.0, 2.0, 0.0, 2.0)));
    }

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
        let spectrum = Spectrum::Constant(ConstantSpectrum::new(0.5));
        let swl = SampledWavelengths::sample_uniform(0.3, LAMBDA_MIN, LAMBDA_MAX);
        assert_eq!(spectrum.sample(&swl), SampledSpectrum(Vec4::splat(0.5)));
    }

    #[test]
    fn piecewise_linear_is_zero_outside_its_range() {
        let spectrum = PiecewiseLinearSpectrum::new(vec![400.0, 500.0, 600.0], vec![0.1, 0.9, 0.2]);
        assert_eq!(spectrum.eval(399.9), 0.0);
        assert_eq!(spectrum.eval(600.1), 0.0);
    }

    #[test]
    fn piecewise_linear_matches_exact_sample_points() {
        let spectrum = PiecewiseLinearSpectrum::new(vec![400.0, 500.0, 600.0], vec![0.1, 0.9, 0.2]);
        assert!((spectrum.eval(400.0) - 0.1).abs() < 1e-6);
        assert!((spectrum.eval(500.0) - 0.9).abs() < 1e-6);
        assert!((spectrum.eval(600.0) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn piecewise_linear_interpolates_between_sample_points() {
        let spectrum = PiecewiseLinearSpectrum::new(vec![400.0, 500.0], vec![0.0, 1.0]);
        assert!((spectrum.eval(450.0) - 0.5).abs() < 1e-6);
        assert!((spectrum.eval(425.0) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn piecewise_linear_max_value_is_the_largest_sample() {
        let spectrum = PiecewiseLinearSpectrum::new(vec![400.0, 500.0, 600.0], vec![0.1, 0.9, 0.2]);
        assert_eq!(spectrum.max_value(), 0.9);
    }

    #[test]
    fn piecewise_linear_sample_varies_across_hero_wavelengths() {
        // Unlike ConstantSpectrum, four hero wavelengths spread across a
        // sloped region should *not* all come back equal.
        let spectrum = Spectrum::PiecewiseLinear(PiecewiseLinearSpectrum::new(vec![LAMBDA_MIN, LAMBDA_MAX], vec![0.0, 1.0]));
        let swl = SampledWavelengths::sample_uniform(0.0, LAMBDA_MIN, LAMBDA_MAX);
        let sampled = spectrum.sample(&swl);
        assert_ne!(sampled.0.x, sampled.0.y);
        assert_ne!(sampled.0.y, sampled.0.z);
        assert_ne!(sampled.0.z, sampled.0.w);
    }

    #[test]
    #[should_panic(expected = "strictly increasing")]
    fn piecewise_linear_rejects_non_increasing_lambdas() {
        PiecewiseLinearSpectrum::new(vec![500.0, 400.0], vec![0.1, 0.2]);
    }
}
