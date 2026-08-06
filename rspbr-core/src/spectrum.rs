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
/// v0 stub: only the data shape exists so trait signatures that need a
/// `SampledWavelengths` can be faithful to the book now, without a spectral
/// wavelength-sampling implementation yet. `sample_uniform`/`sample_visible`, `pdf`,
/// and `terminate_secondary`/`secondary_terminated` land when §4.5 itself is
/// implemented — not part of this step.
pub struct SampledWavelengths {
    pub lambda: [f32; 4],
    pub pdf: [f32; 4],
}
