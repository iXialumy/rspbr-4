//! Ch 4 — Radiometry, Spectra, and Color.
//!
//! pbrt's `SampledSpectrum` (4 hero-wavelength samples) maps directly to `vec4<f32>`
//! on the GPU side; we mirror that host-side rather than introducing a generic
//! N-sample type.

use glam::Vec4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledSpectrum(pub Vec4);

impl SampledSpectrum {
    pub const BLACK: Self = Self(Vec4::ZERO);
    pub const ONE: Self = Self(Vec4::ONE);

    pub fn is_black(&self) -> bool {
        self.0 == Vec4::ZERO
    }
}
