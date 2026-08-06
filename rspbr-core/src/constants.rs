//! Global numeric constants — pbrt's `pbrt.h`. Not tied to any one chapter;
//! pulled in wherever `Pi` and its reciprocals show up (Ch 2 onward).

use std::f32::consts::PI;

pub const INV_PI: f32 = 1.0 / PI;
pub const INV_2PI: f32 = 1.0 / (2.0 * PI);
pub const PI_OVER_2: f32 = PI / 2.0;
pub const PI_OVER_4: f32 = PI / 4.0;

/// §4.5.1 — the wavelength range (nm) `SampledWavelengths` samples over: the
/// CIE 1931 visible range, same bounds pbrt uses for `Spectrum::Sample`.
pub const LAMBDA_MIN: f32 = 360.0;
pub const LAMBDA_MAX: f32 = 830.0;
