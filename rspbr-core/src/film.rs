//! Ch 5 §5.4 — Film and Imaging.
//!
//! Read §5.4.1 "The Film Interface" for why `AddSample` takes a *weighted*
//! contribution rather than just writing a pixel outright — the same film position
//! can receive contributions from multiple nearby samples once a reconstruction
//! filter (§5.4.3) is involved, so each pixel needs a running weighted sum, not a
//! running average. v0 skips reconstruction filtering (box filter behavior: each
//! sample contributes to exactly one pixel, weight 1) but keep the weighted-sum
//! shape anyway — it's what makes adding a real filter later an addition, not a
//! rewrite. See §5.4.5 for how the final image is resolved from those sums.
//!
//! GPU note: pbrt's `Film::AddSample` assumes sequential, single-threaded calls.
//! We don't have that guarantee once multiple GPU threads can touch the same pixel
//! — see the open decision in docs/pbrt-chapter-map.md (atomics vs. splat/resolve
//! pass). v0 sidesteps this: one thread per pixel, one sample per pixel, so there's
//! no cross-thread contention to handle yet.

use crate::spectrum::{PiecewiseLinearSpectrum, SampledSpectrum, SampledWavelengths, Spectrum, RGB};
use glam::{IVec2, Vec3};

pub struct Resolution {
    pub x: u32,
    pub y: u32,
}

/// pbrt §5.4.2 — The PixelSensor Class: converts a spectral radiance sample to
/// RGB by integrating it against the sensor's spectral response curves —
/// `to_sensor_rgb` is the real Monte Carlo estimator (`SafeDiv` by the
/// wavelength pdf, response-curve `Sample`, `Average` across the 4 hero
/// wavelengths), not a pass-through.
///
/// Narrowed vs. pbrt's real class in two ways, both now-real gaps rather
/// than "whole missing subsystem" cuts, since the pieces they'd need
/// (`Spectrum`) now exist:
/// - No measured camera sensor data or `SolveCameraMatrix` white-balancing —
///   `r_bar`/`g_bar`/`b_bar` default to the CIE 1931 X̄/Ȳ/Z̄ color-matching
///   functions (pbrt's own default when no real sensor is specified), so
///   `to_sensor_rgb` produces CIE XYZ directly, which this crate then
///   converts straight to linear sRGB — pbrt keeps that as a separate,
///   swappable `RGBColorSpace` step; v0 hardcodes sRGB's primaries instead of
///   building that abstraction.
/// - No `DenselySampledSpectrum` caching (a precomputed per-nm table pbrt
///   builds once so repeated evaluation is O(1) instead of walking a
///   `PiecewiseLinearSpectrum`'s samples) — `r_bar` et al. are plain
///   `Box<dyn Spectrum>`, evaluated directly each call.
/// - The X̄/Ȳ/Z̄ curves themselves are hand-picked sample points
///   approximating the real tabulated CIE data (see the module doc comment
///   pattern established by `PiecewiseLinearSpectrum`), not the actual
///   471-entry 1nm-resolution table pbrt ships.
pub struct PixelSensor {
    r_bar: Box<dyn Spectrum>,
    g_bar: Box<dyn Spectrum>,
    b_bar: Box<dyn Spectrum>,
    pub imaging_ratio: f32,
}

impl PixelSensor {
    /// pbrt's default (no explicit camera/sensor given): `r_bar`/`g_bar`/
    /// `b_bar` are the CIE X̄/Ȳ/Z̄ matching functions directly, so
    /// `to_sensor_rgb` produces CIE XYZ (converted to linear sRGB below)
    /// rather than a real camera's native RGB response.
    pub fn new(imaging_ratio: f32) -> Self {
        Self::with_response_curves(
            Box::new(cie_x_bar()),
            Box::new(cie_y_bar()),
            Box::new(cie_z_bar()),
            imaging_ratio,
        )
    }

    pub fn with_response_curves(
        r_bar: Box<dyn Spectrum>,
        g_bar: Box<dyn Spectrum>,
        b_bar: Box<dyn Spectrum>,
        imaging_ratio: f32,
    ) -> Self {
        Self {
            r_bar,
            g_bar,
            b_bar,
            imaging_ratio,
        }
    }

    /// pbrt's `PixelSensor::ToSensorRGB`: `L / lambda.PDF()` gives an
    /// unbiased per-wavelength radiance estimate (`SafeDiv` since some pdf
    /// components may be legitimately 0, e.g. after
    /// `SampledWavelengths::terminate_secondary`); multiplying by each
    /// response curve sampled at the same wavelengths and averaging the 4
    /// hero-wavelength results is the Monte Carlo estimator for
    /// ∫ response(λ) L(λ) dλ.
    ///
    /// Dividing that estimator by `CIE_Y_INTEGRAL` is what keeps a flat,
    /// unit-radiance spectrum mapping to `Y ≈ 1` instead of `Y ≈ 107`: Ȳ(λ)
    /// itself integrates to ~106.86 over the visible range, so without this
    /// normalization every pixel would come out ~107x too bright — pbrt
    /// bakes the same division into its default (no measured sensor) XYZ
    /// path.
    pub fn to_sensor_rgb(&self, l: SampledSpectrum, lambda: &SampledWavelengths) -> RGB {
        let l_over_pdf = l.safe_div(lambda.pdf());
        let xyz = Vec3::new(
            (self.r_bar.sample(lambda) * l_over_pdf).average(),
            (self.g_bar.sample(lambda) * l_over_pdf).average(),
            (self.b_bar.sample(lambda) * l_over_pdf).average(),
        ) / CIE_Y_INTEGRAL;
        RGB(xyz_to_linear_srgb(xyz) * self.imaging_ratio)
    }
}

/// ∫ Ȳ(λ) dλ over the visible range — pbrt's `CIE_Y_integral` constant
/// (`spectrum.h`). See `PixelSensor::to_sensor_rgb`'s doc comment for why
/// this normalizes the response-curve estimator.
const CIE_Y_INTEGRAL: f32 = 106.856_895;

/// Standard CIE XYZ (D65) -> linear sRGB matrix — pbrt's default output
/// `RGBColorSpace` (`RGBColorSpace::sRGB`) uses the same primaries; hardcoded
/// here rather than building a general colorspace-primaries abstraction (see
/// `PixelSensor`'s doc comment).
fn xyz_to_linear_srgb(xyz: Vec3) -> Vec3 {
    Vec3::new(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    )
}

/// Hand-picked approximation of the CIE 1931 2° standard observer X̄(λ)
/// color-matching function (bimodal: a small blue-violet lobe near 440nm,
/// the main lobe peaking near 600nm) — see `PixelSensor`'s doc comment for
/// why this is approximate, hand-authored data rather than the real
/// tabulated curve.
fn cie_x_bar() -> PiecewiseLinearSpectrum {
    PiecewiseLinearSpectrum::new(
        vec![
            380.0, 420.0, 440.0, 460.0, 480.0, 500.0, 520.0, 540.0, 560.0, 580.0, 600.0, 620.0,
            640.0, 660.0, 680.0, 700.0, 720.0, 780.0,
        ],
        vec![
            0.0014, 0.1344, 0.3483, 0.2908, 0.0956, 0.0049, 0.0633, 0.2904, 0.5945, 0.9163, 1.0622,
            0.8544, 0.4479, 0.1649, 0.0468, 0.0114, 0.0029, 0.0,
        ],
    )
}

/// Ȳ(λ) — the luminous-efficiency curve: a single peak at 555nm. See
/// `cie_x_bar`'s doc comment.
fn cie_y_bar() -> PiecewiseLinearSpectrum {
    PiecewiseLinearSpectrum::new(
        vec![380.0, 420.0, 460.0, 500.0, 540.0, 555.0, 580.0, 600.0, 620.0, 660.0, 700.0, 780.0],
        vec![0.0, 0.004, 0.06, 0.323, 0.954, 1.0, 0.87, 0.631, 0.381, 0.061, 0.0041, 0.0],
    )
}

/// Z̄(λ) — a single blue lobe peaking near 445nm, negligible above ~550nm.
/// See `cie_x_bar`'s doc comment.
fn cie_z_bar() -> PiecewiseLinearSpectrum {
    PiecewiseLinearSpectrum::new(
        vec![
            380.0, 400.0, 420.0, 440.0, 460.0, 480.0, 500.0, 520.0, 540.0, 560.0, 580.0, 600.0,
            780.0,
        ],
        vec![
            0.0065, 0.2074, 0.9291, 1.7826, 1.6692, 1.0539, 0.323, 0.0703, 0.0078, 0.0, 0.0, 0.0,
            0.0,
        ],
    )
}

/// pbrt §5.4.1 — Film Interface, narrowed to box-filter behavior for v0.
pub trait Film {
    /// Accumulate a radiance sample at the given *discrete* pixel. §5.4.1
    /// `AddSample`.
    ///
    /// pbrt's real `AddSample` takes an integer `Point2i`, not a continuous
    /// position — by the time this is called, filter importance sampling
    /// (§5.4.3) has already turned a continuous film-space sample into a
    /// chosen pixel and a `weight`. That mapping happens upstream of `Film`,
    /// not inside it. `visibleSurface` (AOV surface data) is cut for v0 — a
    /// whole subsystem this crate doesn't have yet. `lambda` stays: it's the
    /// mechanism `PixelSensor::to_sensor_rgb` needs to turn `l` into RGB.
    fn add_sample(
        &mut self,
        p_film: IVec2,
        l: SampledSpectrum,
        lambda: &SampledWavelengths,
        weight: f32,
    );

    /// Resolve accumulated samples into a displayable image. §5.4.5.
    /// Returns linear RGBA32F pixels, row-major.
    fn get_image(&self) -> Vec<f32>;

    fn full_resolution(&self) -> Resolution;
}

#[derive(Clone)]
struct Pixel {
    rgb: [f64; 3],
    weight: f64,
    // rgbSplat: AtomicF64
}

impl Default for Pixel {
    fn default() -> Self {
        Self {
            rgb: [0.0; 3],
            weight: 0.0,
        }
    }
}

/// TODO(you): a box-filtered RGB film. What do you need to store per pixel to turn
/// N accumulated samples into one final value? Re-read the note above about
/// weighted sums before reaching for a plain running average — work out why pbrt
/// tracks sum-of-weighted-contributions and sum-of-weights separately (§5.4.1's
/// `Pixel` struct) even though v0's weights are always 1, so extending to real
/// filters later doesn't change this struct's shape.
pub struct RgbFilm {
    pub width: u32,
    pub height: u32,
    sensor: PixelSensor,
    pixels: Vec<Pixel>,
}

impl RgbFilm {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            sensor: PixelSensor::new(1.0),
            pixels: vec![Pixel::default(); (width * height) as usize],
        }
    }
}

impl Film for RgbFilm {
    fn add_sample(
        &mut self,
        p_film: IVec2,
        l: SampledSpectrum,
        lambda: &SampledWavelengths,
        weight: f32,
    ) {
        // Convert sample radiance to Pixel Sensor RGB
        let rgb = self.sensor.to_sensor_rgb(l, lambda);

        // Clamp values optionally (skip for now)

        // Update pixel values with filtered sample contribution
        assert!(p_film.x >= 0);
        assert!(p_film.x < self.width as i32);
        assert!(p_film.y >= 0);
        assert!(p_film.y < self.height as i32);
        let pixel = &mut self.pixels[p_film.y as usize * self.width as usize + p_film.x as usize];
        pixel.rgb[0] += (rgb[0] * weight) as f64;
        pixel.rgb[1] += (rgb[1] * weight) as f64;
        pixel.rgb[2] += (rgb[2] * weight) as f64;
        pixel.weight += weight as f64;
    }

    fn get_image(&self) -> Vec<f32> {
        self.pixels
            .iter()
            .flat_map(|pixel| {
                if pixel.weight > 0.0 {
                    let inv_weight = 1.0 / pixel.weight;
                    [
                        (pixel.rgb[0] * inv_weight) as f32,
                        (pixel.rgb[1] * inv_weight) as f32,
                        (pixel.rgb[2] * inv_weight) as f32,
                        1.0,
                    ]
                } else {
                    [0.0; 4]
                }
            })
            .collect()
    }

    fn full_resolution(&self) -> Resolution {
        Resolution {
            x: self.width,
            y: self.height,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::{LAMBDA_MAX, LAMBDA_MIN};
    use crate::spectrum::ConstantSpectrum;

    fn lambda() -> SampledWavelengths {
        SampledWavelengths::sample_uniform(0.5, LAMBDA_MIN, LAMBDA_MAX)
    }

    #[test]
    fn xyz_to_linear_srgb_maps_d65_white_point_to_white() {
        // The sRGB primaries are defined relative to the D65 illuminant, so
        // D65's own XYZ coordinates should round-trip to ~(1, 1, 1).
        let white = xyz_to_linear_srgb(Vec3::new(0.9505, 1.0, 1.089));
        assert!((white.x - 1.0).abs() < 0.01, "{white:?}");
        assert!((white.y - 1.0).abs() < 0.01, "{white:?}");
        assert!((white.z - 1.0).abs() < 0.01, "{white:?}");
    }

    #[test]
    fn to_sensor_rgb_is_the_response_weighted_average_over_the_pdf() {
        // Flat response curves make the Monte Carlo estimator exact and
        // hand-computable: with r_bar = g_bar = b_bar = 1 everywhere,
        // to_sensor_rgb reduces to xyz_to_linear_srgb(splat(radiance / pdf)).
        let sensor = PixelSensor::with_response_curves(
            Box::new(ConstantSpectrum::new(1.0)),
            Box::new(ConstantSpectrum::new(1.0)),
            Box::new(ConstantSpectrum::new(1.0)),
            1.0,
        );
        let lambda = lambda();
        let l = SampledSpectrum(glam::Vec4::splat(2.0));

        let rgb = sensor.to_sensor_rgb(l, &lambda);

        let k = 2.0 / lambda.pdf.first().copied().unwrap() / CIE_Y_INTEGRAL;
        let expected = xyz_to_linear_srgb(Vec3::splat(k));
        assert!((rgb.0 - expected).length() < 1e-3, "{rgb:?} != {expected:?}");
    }

    #[test]
    fn to_sensor_rgb_is_black_for_black_radiance() {
        let sensor = PixelSensor::new(1.0);
        let rgb = sensor.to_sensor_rgb(SampledSpectrum::BLACK, &lambda());
        assert_eq!(rgb.0, Vec3::ZERO);
    }

    #[test]
    fn to_sensor_rgb_scales_with_imaging_ratio() {
        let lambda = lambda();
        let l = SampledSpectrum(glam::Vec4::splat(3.0));

        let unit_ratio = PixelSensor::new(1.0).to_sensor_rgb(l, &lambda);
        let doubled = PixelSensor::new(2.0).to_sensor_rgb(l, &lambda);

        assert!((doubled.0 - unit_ratio.0 * 2.0).length() < 1e-4);
    }
}
