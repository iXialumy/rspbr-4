//! Ch 5 §5.4 — Film and Imaging.
//!
//! `add_sample` takes a weighted contribution (not a plain write) so a future
//! reconstruction filter can splat one sample across multiple pixels; v0 uses
//! box-filter behavior (weight 1, one pixel) but keeps the weighted-sum shape.
//!
//! GPU note: multiple threads can touch the same pixel; v0 sidesteps
//! contention with one thread per pixel, one sample per pixel (see
//! docs/pbrt-chapter-map.md for the open atomics/splat decision).

use crate::spectrum::{PiecewiseLinearSpectrum, SampledSpectrum, SampledWavelengths, Spectrum, RGB};
use glam::{IVec2, Vec3};

pub struct Resolution {
    pub x: u32,
    pub y: u32,
}

/// pbrt §5.4.2 — PixelSensor. Narrowed: no measured sensor/white-balancing
/// (`r_bar` et al. default to CIE X̄/Ȳ/Z̄), no `DenselySampledSpectrum` caching.
pub struct PixelSensor {
    r_bar: Spectrum,
    g_bar: Spectrum,
    b_bar: Spectrum,
    pub imaging_ratio: f32,
}

impl PixelSensor {
    /// No-sensor default: response curves are CIE X̄/Ȳ/Z̄ directly, so
    /// `to_sensor_rgb` produces XYZ rather than a real camera's RGB response.
    pub fn new(imaging_ratio: f32) -> Self {
        Self::with_response_curves(
            Spectrum::PiecewiseLinear(cie_x_bar()),
            Spectrum::PiecewiseLinear(cie_y_bar()),
            Spectrum::PiecewiseLinear(cie_z_bar()),
            imaging_ratio,
        )
    }

    pub fn with_response_curves(
        r_bar: Spectrum,
        g_bar: Spectrum,
        b_bar: Spectrum,
        imaging_ratio: f32,
    ) -> Self {
        Self {
            r_bar,
            g_bar,
            b_bar,
            imaging_ratio,
        }
    }

    /// Monte Carlo estimate of ∫response(λ)L(λ)dλ. Divides by
    /// `CIE_Y_INTEGRAL` so a flat unit spectrum lands at `Y ≈ 1`, not `≈ 107`.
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

/// ∫ Ȳ(λ) dλ — pbrt's `CIE_Y_integral` constant.
const CIE_Y_INTEGRAL: f32 = 106.856_895;

/// CIE XYZ (D65) -> linear sRGB, hardcoded rather than a general colorspace abstraction.
fn xyz_to_linear_srgb(xyz: Vec3) -> Vec3 {
    Vec3::new(
        3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z,
        -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
        0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z,
    )
}

/// Hand-picked approximation of CIE X̄(λ), not the real tabulated curve.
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

/// Ȳ(λ), luminous-efficiency curve, peak at 555nm.
fn cie_y_bar() -> PiecewiseLinearSpectrum {
    PiecewiseLinearSpectrum::new(
        vec![380.0, 420.0, 460.0, 500.0, 540.0, 555.0, 580.0, 600.0, 620.0, 660.0, 700.0, 780.0],
        vec![0.0, 0.004, 0.06, 0.323, 0.954, 1.0, 0.87, 0.631, 0.381, 0.061, 0.0041, 0.0],
    )
}

/// Z̄(λ), blue lobe peaking near 445nm.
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
pub trait Film: Send + Sync {
    /// Accumulate a radiance sample at a discrete pixel (§5.4.1 `AddSample`).
    /// Filter importance sampling already resolved the pixel/weight upstream.
    /// No `visibleSurface` (AOV) support yet.
    fn add_sample(
        &mut self,
        p_film: IVec2,
        l: SampledSpectrum,
        lambda: &SampledWavelengths,
        weight: f32,
    );

    /// Resolve accumulated samples into linear RGBA32F pixels, row-major (§5.4.5).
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

    /// Builds a film from already-accumulated GPU pixel data (`(r, g, b,
    /// weight)` per pixel, row-major). The GPU kernels already did the
    /// spectral-to-RGB conversion and weighted accumulation on-device, so
    /// this just reshapes into `Pixel` — `get_image`'s normalization is then
    /// shared with the CPU path.
    pub fn from_gpu_pixels(width: u32, height: u32, pixels: &[[f32; 4]]) -> Self {
        assert_eq!(
            pixels.len(),
            (width * height) as usize,
            "from_gpu_pixels: pixel data length must match width * height"
        );
        Self {
            width,
            height,
            sensor: PixelSensor::new(1.0),
            pixels: pixels
                .iter()
                .map(|&[r, g, b, weight]| Pixel {
                    rgb: [r as f64, g as f64, b as f64],
                    weight: weight as f64,
                })
                .collect(),
        }
    }

    /// Read-only access to the sensor, for callers (the parallel render loop
    /// in `render.rs`) that need to do the `to_sensor_rgb` conversion
    /// themselves ahead of the actual pixel write — see `accumulate_rgb`.
    pub(crate) fn sensor(&self) -> &PixelSensor {
        &self.sensor
    }

    /// The write half of `add_sample`, split out so a caller that has
    /// already run the (read-only, thread-safe) `to_sensor_rgb` conversion
    /// itself — e.g. once per pixel, after summing several samples locally
    /// on a worker thread — can merge the result in with a single call,
    /// rather than re-deriving RGB from `l`/`lambda` here.
    pub(crate) fn accumulate_rgb(&mut self, p_film: IVec2, rgb: Vec3, weight: f32) {
        assert!(p_film.x >= 0);
        assert!(p_film.x < self.width as i32);
        assert!(p_film.y >= 0);
        assert!(p_film.y < self.height as i32);
        let pixel = &mut self.pixels[p_film.y as usize * self.width as usize + p_film.x as usize];
        pixel.rgb[0] += (rgb.x) as f64;
        pixel.rgb[1] += (rgb.y) as f64;
        pixel.rgb[2] += (rgb.z) as f64;
        pixel.weight += weight as f64;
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
        let rgb = self.sensor.to_sensor_rgb(l, lambda);
        self.accumulate_rgb(p_film, rgb.0 * weight, weight);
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
            Spectrum::Constant(ConstantSpectrum::new(1.0)),
            Spectrum::Constant(ConstantSpectrum::new(1.0)),
            Spectrum::Constant(ConstantSpectrum::new(1.0)),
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
