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

use crate::spectrum::{SampledSpectrum, SampledWavelengths, RGB};
use glam::IVec2;

pub struct Resolution {
    pub x: u32,
    pub y: u32,
}

/// pbrt §5.4.2 — The PixelSensor Class: converts a spectral radiance sample to
/// RGB, modeling a real sensor's spectral response curves.
///
/// pbrt's real `PixelSensor` stores `r_bar`/`g_bar`/`b_bar` (continuous spectral
/// response functions) and an `XYZFromSensorRGB` color-space matrix — both need a
/// continuous `Spectrum` representation (§4) this crate doesn't have yet, so
/// they're cut as a whole missing subsystem, not a narrowing. `imaging_ratio`
/// (combines shutter time and ISO) is real pbrt data and kept.
///
/// v0 pass-through: `to_sensor_rgb` skips the Monte Carlo sensor-response
/// integral entirely and treats the sampled spectrum's components as already
/// being RGB, scaled by `imaging_ratio`. This keeps `Film`/`add_sample`'s shape
/// correct now so plugging in a real sensor later doesn't touch call sites.
pub struct PixelSensor {
    pub imaging_ratio: f32,
}

impl PixelSensor {
    pub fn new(imaging_ratio: f32) -> Self {
        Self { imaging_ratio }
    }

    pub fn to_sensor_rgb(&self, l: SampledSpectrum, _lambda: &SampledWavelengths) -> RGB {
        RGB(l.0.truncate() * self.imaging_ratio)
    }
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
