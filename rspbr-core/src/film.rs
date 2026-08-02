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

use crate::spectrum::SampledSpectrum;
use glam::IVec2;

pub struct Resolution {
    pub x: u32,
    pub y: u32,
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
    /// not inside it. `lambda`/`visibleSurface` (spectral wavelengths, AOV
    /// surface data) are cut for v0 — those are whole subsystems this crate
    /// doesn't have yet, not a narrowing of what this method itself does.
    fn add_sample(&mut self, p_film: IVec2, l: SampledSpectrum, weight: f32);

    /// Resolve accumulated samples into a displayable image. §5.4.5.
    /// Returns linear RGBA32F pixels, row-major.
    fn get_image(&self) -> &[f32];

    fn full_resolution(&self) -> Resolution;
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
}

impl RgbFilm {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
        }
    }
}

impl Film for RgbFilm {
    fn add_sample(&mut self, p_film: IVec2, l: SampledSpectrum, weight: f32) {
        let _ = (p_film, l, weight);
        todo!("§5.4.1 — accumulate into the pixel at p_film")
    }

    fn get_image(&self) -> &[f32] {
        todo!("§5.4.5 — finalize weighted sums into displayable pixel values")
    }

    fn full_resolution(&self) -> Resolution {
        Resolution {
            x: self.width,
            y: self.height,
        }
    }
}
