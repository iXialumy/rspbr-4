//! Ch 2 — Monte Carlo Integration, Appendix A — Sampling Algorithms.
//!
//! Implemented host-side first (with unit tests) as a correctness oracle, then
//! ported to WGSL — see docs/pbrt-chapter-map.md. The WGSL port lives in
//! shaders/sampling.wgsl and must be kept in sync with this module by hand, since
//! there is no shared source between host Rust and WGSL.

use crate::geometry::{Point2, Vector3};
use glam::IVec2;
use rand::RngExt as _;
use rand_pcg::Pcg32;
use std::f32::consts::PI;

/// §A.5.3 — samples a direction uniformly over the hemisphere `z >= 0`.
pub fn sample_uniform_hemisphere(u: Point2) -> Vector3 {
    let z = u.0.x;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * PI * u.0.y;
    Vector3::new(r * phi.cos(), r * phi.sin(), z)
}

/// Constant over the hemisphere: solid angle is `2*Pi` steradians.
pub fn uniform_hemisphere_pdf() -> f32 {
    crate::constants::INV_2PI
}

/// PDF of cosine-weighted hemisphere sampling, given `cos_theta = wi.z` in
/// local space (§A.5.3's `CosineHemispherePDF`).
pub fn cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    cos_theta * crate::constants::INV_PI
}

/// §A.5.1 — maps a unit-square sample to a uniform sample on the unit disk,
/// via the Shirley–Chiu concentric mapping: lower distortion near the
/// center than the naive polar mapping (`r = sqrt(u.x)`, `theta = 2*Pi*u.y`),
/// which bunches samples together as `r -> 0`.
pub fn sample_uniform_disk_concentric(u: Point2) -> Point2 {
    let u_offset = Point2::new(2.0 * u.0.x - 1.0, 2.0 * u.0.y - 1.0);
    if u_offset.0.x == 0.0 && u_offset.0.y == 0.0 {
        return Point2::ZERO;
    }

    let (r, theta) = if u_offset.0.x.abs() > u_offset.0.y.abs() {
        (
            u_offset.0.x,
            crate::constants::PI_OVER_4 * (u_offset.0.y / u_offset.0.x),
        )
    } else {
        (
            u_offset.0.y,
            crate::constants::PI_OVER_2
                - crate::constants::PI_OVER_4 * (u_offset.0.x / u_offset.0.y),
        )
    };
    Point2::new(r * theta.cos(), r * theta.sin())
}

/// §A.5.3 — cosine-weighted hemisphere sampling via Malley's method:
/// concentric-disk sample the base, then lift straight up to the hemisphere.
/// Works because the disk's uniform-area measure, projected onto the
/// hemisphere along `z`, is exactly the cosine-weighted solid-angle measure.
pub fn sample_cosine_hemisphere(u: Point2) -> Vector3 {
    let d = sample_uniform_disk_concentric(u);
    let z = (1.0 - d.0.x * d.0.x - d.0.y * d.0.y).max(0.0).sqrt();
    Vector3::new(d.0.x, d.0.y, z)
}

/// Thin wrapper around PCG32, seeded with an explicit (state, stream) pair
/// rather than a single value, so callers (later: the per-pixel/per-sample
/// `IndependentSampler`) can derive independent, uncorrelated streams from
/// related inputs like pixel coordinates.
#[derive(Clone)]
pub struct Rng(Pcg32);

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        Self(Pcg32::new(seed, stream))
    }

    /// Uniform float in [0, 1).
    pub fn uniform_f32(&mut self) -> f32 {
        self.0.random()
    }

    /// Jump `delta` steps ahead (or behind, via wraparound) in the current
    /// stream, without drawing and discarding `delta` values. See
    /// `Lcg64Xsh32::advance` (Brown, "Random Number Generation with Arbitrary
    /// Stride," 1994) — same jump-ahead pbrt's own PCG32 exposes as `Advance`.
    pub fn advance(&mut self, delta: u64) {
        self.0.advance(delta);
    }
}

pub trait Sampler {
    fn samples_per_pixel(&self) -> u32;
    fn start_pixel_sample(&mut self, p: IVec2, sample_index: u32, dimension: u32);
    fn get_sample_1d(&mut self) -> f32;
    fn get_sample_2d(&mut self) -> Point2;
    fn get_pixel_2d(&mut self) -> Point2;

    fn clone(&self) -> Box<dyn Sampler>;
}

/// pbrt's own PCG32 default starting state (`PCG32_DEFAULT_STATE` in
/// pbrt.h). Only the *stream* needs to vary per pixel to get independent
/// sequences (see `Rng`'s doc comment); the starting state can stay fixed,
/// exactly like pbrt's `RNG::SetSequence` does. Reused verbatim here mostly
/// as an homage — any fixed constant would do.
const PCG32_DEFAULT_STATE: u64 = 0x853c49e6748fea9b;

/// SplitMix64's finalizer — a small, well-known integer mixer. Used to turn
/// `(pixel, base_seed)` into a well-distributed stream selector: naively
/// packing those fields together (e.g. `x << 32 | y`) would leave large
/// parts of the input barely affecting the output, which is exactly what a
/// stream selector can't afford (two pixels landing on close streams would
/// produce correlated sequences, per PCG's stream-independence guarantee
/// only holding for the increment values it actually selects, not for
/// whatever leftover bit pattern collides).
fn mix64(z: u64) -> u64 {
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Folds `value` into `seed`, à la `boost::hash_combine` but with a proper
/// mixer instead of a weak shift-xor formula.
fn hash_combine(seed: u64, value: u64) -> u64 {
    mix64(seed.wrapping_add(0x9e3779b97f4a7c15).wrapping_add(value))
}

/// Derives this pixel's PCG stream from its coordinates and the sampler's
/// base seed. Matches pbrt's `Point2i` for pixel coordinates — same discrete
/// type `Film::add_sample` already uses.
fn pixel_stream(p: IVec2, base_seed: u64) -> u64 {
    hash_combine(hash_combine(base_seed, p.x as u32 as u64), p.y as u32 as u64)
}

#[derive(Clone)]
pub struct IndependentSampler {
    rng: Rng,
    base_seed: u64,
    samples_per_pixel: u32,
}

impl IndependentSampler {
    pub fn new(seed: u64, samples_per_pixel: u32) -> Self {
        Self {
            rng: Rng::new(PCG32_DEFAULT_STATE, seed),
            base_seed: seed,
            samples_per_pixel,
        }
    }
}

impl Sampler for IndependentSampler {
    fn samples_per_pixel(&self) -> u32 {
        self.samples_per_pixel
    }

    fn start_pixel_sample(&mut self, p: IVec2, sample_index: u32, dimension: u32) {
        let stream = pixel_stream(p, self.base_seed);
        self.rng = Rng::new(PCG32_DEFAULT_STATE, stream);
        self.rng.advance(sample_index as u64 * 65536 + dimension as u64);
    }

    fn get_sample_1d(&mut self) -> f32 {
        self.rng.uniform_f32()
    }

    fn get_sample_2d(&mut self) -> Point2 {
        Point2::new(self.rng.uniform_f32(), self.rng.uniform_f32())
    }

    fn get_pixel_2d(&mut self) -> Point2 {
        Point2::new(self.rng.uniform_f32(), self.rng.uniform_f32())
    }

    fn clone(&self) -> Box<dyn Sampler> {
        Box::new(Clone::clone(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_same_seed_and_stream() {
        let mut a = Rng::new(42, 1);
        let mut b = Rng::new(42, 1);
        for _ in 0..1000 {
            assert_eq!(a.uniform_f32(), b.uniform_f32());
        }
    }

    #[test]
    fn different_streams_diverge() {
        let mut a = Rng::new(42, 1);
        let mut b = Rng::new(42, 2);
        let seq_a: Vec<f32> = (0..100).map(|_| a.uniform_f32()).collect();
        let seq_b: Vec<f32> = (0..100).map(|_| b.uniform_f32()).collect();
        assert_ne!(seq_a, seq_b);
    }

    #[test]
    fn samples_are_in_unit_range() {
        let mut rng = Rng::new(7, 3);
        for _ in 0..100_000 {
            let x = rng.uniform_f32();
            assert!((0.0..1.0).contains(&x), "sample out of range: {x}");
        }
    }

    #[test]
    fn mean_converges_to_one_half() {
        let mut rng = Rng::new(7, 3);
        const N: u32 = 200_000;
        let sum: f64 = (0..N).map(|_| rng.uniform_f32() as f64).sum();
        let mean = sum / N as f64;
        assert!(
            (mean - 0.5).abs() < 0.01,
            "sample mean {mean} too far from 0.5"
        );
    }
}
