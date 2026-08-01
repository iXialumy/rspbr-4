//! Ch 2 — Monte Carlo Integration, Appendix A — Sampling Algorithms.
//!
//! Implemented host-side first (with unit tests) as a correctness oracle, then
//! ported to WGSL — see docs/pbrt-chapter-map.md. The WGSL port lives in
//! shaders/sampling.wgsl and must be kept in sync with this module by hand, since
//! there is no shared source between host Rust and WGSL.

use rand::RngExt as _;
use rand_pcg::Pcg32;

/// Thin wrapper around PCG32, seeded with an explicit (state, stream) pair
/// rather than a single value, so callers (later: the per-pixel/per-sample
/// `IndependentSampler`) can derive independent, uncorrelated streams from
/// related inputs like pixel coordinates.
pub struct Rng(Pcg32);

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Self {
        Self(Pcg32::new(seed, stream))
    }

    /// Uniform float in [0, 1).
    pub fn uniform_f32(&mut self) -> f32 {
        self.0.random()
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
