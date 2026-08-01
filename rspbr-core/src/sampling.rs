//! Ch 2 — Monte Carlo Integration, Appendix A — Sampling Algorithms.
//!
//! Implemented host-side first (with unit tests) as a correctness oracle, then
//! ported to WGSL — see docs/pbrt-chapter-map.md. The WGSL port lives in
//! shaders/sampling.wgsl and must be kept in sync with this module by hand, since
//! there is no shared source between host Rust and WGSL.
