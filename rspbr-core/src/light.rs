//! Ch 12 — Light Sources.
//!
//! pbrt's `TaggedPointer` polymorphism becomes a Rust `enum` host-side and an
//! integer-tag `switch` in WGSL — same dispatch pattern used for `bxdf` and
//! `texture`.
