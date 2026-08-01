//! Ch 7 — Primitives and Intersection Acceleration.
//!
//! pbrt's BVH traversal is recursive-pointer based; WGSL has no recursion, so
//! traversal must be a stackless or fixed-stack loop over a flat node buffer.
//!
//! Open decision (see docs/pbrt-chapter-map.md): hand-roll traversal over a flat
//! buffer (closer to the book, portable to WebGPU) vs. delegate to wgpu's
//! experimental `RAY_QUERY` / acceleration-structure feature (less code,
//! native-only, unstable API). Not yet decided — this module is a placeholder
//! until that's picked.
