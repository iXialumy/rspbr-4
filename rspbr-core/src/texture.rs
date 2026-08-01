//! Ch 10 — Textures.
//!
//! Image textures are simpler on GPU than in pbrt: `texture_2d` + hardware
//! sampling replaces pbrt's own filtering/mipmap code. Procedural textures still
//! use the enum + tag-switch dispatch pattern shared with `light` and `bxdf`.
