//! rspbr-core: embeddable GPU wavefront path tracer.
//!
//! Host-facing API surface (`Renderer`, `Scene`, `RenderSettings`, `Film`) has no
//! CLI, filesystem-format, or windowing dependencies, so this crate can be embedded
//! in other hosts (CLI, Blender plugin, etc.). Module layout mirrors pbrt-v4's book
//! chapters — see docs/pbrt-chapter-map.md at the workspace root for what each
//! module does and where it deliberately diverges from the book.

pub mod constants;
pub mod error;
pub mod geometry; // Ch 3: vectors, transforms, bounds, rays
pub mod spectrum; // Ch 4: radiometry, color, SampledSpectrum
pub mod sampling; // Ch 2 + Appendix A: Monte Carlo sampling
pub mod camera; // Ch 5
pub mod film; // Ch 5
pub mod shapes; // Ch 6
pub mod accel; // Ch 7: acceleration structure (CPU, flat linear scan)
pub mod gpu_accel; // Ch 7 GPU: wgpu native BLAS/TLAS scaffolding
pub mod light; // Ch 8
pub mod bxdf; // Ch 9
pub mod texture; // Ch 10 (textures)
pub mod material; // Ch 10 (materials)
pub mod scene; // scene assembly + GPU buffer layout
pub mod pbrt_parser; // Appendix C: pbrt scene-file format parser
pub mod gpu; // wgpu device/context management, pipelines
pub mod integrator; // Ch 12 / Ch 15: wavefront path integrator orchestration
pub mod parallel; // Appendix B.6: tile dispatch for the CPU render loop
pub mod render; // top-level embeddable Renderer API
pub mod wavefront; // Ch 15: GPU wavefront kernel/queue scaffolding

pub use error::RenderError;
pub use film::{Film, RgbFilm};
pub use render::{RenderSettings, Renderer};
pub use scene::Scene;
