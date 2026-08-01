//! Ch 5 — Film and image reconstruction.
//!
//! pbrt's filtered-splat reconstruction assumes sequential single-threaded writes.
//! On GPU, concurrent threads can write overlapping pixels — v1 accumulation
//! mechanism (atomics vs. splat/resolve pass) is an open decision, tracked in
//! docs/pbrt-chapter-map.md.

pub struct Film {
    width: u32,
    height: u32,
    /// Linear RGBA32F pixels, row-major, resolved from the GPU accumulation buffer.
    pixels: Vec<f32>,
}

impl Film {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pixels: vec![0.0; (width * height * 4) as usize],
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Linear RGBA32F pixel data, row-major.
    pub fn pixels(&self) -> &[f32] {
        &self.pixels
    }

    pub fn pixels_mut(&mut self) -> &mut [f32] {
        &mut self.pixels
    }
}
