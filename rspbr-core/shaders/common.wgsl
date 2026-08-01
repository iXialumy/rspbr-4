// Shared WGSL types for the wavefront path integrator.
//
// Kept hand-in-sync with the host-side Rust types in src/*.rs (bytemuck-derived
// structs uploaded as storage buffers) — there is no shared source between host
// Rust and WGSL, so any layout change here must be mirrored on the Rust side and
// vice versa.

struct Ray {
    origin: vec3<f32>,
    t_max: f32,
    direction: vec3<f32>,
    _pad: f32,
}
