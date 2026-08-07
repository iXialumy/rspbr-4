//! PCG32 RNG (mirrors sampling.rs's `Rng`/`IndependentSampler`, same algorithm
//! pbrt uses) plus Monte Carlo sampling helpers (Appendix A).
//!
//! Uses real `u64` (`Features::SHADER_INT64`). naga rejects 64-bit literals
//! with the top bit set (checked against `i64::MAX`, gfx-rs/wgpu#6615), so
//! such constants are built from two 32-bit halves via `u64_from_halves`
//! instead of written directly. Also: WGSL won't implicitly widen a
//! `u32`-suffixed literal in a `u64` binary op, so literals in same-width ops
//! are written bare (`2`, not `2u`).

const PCG32_MULTIPLIER: u64 = 6364136223846793005;

/// Workaround for naga rejecting 64-bit literals >= 2^63 (see module doc).
fn u64_from_halves(hi: u32, lo: u32) -> u64 {
    return (u64(hi) << 32u) | u64(lo);
}

/// pbrt's PCG32 default starting state, `0x853c49e6748fea9b`.
fn pcg32_default_state() -> u64 {
    return u64_from_halves(0x853c49e6, 0x748fea9b);
}

struct Pcg32 {
    state: u64,
    increment: u64,
}

fn pcg32_step(rng: ptr<function, Pcg32>) {
    (*rng).state = (*rng).state * PCG32_MULTIPLIER + (*rng).increment;
}

/// pbrt's `RNG::SetSequence`.
fn pcg32_new(seed: u64, stream: u64) -> Pcg32 {
    var rng: Pcg32;
    rng.increment = (stream << 1u) | 1;
    rng.state = seed + rng.increment;
    pcg32_step(&rng);
    return rng;
}

/// XSH-RR output function, evaluated from the pre-step state.
fn pcg32_next_u32(rng: ptr<function, Pcg32>) -> u32 {
    let state = (*rng).state;
    pcg32_step(rng);
    let rot = u32(state >> 59u);
    let xsh = u32(((state >> 18u) ^ state) >> 27u);
    return (xsh >> rot) | (xsh << ((32u - rot) & 31u));
}

/// Top 24 bits of the `u32` output, mapped to `[0, 1)`.
fn pcg32_uniform_f32(rng: ptr<function, Pcg32>) -> f32 {
    let bits = pcg32_next_u32(rng);
    return f32(bits >> 8u) * (1.0 / 16777216.0); // 2^24
}

/// Jumps `delta` steps ahead without drawing/discarding values (pbrt's `RNG::Advance`).
fn pcg32_advance(rng: ptr<function, Pcg32>, delta: u64) {
    var acc_mult: u64 = 1;
    var acc_plus: u64 = 0;
    var cur_mult: u64 = PCG32_MULTIPLIER;
    var cur_plus: u64 = (*rng).increment;
    var mdelta: u64 = delta;

    while (mdelta > 0) {
        if ((mdelta & 1) != 0) {
            acc_mult = acc_mult * cur_mult;
            acc_plus = acc_plus * cur_mult + cur_plus;
        }
        cur_plus = (cur_mult + 1) * cur_plus;
        cur_mult = cur_mult * cur_mult;
        mdelta = mdelta / 2;
    }
    (*rng).state = acc_mult * (*rng).state + acc_plus;
}

/// SplitMix64's finalizer.
fn mix64(z_in: u64) -> u64 {
    var z = z_in;
    z = (z ^ (z >> 30u)) * u64_from_halves(0xbf58476d, 0x1ce4e5b9);
    z = (z ^ (z >> 27u)) * u64_from_halves(0x94d049bb, 0x133111eb);
    return z ^ (z >> 31u);
}

fn hash_combine(seed: u64, value: u64) -> u64 {
    return mix64(seed + u64_from_halves(0x9e3779b9, 0x7f4a7c15) + value);
}

fn pixel_stream(p: vec2<u32>, base_seed: u64) -> u64 {
    return hash_combine(hash_combine(base_seed, u64(p.x)), u64(p.y));
}

/// Reseeds fully from `(pixel, sample_index, dimension)`, independent of
/// thread/tile/wave — keeps wavefront dispatch order-independent.
fn pcg32_start_pixel_sample(pixel: vec2<u32>, base_seed: u64, sample_index: u32, dimension: u32) -> Pcg32 {
    var rng = pcg32_new(pcg32_default_state(), pixel_stream(pixel, base_seed));
    pcg32_advance(&rng, u64(sample_index) * 65536 + u64(dimension));
    return rng;
}

// Appendix A.5 — Sampling Multidimensional Functions.

const PI: f32 = 3.14159265358979323846;
const INV_PI: f32 = 0.3183098861837907;
const PI_OVER_4: f32 = 0.7853981633974483;
const PI_OVER_2: f32 = 1.5707963267948966;

/// §A.5.1 — Shirley-Chiu concentric mapping to the unit disk.
fn sample_uniform_disk_concentric(u: vec2<f32>) -> vec2<f32> {
    let u_offset = vec2<f32>(2.0 * u.x - 1.0, 2.0 * u.y - 1.0);
    if (u_offset.x == 0.0 && u_offset.y == 0.0) {
        return vec2<f32>(0.0, 0.0);
    }

    var r: f32;
    var theta: f32;
    if (abs(u_offset.x) > abs(u_offset.y)) {
        r = u_offset.x;
        theta = PI_OVER_4 * (u_offset.y / u_offset.x);
    } else {
        r = u_offset.y;
        theta = PI_OVER_2 - PI_OVER_4 * (u_offset.x / u_offset.y);
    }
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

/// §A.5.3 — cosine-weighted hemisphere sampling via Malley's method.
fn sample_cosine_hemisphere(u: vec2<f32>) -> vec3<f32> {
    let d = sample_uniform_disk_concentric(u);
    let z = sqrt(max(0.0, 1.0 - d.x * d.x - d.y * d.y));
    return vec3<f32>(d.x, d.y, z);
}

/// `cos_theta` is `wi.z` in local space.
fn cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    return cos_theta * INV_PI;
}
