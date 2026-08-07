//! Ch 15 — Wavefront rendering on GPUs. Traces rays via wgpu's native
//! acceleration structure (ray queries) rather than a hand-rolled BVH.
//! `Pcg32`/`GpuSpectrum`/etc. come from sampling.wgsl/spectrum.wgsl, which
//! wavefront.rs concatenates ahead of this file into one shader module.
//!
//! Kernel pipeline: `generate_camera_rays` seeds `path_states` and
//! `ray_queue_a` -> `intersect_closest` traces hits into
//! `diffuse_eval_queue` (misses go to `escaped_ray_queue` and pay their film
//! weight directly) -> `shade_and_sample_diffuse` does NEE (enqueues
//! `shadow_queue`) + BSDF sampling (enqueues `ray_queue_b` to continue) ->
//! `intersect_shadow` resolves shadow rays straight to `film_add_sample` ->
//! `accumulate_and_compact` zeroes queue counters between bounces.
//!
//! Host-side orchestration (bind groups, the per-bounce dispatch loop) isn't
//! wired up yet in wavefront.rs.

struct Ray {
    origin: vec3<f32>,
    t_max: f32,
    direction: vec3<f32>,
    _pad: f32,
}

struct WaveConfig {
    samples_per_wave: u32,
    image_width: u32,
    image_height: u32,
    max_depth: u32,
    light_count: u32,
    base_seed_hi: u32,
    base_seed_lo: u32,
    sample_index: u32,
}

// Persistent per-sample state, addressed by wave-slot index. Mirrors
// `wavefront::PathState`. `rng_state`/`rng_increment` are this slot's
// `Pcg32` — reconstruct directly rather than re-deriving from the pixel,
// since `pcg32_advance` already moved it past bounce 0's dimensions.
struct PathState {
    ray: Ray,
    beta: vec4<f32>,
    l: vec4<f32>,
    lambda: vec4<f32>,
    lambda_pdf: vec4<f32>,
    pixel: vec2<u32>,
    depth: u32,
    _pad: u32,
    rng_state: u64,
    rng_increment: u64,
}

// Hit-surface info handed from `intersect_closest` to a material's shade
// kernel. Mirrors `wavefront::MaterialEvalWorkItem`. `primitive_index` lets
// the shade kernel look up `GpuPrimitive` itself, since which fields matter
// is the shade kernel's business, not `intersect_closest`'s.
struct MaterialEvalWorkItem {
    slot: u32,
    primitive_index: u32,
    _pad0: vec2<u32>,
    p: vec3<f32>,
    _pad1: f32,
    n: vec3<f32>,
    _pad2: f32,
    ns: vec3<f32>,
    _pad3: f32,
}

// `_pad` is `array<u32, 3>`, not `vec3<u32>`, wherever it's pure padding:
// `vec3<u32>` has WGSL align 16 (same as `vec3<f32>`) and would grow the
// struct past what bytemuck's `[u32; 3]` (align 4) occupies on the Rust side.
struct ShadowRayWorkItem {
    ray: Ray,
    l_contrib: vec4<f32>,
    slot: u32,
    _pad: array<u32, 3>,
}

struct EscapedRayWorkItem {
    ray: Ray,
    slot: u32,
    _pad: array<u32, 3>,
}

// Per-primitive metadata, indexed by a ray query hit's `instance_custom_data`.
// Mirrors `gpu_accel::GpuPrimitive`. v0: sphere params + diffuse-only material.
struct GpuPrimitive {
    center: vec3<f32>,
    radius: f32,
    material_tag: u32,
    reflectance: GpuSpectrum,
    _pad: array<u32, 3>,
}

// Mirrors `gpu_accel::GpuLight`. v0: `PointLight` is the only variant, so
// unlike `GpuPrimitive` there's no light-type tag yet.
struct GpuLight {
    position: vec3<f32>,
    scale: f32,
    intensity: GpuSpectrum,
}

const MATERIAL_TAG_DIFFUSE: u32 = 0u;

@group(0) @binding(0) var<uniform> wave_config: WaveConfig;
@group(0) @binding(1) var<storage, read_write> path_states: array<PathState>;

@group(0) @binding(2) var<storage, read_write> ray_queue_a: array<u32>;
@group(0) @binding(3) var<storage, read_write> ray_queue_a_count: atomic<u32>;
@group(0) @binding(4) var<storage, read_write> ray_queue_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> ray_queue_b_count: atomic<u32>;

@group(0) @binding(6) var<storage, read_write> diffuse_eval_queue: array<MaterialEvalWorkItem>;
@group(0) @binding(7) var<storage, read_write> diffuse_eval_queue_count: atomic<u32>;

@group(0) @binding(8) var<storage, read_write> shadow_queue: array<ShadowRayWorkItem>;
@group(0) @binding(9) var<storage, read_write> shadow_queue_count: atomic<u32>;

@group(0) @binding(10) var<storage, read_write> escaped_ray_queue: array<EscapedRayWorkItem>;
@group(0) @binding(11) var<storage, read_write> escaped_ray_queue_count: atomic<u32>;

// Requires `Features::SHADER_FLOAT32_ATOMIC`. Flat `FILM_CHANNELS` atomic
// lanes per pixel (r, g, b, weight) — WGSL has no atomic vector type.
@group(0) @binding(12) var<storage, read_write> film: array<atomic<f32>>;

const FILM_CHANNELS: u32 = 4u;

fn film_pixel_index(pixel: vec2<u32>) -> u32 {
    return (pixel.y * wave_config.image_width + pixel.x) * FILM_CHANNELS;
}

/// Accumulates one sample's (r, g, b, weight) contribution into `film`.
/// `weight` is 1.0 exactly once per completed path (color 0), 0.0 for an
/// NEE color contribution mid-path.
fn film_add_sample(pixel: vec2<u32>, rgb: vec3<f32>, weight: f32) {
    let base = film_pixel_index(pixel);
    atomicAdd(&film[base], rgb.x);
    atomicAdd(&film[base + 1u], rgb.y);
    atomicAdd(&film[base + 2u], rgb.z);
    atomicAdd(&film[base + 3u], weight);
}

// One Blas (single-AABB sphere) per primitive, instanced into this Tlas.
@group(0) @binding(13) var scene_tlas: acceleration_structure;
@group(0) @binding(14) var<storage, read> primitives: array<GpuPrimitive>;
// binding 15: spectrum_samples — declared in spectrum.wgsl.
@group(0) @binding(16) var<storage, read> lights: array<GpuLight>;

// Mirrors `gpu_accel::GpuCameraUniform`.
struct CameraUniform {
    camera_from_raster: mat4x4<f32>,
    render_from_camera: mat4x4<f32>,
}
@group(0) @binding(17) var<uniform> camera: CameraUniform;

// --- Ch 3 — Frame (shading-space basis), ported from geometry.rs's `Frame` ---

struct Frame {
    x: vec3<f32>,
    y: vec3<f32>,
    z: vec3<f32>,
}

/// Mirrors `Frame::from_z` (Duff et al.'s branchless construction) — picks
/// an arbitrary `x`/`y` perpendicular to `z`.
fn frame_from_z(z_in: vec3<f32>) -> Frame {
    let z = normalize(z_in);
    let sign = select(-1.0, 1.0, z.z >= 0.0);
    let a = -1.0 / (sign + z.z);
    let b = z.x * z.y * a;
    let x = vec3<f32>(1.0 + sign * z.x * z.x * a, sign * b, -sign * z.x);
    let y = vec3<f32>(b, sign + z.y * z.y * a, -z.y);
    return Frame(x, y, z);
}

fn frame_to_local(f: Frame, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(v, f.x), dot(v, f.y), dot(v, f.z));
}

fn frame_from_local(f: Frame, v: vec3<f32>) -> vec3<f32> {
    return f.x * v.x + f.y * v.y + f.z * v.z;
}

// --- Ch 9 — DiffuseBxDF, ported from bxdf.rs ---

struct BsdfSample {
    f: vec4<f32>,
    wi: vec3<f32>,
    pdf: f32,
}

/// Mirrors `DiffuseBxDF::f`. `wo`/`wi` are in local shading space.
fn diffuse_f(reflectance: vec4<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    if (wo.z * wi.z <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    return reflectance * INV_PI;
}

/// Mirrors `DiffuseBxDF::sample_f`. Always reflection.
fn diffuse_sample_f(reflectance: vec4<f32>, wo: vec3<f32>, u: vec2<f32>) -> BsdfSample {
    var wi = sample_cosine_hemisphere(u);
    if (wo.z < 0.0) {
        wi.z = -wi.z;
    }
    var bs: BsdfSample;
    bs.f = reflectance * INV_PI;
    bs.wi = wi;
    bs.pdf = cosine_hemisphere_pdf(abs(wi.z));
    return bs;
}

// --- Ch 12 — PointLight, ported from light.rs ---

struct LightSample {
    l: vec4<f32>,
    wi: vec3<f32>,
    pdf: f32,
    p_light: vec3<f32>,
}

/// Mirrors `PointLight::sample_li`. `pdf == 0.0` signals "no sample"
/// (`ctx` coincident with the light) — WGSL has no `Option`.
fn point_light_sample_li(light: GpuLight, p_ref: vec3<f32>, lambda: vec4<f32>) -> LightSample {
    var ls: LightSample;
    let d = light.position - p_ref;
    let dist_sq = dot(d, d);
    if (dist_sq == 0.0) {
        ls.pdf = 0.0;
        return ls;
    }
    ls.wi = normalize(d);
    ls.l = spectrum_sample4(light.intensity, lambda) * (light.scale / dist_sq);
    ls.pdf = 1.0;
    ls.p_light = light.position;
    return ls;
}

// --- Ch 13 — shadow/continuation ray spawning, ported from integrator.rs ---

/// Fixed offset along the surface normal to avoid self-intersection ("shadow
/// acne") — v0 has no `Point3fi` error tracking for a precision-correct bound.
const SHADOW_EPSILON: f32 = 1e-3;

/// Mirrors `integrator::offset_ray_origin`.
fn offset_ray_origin(p: vec3<f32>, n: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let sign = select(-1.0, 1.0, dot(n, d) > 0.0);
    return p + n * (SHADOW_EPSILON * sign);
}

// Stand-in for infinity — must stay finite, wgpu's RayDesc rejects non-finite t_max.
const RAY_T_MAX_INFINITY: f32 = 1.0e30;
const RAY_T_MIN_EPSILON: f32 = 1.0e-4;

// Raw RayDesc.flags bits (not predefined WGSL identifiers, unlike RAY_QUERY_INTERSECTION_*).
const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1u;
const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 0x4u;

/// Analytic ray-sphere test confirming a TLAS AABB candidate is a real hit.
/// Mirrors `Sphere::basic_intersect`'s quadratic solve. Negative return means
/// no hit in `[t_min, t_max)`.
fn sphere_hit_t(center: vec3<f32>, radius: f32, origin: vec3<f32>, dir: vec3<f32>, t_min: f32, t_max: f32) -> f32 {
    let o = origin - center;
    let a = dot(dir, dir);
    let b = 2.0 * dot(dir, o);
    let c = dot(o, o) - radius * radius;

    let discriminant = b * b - 4.0 * a * c;
    if (discriminant < 0.0) {
        return -1.0;
    }
    let sq = sqrt(discriminant);
    let t0 = (-b - sq) / (2.0 * a);
    let t1 = (-b + sq) / (2.0 * a);
    if (t0 > t_min && t0 < t_max) {
        return t0;
    }
    if (t1 > t_min && t1 < t_max) {
        return t1;
    }
    return -1.0;
}

// Wave start: one thread per wave slot, populates `path_states` and
// `ray_queue_a`. Sampling order (RNG start -> lambda -> pixel jitter) mirrors
// render.rs's per-sample loop so output matches the CPU path bit-for-bit.
@compute @workgroup_size(64, 1, 1)
fn generate_camera_rays(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot >= wave_config.samples_per_wave) {
        return;
    }

    let pixel = vec2<u32>(slot % wave_config.image_width, slot / wave_config.image_width);
    let base_seed = u64_from_halves(wave_config.base_seed_hi, wave_config.base_seed_lo);
    var rng = pcg32_start_pixel_sample(pixel, base_seed, wave_config.sample_index, 0u);

    let lambda_u = pcg32_uniform_f32(&rng);
    let swl = sample_wavelengths_uniform(lambda_u, LAMBDA_MIN, LAMBDA_MAX);

    let jitter = vec2<f32>(pcg32_uniform_f32(&rng), pcg32_uniform_f32(&rng));
    let p_film = vec2<f32>(f32(pixel.x), f32(pixel.y)) + jitter;

    let p_camera4 = camera.camera_from_raster * vec4<f32>(p_film.x, p_film.y, 0.0, 1.0);
    let p_camera = p_camera4.xyz / p_camera4.w;
    let dir_camera = normalize(p_camera);

    let origin4 = camera.render_from_camera * vec4<f32>(0.0, 0.0, 0.0, 1.0);
    let origin_render = origin4.xyz / origin4.w;
    let dir_render = normalize((camera.render_from_camera * vec4<f32>(dir_camera, 0.0)).xyz);

    var path: PathState;
    path.ray = Ray(origin_render, RAY_T_MAX_INFINITY, dir_render, 0.0);
    path.beta = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    path.l = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    path.lambda = swl.lambda;
    path.lambda_pdf = swl.pdf;
    path.pixel = pixel;
    path.depth = 0u;
    path.rng_state = rng.state;
    path.rng_increment = rng.increment;
    path_states[slot] = path;

    let index = atomicAdd(&ray_queue_a_count, 1u);
    ray_queue_a[index] = slot;
}

// Traces the current bounce's ray queue against `scene_tlas`. Primitives are
// AABB-only (spheres), so every candidate needs an explicit analytic confirm
// via `sphere_hit_t` — no built-in triangle test to fall back on. On hit,
// enqueues to the material's eval queue; on miss, pays the film weight
// directly (a miss is terminal, nothing else revisits it).
@compute @workgroup_size(64, 1, 1)
fn intersect_closest(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= atomicLoad(&ray_queue_a_count)) {
        return;
    }
    let slot = ray_queue_a[index];
    let path = path_states[slot];

    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        scene_tlas,
        RayDesc(0u, 0xffu, RAY_T_MIN_EPSILON, path.ray.t_max, path.ray.origin, path.ray.direction),
    );
    loop {
        if (!rayQueryProceed(&rq)) {
            break;
        }
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if (candidate.kind == RAY_QUERY_INTERSECTION_AABB) {
            let prim = primitives[candidate.instance_custom_data];
            let t_hit = sphere_hit_t(
                prim.center, prim.radius, path.ray.origin, path.ray.direction, RAY_T_MIN_EPSILON, path.ray.t_max,
            );
            if (t_hit >= 0.0) {
                rayQueryGenerateIntersection(&rq, t_hit);
            }
        }
    }

    let committed = rayQueryGetCommittedIntersection(&rq);
    if (committed.kind == RAY_QUERY_INTERSECTION_NONE) {
        var esc: EscapedRayWorkItem;
        esc.ray = path.ray;
        esc.slot = slot;
        let esc_index = atomicAdd(&escaped_ray_queue_count, 1u);
        escaped_ray_queue[esc_index] = esc;

        film_add_sample(path.pixel, vec3<f32>(0.0, 0.0, 0.0), 1.0);
        return;
    }

    let prim = primitives[committed.instance_custom_data];
    let p_hit = path.ray.origin + committed.t * path.ray.direction;
    let n_hit = normalize(p_hit - prim.center);

    var item: MaterialEvalWorkItem;
    item.slot = slot;
    item.primitive_index = committed.instance_custom_data;
    item.p = p_hit;
    item.n = n_hit;
    item.ns = n_hit;

    // v0: only MATERIAL_TAG_DIFFUSE exists.
    let item_index = atomicAdd(&diffuse_eval_queue_count, 1u);
    diffuse_eval_queue[item_index] = item;
}

// One entry point per material type (currently just diffuse, since WGSL has
// no generics to dispatch per-type the way pbrt's C++ does). Evaluates
// `DiffuseBxDF`, does NEE (uniform light sampling) + BSDF sampling, and
// enqueues a shadow ray plus, if the path continues, the next bounce's ray.
// Mirrors `SimplePathIntegrator::li`'s per-bounce loop body, including its
// depth-gate-before-NEE ordering.
@compute @workgroup_size(64, 1, 1)
fn shade_and_sample_diffuse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= atomicLoad(&diffuse_eval_queue_count)) {
        return;
    }
    let item = diffuse_eval_queue[index];
    let slot = item.slot;
    var path = path_states[slot];

    if (path.depth >= wave_config.max_depth) {
        film_add_sample(path.pixel, vec3<f32>(0.0, 0.0, 0.0), 1.0);
        return;
    }
    path.depth = path.depth + 1u;

    var rng: Pcg32;
    rng.state = path.rng_state;
    rng.increment = path.rng_increment;

    let prim = primitives[item.primitive_index];
    let reflectance = spectrum_sample4(prim.reflectance, path.lambda);

    let frame = frame_from_z(item.ns);
    let wo = frame_to_local(frame, -path.ray.direction);

    // --- Next-event estimation: one uniformly-chosen light, one shadow ray. ---
    if (wave_config.light_count > 0u) {
        let light_u = pcg32_uniform_f32(&rng);
        let light_index = min(u32(light_u * f32(wave_config.light_count)), wave_config.light_count - 1u);
        let light_pmf = 1.0 / f32(wave_config.light_count);

        let ls = point_light_sample_li(lights[light_index], item.p, path.lambda);
        if (ls.pdf > 0.0 && any(ls.l > vec4<f32>(0.0, 0.0, 0.0, 0.0))) {
            let wi = frame_to_local(frame, ls.wi);
            let f = diffuse_f(reflectance, wo, wi) * abs(dot(ls.wi, item.ns));
            if (any(f > vec4<f32>(0.0, 0.0, 0.0, 0.0))) {
                let origin = offset_ray_origin(item.p, item.ns, ls.wi);
                let l_contrib = path.beta * f * (ls.l / (light_pmf * ls.pdf));

                var shadow_item: ShadowRayWorkItem;
                shadow_item.ray = Ray(origin, 1.0 - SHADOW_EPSILON, ls.p_light - origin, 0.0);
                shadow_item.l_contrib = vec4<f32>(pixel_sensor_to_rgb(l_contrib, path.lambda, path.lambda_pdf), 0.0);
                shadow_item.slot = slot;
                let shadow_index = atomicAdd(&shadow_queue_count, 1u);
                shadow_queue[shadow_index] = shadow_item;
            }
        }
    }

    // --- BSDF sampling: continue the path, or terminate it here. ---
    let uc = pcg32_uniform_f32(&rng);
    let u2 = vec2<f32>(pcg32_uniform_f32(&rng), pcg32_uniform_f32(&rng));
    let bs = diffuse_sample_f(reflectance, wo, u2);

    path.rng_state = rng.state;
    path.rng_increment = rng.increment;

    if (bs.pdf <= 0.0 || !any(bs.f > vec4<f32>(0.0, 0.0, 0.0, 0.0)) || bs.wi.z == 0.0) {
        film_add_sample(path.pixel, vec3<f32>(0.0, 0.0, 0.0), 1.0);
        return;
    }

    let wi_render = frame_from_local(frame, bs.wi);
    let cos_theta = abs(dot(wi_render, item.ns));
    path.beta = path.beta * bs.f * (cos_theta / bs.pdf);

    if (!any(path.beta > vec4<f32>(0.0, 0.0, 0.0, 0.0))) {
        film_add_sample(path.pixel, vec3<f32>(0.0, 0.0, 0.0), 1.0);
        return;
    }

    path.ray = Ray(offset_ray_origin(item.p, item.ns, wi_render), RAY_T_MAX_INFINITY, wi_render, 0.0);
    path_states[slot] = path;
    let ray_index = atomicAdd(&ray_queue_b_count, 1u);
    ray_queue_b[ray_index] = slot;
}

// Any-hit shadow test: same `scene_tlas`, but `RAY_FLAG_TERMINATE_ON_FIRST_HIT`
// instead of tracing to the closest hit. Unoccluded rays pay `film_add_sample`
// directly — no separate downstream queue needed.
@compute @workgroup_size(64, 1, 1)
fn intersect_shadow(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= atomicLoad(&shadow_queue_count)) {
        return;
    }
    let item = shadow_queue[index];

    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        scene_tlas,
        RayDesc(
            RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE,
            0xffu,
            RAY_T_MIN_EPSILON,
            item.ray.t_max,
            item.ray.origin,
            item.ray.direction,
        ),
    );
    loop {
        if (!rayQueryProceed(&rq)) {
            break;
        }
        let candidate = rayQueryGetCandidateIntersection(&rq);
        if (candidate.kind == RAY_QUERY_INTERSECTION_AABB) {
            let prim = primitives[candidate.instance_custom_data];
            let t_hit = sphere_hit_t(
                prim.center, prim.radius, item.ray.origin, item.ray.direction, RAY_T_MIN_EPSILON, item.ray.t_max,
            );
            if (t_hit >= 0.0) {
                rayQueryGenerateIntersection(&rq, t_hit);
            }
        }
    }

    let committed = rayQueryGetCommittedIntersection(&rq);
    if (committed.kind == RAY_QUERY_INTERSECTION_NONE) {
        let pixel = path_states[item.slot].pixel;
        film_add_sample(pixel, item.l_contrib.xyz, 0.0);
    }
}

// Zeroes the counters this bounce fully drained, readying them for the next
// bounce/wave. Single-invocation kernel — nothing here to parallelize over.
//
// Deliberately does NOT reset `ray_queue_b_count`: it's the count
// `shade_and_sample_diffuse` just wrote this bounce, which next bounce's
// `intersect_closest` still needs to read (ping-pong bind groups swap it to
// "ray_queue_a" next bounce). Zeroing it here would drop every continuation
// ray before anything consumes them.
@compute @workgroup_size(1, 1, 1)
fn accumulate_and_compact(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) {
        return;
    }
    atomicStore(&ray_queue_a_count, 0u);
    atomicStore(&diffuse_eval_queue_count, 0u);
    atomicStore(&shadow_queue_count, 0u);
    atomicStore(&escaped_ray_queue_count, 0u);
}
