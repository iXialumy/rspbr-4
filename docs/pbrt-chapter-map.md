# pbrt-v4 Chapter Map

Tracks how closely `rspbr` follows each chapter of *Physically Based Rendering* (4th ed.)
given our constraints: one integrator, GPU execution via wgpu + WGSL, idiomatic Rust host code.

Status legend:
- ✅ **Follow** — port as described, no structural change
- ⚠️ **Adapt** — same goal, different mechanism (noted below)
- 🔻 **Narrow** — implement a reduced subset for v1
- ⏭️ **Defer** — real feature, deliberately postponed to a later phase
- ⛔ **Skip** — out of scope for this project (read for understanding only)

Progress: check the box once the chapter's implementation is merged and matches (or
deliberately deviates from, per the note) the plan below.

**Chapter numbers below were verified against the pbrt-v4 book's actual table of
contents at pbr-book.org/4ed/contents** (an earlier version of this doc had several
wrong — notably Sampler was misplaced near Ch 2, and a "Ch 14 — Bidirectional
Methods" was listed that doesn't exist in the printed 4th edition: BDPT/MLT/SPPM were
dropped from the book and only survive as an online supplement).

## Working philosophy: v0 vertical slice, interface-first

Rather than going chapter-by-chapter to full depth before moving on, v0's goal is a
barely-working render through every stage of the pipeline, built on the *real* pbrt
interfaces (translated to Rust traits) with exactly one narrow, simple implementation
behind each. Depth (more samplers, more shapes, more lights, BVH, MIS, ...) gets added
later as new `impl`s slotted behind the same interface — not as a rework.

### v0 milestones

- [x] **Step 0 — Ch 2 + Appendix A: `Rng`** — PCG32 wrapper, sanity-checked. Done.
- [x] **Step 1 — Ch 5 §5.1/§5.4: `Camera` + `Film`** — Camera interface, Perspective
      only (no lens, no ray differentials, no time sampling). Film interface, box
      filter only (no §5.4.3 reconstruction-filter importance sampling yet).
- [x] **Step 2 — Ch 6 §6.1/§6.2: `Shape`** — Shape interface, Sphere only.
- [x] **Step 3 — Ch 7 §7.1/§7.2: `Primitive`** — Primitive interface (Shape + Material
      binding). "Aggregate" = flat linear scan for now — same interface a real BVH
      fills in later, so swapping it in later doesn't touch anything above it.
- [x] **Step 4 — Ch 8 §8.3/§8.4: `Sampler`** — Sampler interface, `IndependentSampler`
      only (wraps the `Rng` from Step 0).
- [x] **Step 5 — Ch 9 §9.1/§9.2: `BSDF`** — BSDF interface, Diffuse (Lambertian) only.
- [x] **Step 6 — Ch 12 §12.1/§12.2: `Light`** — Light interface, `PointLight` only.
      Done. Also pulled §4.5's `Spectrum`/`SampledWavelengths` forward from a stub
      to a real implementation (`Spectrum` trait + `ConstantSpectrum`) rather than
      have `PointLight::intensity` narrow to a bare `SampledSpectrum` and need a
      refactor later.
- [ ] **Step 7 — Ch 13: `Integrator`** — the one integrator. First cut: direct
      lighting only (sample one light, one shadow ray, no bounce recursion) behind
      the same interface slot the full multi-bounce path tracer fills in later.

Only after Step 7 produces an actual image do we circle back and deepen each
interface: triangle meshes + BVH, more lights/materials, `StratifiedSampler`, MIS,
Russian roulette, multi-bounce paths, etc.

## Part I — Foundations

- [ ] Ch 1 — Introduction — ✅ Follow (no code)
- [x] Ch 2 — Monte Carlo Integration — ✅ Follow
  - Note: implement once as a host-side Rust module with unit tests, then port to WGSL.
    Rust version becomes the correctness oracle for later sampling code.
- [ ] Ch 3 — Geometry and Transformations — ✅ Follow
  - Note: pbrt's `Vector3<T>` is generic (Float/Int) via C++ templates. WGSL has no
    generics — GPU side commits to concrete `f32`/`vec3<f32>` from the start.
- [ ] Ch 4 — Radiometry, Spectra, and Color — ✅ Follow
  - Note: `SampledSpectrum` (hero-wavelength, 4 samples) maps directly to `vec4<f32>`.
  - Note: `Spectrum`/`SampledWavelengths` (§4.5) pulled forward and implemented during
    v0 Step 6, to unblock `PointLight::intensity` without narrowing it. Currently
    just the trait/struct shape plus `ConstantSpectrum` — `DenselySampledSpectrum`/
    `PiecewiseLinearSpectrum`/`BlackbodySpectrum` slot in later behind the same
    `Spectrum` trait. RGB-to-spectrum types (`RGBAlbedoSpectrum` et al.) need the
    Jakob–Hanika coefficient table this repo doesn't have — deferred as a genuinely
    separate, data-dependent subsystem, not a narrowing that costs a refactor.

## Part II — Scene Representation

- [x] Ch 5 — Cameras and Film — ⚠️ Adapt **(v0 Step 1)**
  - Note: Film's filtered pixel reconstruction (§5.4.3) assumes sequential
    single-threaded splatting. On GPU, concurrent threads can hit overlapping
    pixels — needs atomic accumulation (atomic storage buffers) or a separate
    splat/resolve pass. v0's CPU path sidesteps this entirely: one thread per
    pixel, one sample per `generate_ray` call, no cross-thread contention yet.
  - **Film accumulation decision (resolved and GPU-verified 2026-08-07): real
    atomic `f32` add, not a fixed-point `i32` emulation or splat/resolve
    pass.** Core WGSL has no `atomic<f32>` — but pbrt itself never has this
    problem either, since CUDA's `atomicAdd(float*, float)` is a native
    hardware intrinsic; wgpu 30 exposes the equivalent via
    `Features::SHADER_FLOAT32_ATOMIC` (Vulkan via `VK_EXT_shader_atomic_float`,
    also Metal — requested in `gpu.rs` alongside `EXPERIMENTAL_RAY_QUERY`/
    `SHADER_INT64`). `shaders/wavefront.wgsl`'s `film` buffer is
    `array<atomic<f32>>`, flat 4 lanes (r/g/b/weight) per pixel — WGSL has no
    atomic vector type, same per-scalar granularity CUDA's own `atomicAdd`
    works at — with a `film_add_sample` helper wrapping the four
    `atomicAdd`s. GPU-verified via the same `wavefront_shader_compiles_on_gpu`
    test as the RNG decision; compiled clean on the first try, no naga quirks
    this time.
  - Note: restrict to one camera model (perspective, §5.2.2) for v1.
- [x] Ch 6 — Shapes — 🔻 Narrow **(v0 Step 2)**
  - Note: sphere only for v0 (§6.2); triangle meshes (§6.5) come back once the
    pipeline works end to end. Skip the rest of the shape zoo (cylinders, disks,
    bilinear patches, curves) unless there's a specific need.
- [x] Ch 7 — Primitives and Intersection Acceleration — ⚠️ Adapt **(v0 Step 3)**
  - Note: pbrt's BVH traversal (§7.3) is recursive-pointer based; WGSL has no
    recursion, so traversal must be a stackless or fixed-stack loop over a flat node
    buffer. v0 uses a flat linear-scan aggregate instead — same `Primitive`/
    aggregate interface a real BVH fills in later.
  - **Traversal decision (resolved 2026-08-07): wgpu native `RAY_QUERY`**, not a
    hand-rolled WGSL BVH loop — stays close to pbrt's own hardware-accelerated
    (OptiX) design rather than reimplementing BVH traversal by hand. Required
    bumping `wgpu` from `0.20` to `30` (`Cargo.toml`): the pinned 0.20.1 only had
    the `RAY_QUERY`/`RAY_TRACING_ACCELERATION_STRUCTURE` feature *bits*, not the
    `Device::create_blas`/`create_tlas` host API, which lands much later. wgpu 30
    unifies the feature under `Features::EXPERIMENTAL_RAY_QUERY` (native-only,
    Vulkan-only) and additionally gates it behind
    `DeviceDescriptor::experimental_features`.
  - **GPU scaffolding (`rspbr-core/src/gpu_accel.rs`, mirrored in
    `shaders/wavefront.wgsl`):** one `Blas` per primitive — v0: a single AABB
    per sphere (wgpu's AABB/procedural geometry support means `Sphere` doesn't
    need tessellating into triangles, the same analytic-intersection freedom
    pbrt gets from OptiX custom intersection programs) — instanced into one
    shared `Tlas`. `TlasInstance::custom_data` carries the primitive's index,
    which `intersect_closest` uses to look up a `GpuPrimitive` metadata record
    (shape params + material tag/params) after a hit — pbrt's shader-binding-table
    role. Every kernel's ray query calls (`rayQueryInitialize`/`rayQueryProceed`/
    `rayQueryGenerateIntersection`/`rayQueryGetCommittedIntersection`, including
    confirming a candidate AABB hit against the analytic sphere via
    `sphere_hit_t`) are real, GPU-verified code — see Ch 15's entry. **The
    acceleration structure build itself is also resolved (2026-08-07)**:
    `SceneAccelerationStructure::build` issues the actual
    `CommandEncoder::build_acceleration_structures` call (BLASes then the
    shared TLAS, one submission); `gpu_accel::GpuScene::from_scene` is the one
    call a host makes to go from a `Scene` to a built, dispatch-ready GPU
    scene (acceleration structure + camera uniform).
  - **Scene bridging (resolved in part, 2026-08-07): `Shape`/`Material` are now
    Rust `enum`s, not `dyn Trait`** (`shapes.rs`, `material.rs`). pbrt's own
    answer to "how do you get GPU buffers out of a polymorphic scene" is that
    it doesn't reflect on already-built CPU objects at all — `TaggedPointer` is
    a tagged union (type index + pointer), so both CPU dispatch (`Dispatch`'s
    switch) and GPU buffer construction read the same introspectable data;
    `ParsedScene` (pre-polymorphic parameter data) feeds CPU and GPU scene
    construction as siblings, not parent/child. A Rust `enum` + `match` gives
    the same two things `TaggedPointer` does (dispatch and introspection) that
    `dyn Trait` alone can't — same pattern already planned for `BxDF` (Ch 9),
    now applied to `Shape`/`Material` specifically because `gpu_accel.rs` needs
    to read a primitive's concrete shape/material data back out.
  - **Fully resolved (2026-08-07): `Primitive` and `Spectrum` also converted
    to `enum`s** (`accel.rs`, `spectrum.rs`), same reasoning as `Shape`/
    `Material` above — real pbrt's `Spectrum` is itself a small, closed
    `TaggedPointer` set (`Constant`/`DenselySampled`/`PiecewiseLinear`/
    `Blackbody`/three `RGB*` spectra), so this was the same fix one layer
    down, not a new decision. `gpu_accel.rs::SceneAccelerationStructure::from_scene`
    now reads an actual `Scene` — recurses `Primitive::Aggregate`, reads each
    `Primitive::Geometric`'s `Shape`/`Material` — instead of taking a plain
    `GpuPrimitiveDesc` list.
  - **`Spectrum::PiecewiseLinear` on the GPU (resolved 2026-08-07)**: every
    `Spectrum::PiecewiseLinear` a scene references (material reflectance,
    light intensity) is uploaded into one shared `spectrum_samples` pool of
    `(lambda, value)` pairs; `GpuSpectrum` (embedded in `GpuPrimitive`/
    `GpuLight`) is a tag plus an offset/count into it — or, for `Constant`,
    just a scalar, no pool entry at all. `shaders/spectrum.wgsl`'s
    `spectrum_eval` mirrors `Spectrum::eval` (including
    `PiecewiseLinearSpectrum::eval`'s interval search) exactly, so
    `shade_and_sample_diffuse` samples real reflectance/intensity at the
    path's 4 hero wavelengths on the GPU — the same spectral behavior the CPU
    path has, not a precomputed RGB reduction. `Light` (`light.rs`) was
    converted to an `enum` alongside this, same reasoning as `Shape`/
    `Material`/`Primitive`/`Spectrum` above: `gpu_accel.rs` needs to read a
    light's concrete position/intensity/scale back out.
- [x] Ch 8 — Sampling and Reconstruction — ⚠️ Adapt **(v0 Step 4)**
  - Note: §8.3 Sampler interface, §8.4 `IndependentSampler` only for v0 (wraps the
    `Rng` from Ch 2). Stratified/Halton/Sobol' samplers (§8.5–§8.7) deferred.
  - **Planned divergence (post-v0):** pbrt's `Sampler` interface bakes in a single
    fixed `samples_per_pixel` used uniformly across the whole image — no per-pixel
    variation. Intent here is to diverge from that once the integrator (Step 7)
    exists: adaptive per-pixel sample counts driven by accumulated variance/energy
    (read from `Film`, which already holds per-pixel running state), instead of
    firefly clamping. Goal is better caustics/fireflies handling without the bias
    clamping introduces. v0 Step 4 stays interface-faithful (fixed count); this is
    a deliberate widening of the `Sampler`/render-loop architecture to revisit
    afterward, not part of v0.
  - **GPU RNG decision (resolved 2026-08-07): real 64-bit PCG32 state, not an
    emulated `u32` pair.** pbrt itself never has a "GPU RNG problem" — its
    `RNG` class (pbrt.h) is ordinary `PBRT_CPU_GPU` C++, compiled once for CPU
    and once for GPU (CUDA/OptiX) from the same source, with real `uint64_t`
    state on both sides. wgpu 30 exposes the equivalent via
    `Features::SHADER_INT64` (requested in `gpu.rs` alongside
    `EXPERIMENTAL_RAY_QUERY`), so `shaders/sampling.wgsl` ports pbrt's actual
    PCG32 (verified bit-for-bit equivalent to `rand_pcg::Lcg64Xsh32`, which
    `sampling.rs`'s `Rng` already wraps, by expanding both implementations'
    seeding/step/advance math by hand) instead of a 32-bit-pair emulation.
    `wavefront::PathState`'s `rng_state`/`rng_increment` are real `u64`.
    naga's WGSL frontend parses `u64`/`i64` with no `enable` directive needed
    (confirmed against naga's enable-extension list — no 64-bit-integer entry
    exists); the one known compiler issue in this area (gfx-rs/wgpu#6081) is a
    DX12/HLSL backend failure, off this project's path since `RAY_QUERY`
    already forces Vulkan.
  - **GPU-verified (2026-08-07)**, not just reasoned from documentation: a
    `#[ignore]`d test (`wavefront::tests::wavefront_shader_compiles_on_gpu`,
    `cargo test -p rspbr-core -- --ignored`) creates a real `GpuContext` and
    compiles the concatenated sampling.wgsl + wavefront.wgsl on actual
    hardware (AMD/RADV). It caught two real bugs static reasoning didn't
    predict — both documented in sampling.wgsl's header — before passing:
    naga rejects 64-bit literals >= 2^63 even as an explicit `u64`
    (gfx-rs/wgpu#6615), and WGSL doesn't implicitly widen a `u32`-suffixed
    literal to `u64` in arithmetic (`mdelta / 2u` was a type error; `mdelta /
    2` isn't). The test is `#[ignore]`d so a GPU-less `cargo test` still
    passes — run it explicitly when touching these shaders again.

## Part III — Reflection and Materials

- [x] Ch 9 — Reflection Models — ⚠️ Adapt **(v0 Step 5; Conductor/Dielectric added 2026-08-07)**
  - Note: pbrt's `TaggedPointer` polymorphism → Rust `enum` (host) + integer-tag
    `switch` (WGSL) once there's more than one BxDF; for v0, a single Diffuse
    (§9.2) implementation behind a `Bsdf` trait/interface is enough. Same dispatch
    pattern will apply to Ch 10 and Ch 12 once they grow multiple implementations.
  - Note (2026-08-07): `ConductorBxDF`/`DielectricBxDF` (§9.5/§9.6) added, CPU
    (`bxdf.rs`) and GPU (`shaders/wavefront.wgsl`) both, narrowed to the
    perfectly smooth case — no `TrowbridgeReitzDistribution` roughness yet, so
    these are a mirror and clear glass, not brushed metal or frosted glass.
    Both are delta distributions (`f`/`pdf` are 0, all weight in `sample_f`),
    so neither participates in NEE — matches pbrt's `EffectivelySmooth` skip.
    Wiring this up surfaced a real GPU-only bug: a path surviving to the
    wave's last configured bounce without terminating (common for a
    conductor's near-total reflectance or a non-absorptive dielectric) never
    had its film weight paid, since weight was only credited at explicit
    termination points and the "ran out of bounce budget while still alive"
    case had none. Fixed in all three `shade_and_sample_*` kernels (the
    existing diffuse one had the same latent bug, just rarely visible since
    diffuse albedo < 1 usually terminates a path before max_depth).
- [ ] Ch 10 — Textures and Materials — ⚠️ Adapt
  - Note: same dispatch pattern as Ch 9. Image textures actually get simpler on
    GPU — `texture_2d` + hardware sampling replaces pbrt's own filtering/mipmap code.
- [ ] Ch 11 — Volume Scattering — ⏭️ Defer
  - Note: heterogeneous/grid media with delta tracking needs substantial extra
    machinery (majorant grids, large buffers). Defer entirely, or restrict to
    homogeneous media only if needed earlier than expected.

## Part IV — Light Transport

- [x] Ch 12 — Light Sources — ⚠️ Adapt **(v0 Step 6)**
  - Note: §12.1 Light interface, §12.2 `PointLight` only for v0. Area/infinite
    lights (§12.4, §12.5) deferred.
  - Note: pbrt's `LightSampleContext`/`SurfaceInteraction` use `Point3fi`
    (interval-valued, error-tracked position) so shadow/bounce ray origins can be
    offset by a precision-correct amount (`OffsetRayOrigin`, §6.8) instead of a
    fixed epsilon. v0 narrows this to plain `Point3` everywhere, matching the rest
    of the v0 `SurfaceInteraction`. Revisit once Step 7's shadow rays exist and
    self-intersection ("shadow acne") shows up — see the `Point3fi` open decision
    below.
- [ ] Ch 13 — Light Transport I: Surface Reflection — ⚠️ Adapt **(v0 Step 7 — the integrator)**
  - Note: this is the one integrator we build — equivalent to pbrt's `PathIntegrator`
    (unidirectional, next-event estimation + MIS + Russian roulette, once fully
    deepened). v0 first cut: direct lighting only, no bounce recursion.
  - Structural change: pbrt expresses this as one recursive `Li()` call. We express
    the same logic as a sequence of wavefront kernels operating over queues:
    generate camera rays → intersect → shade/sample BSDF → trace shadow rays →
    accumulate → repeat per bounce.
  - **GPU kernel bodies (resolved 2026-08-07)**: `shaders/wavefront.wgsl`'s five
    kernels are real logic now, GPU-compiled and validated (not stubs) —
    `generate_camera_rays` ports `PerspectiveCamera::generate_ray` (via a new
    `CameraUniform`, `gpu_accel::GpuCameraUniform`) with the exact CPU RNG/
    wavelength/jitter draw order; `intersect_closest`/`intersect_shadow` port
    `NaiveAggregate::intersect`/`intersect_p` via `ray_query` + an analytic
    `sphere_hit_t` confirm (AABB geometry has no built-in triangle test);
    `shade_and_sample_diffuse` ports `SimplePathIntegrator::li`'s one-bounce
    body (`Frame`/`DiffuseBxDF` from Ch 9, `PointLight::sample_li` from Ch 12,
    `offset_ray_origin`/`SHADOW_EPSILON` from Ch 13, all ported to
    `wavefront.wgsl` directly rather than split into separate `.wgsl` files —
    see that file's header comment) including its depth-gate-before-NEE
    ordering. One real, documented deviation from pbrt's split: there's no
    separate "unoccluded shadow contribution" queue between `intersect_shadow`
    and `accumulate_and_compact` — `intersect_shadow` calls `film_add_sample`
    directly the moment it confirms unoccluded, since this project's atomic-`f32`
    film (Ch 5) doesn't have the thread-safety constraint that split exists to
    work around in pbrt's real `Film::AddSample`. `accumulate_and_compact`'s
    role shrank to what its name's second half describes: a single-invocation
    kernel zeroing every queue's atomic counter between waves/bounces.
- [ ] Ch 14 — Light Transport II: Volume Rendering — ⏭️ Defer
  - Note: `VolPathIntegrator` extends `PathIntegrator` — natural phase 2 once Ch 11
    volumes exist. Not a separate integrator, so doesn't violate the "one integrator"
    constraint.
- [ ] Ch 15 — Wavefront Rendering on GPUs — ⚠️ Adapt **(read early, not last)**
  - Note: **pull this chapter forward.** It's pbrt's own CUDA/OptiX answer to nearly
    every divergence above (SOA layout, queue-based dispatch, GPU-friendly
    polymorphism). Read it alongside Ch 5–13 as each GPU-specific fork comes up,
    not after finishing the rest of the book in order.
  - **Design stance: stay close to pbrt's real GPU architecture wherever wgpu/WGSL
    actually allow it** — diverge only where the API genuinely forces it (no
    recursion, no generics/metaprogramming), not for scaffolding convenience.
    Confirmed choices below over the initially-simpler stub:
  - **Kernel plan (`rspbr-core/src/wavefront.rs`, `shaders/wavefront.wgsl`):**
    - State: `PathState` is a flat, persistent array addressed by **wave-slot
      index**, sized to `samples_per_wave` — decoupled from `width * height`,
      matching pbrt's real "samples processed per pass" model rather than one
      slot per pixel. This is what lets a wave be smaller than the image (bounded
      GPU memory) and is also the buffer-sizing prerequisite for the post-v0
      adaptive-per-pixel-sampling goal already on the open-decisions list (Ch 8) —
      that decision doesn't get revisited here, but this scaffold no longer
      blocks it.
    - Ray queues are **ping-ponged**, not compacted in place: `ray_queue_a`/
      `ray_queue_b` hold wave-slot indices with an active ray this bounce,
      swapping roles each bounce (pbrt's `currentRayQueue`/`nextRayQueue`). No
      WGSL/wgpu obstacle to this, so it's built as pbrt does it rather than as a
      single-buffer compaction shortcut.
    - Host-side Rust drives the per-bounce loop (`max_depth` iterations), one
      command buffer each — WGSL has no recursion, so pbrt's recursive `Li()`
      becomes a sequence of dispatches instead of a call stack.
    - Kernels per bounce: `generate_camera_rays` (wave start only, populates
      `ray_queue_a`) → `intersect_closest` (flat linear-scan aggregate, same
      narrowing as CPU `NaiveAggregate`; hits fan out into one
      `MaterialEvalQueue` per material type, misses go to `escaped_ray_queue`) →
      one **`shade_and_sample_<material>` kernel per material type** (BSDF eval +
      NEE + BSDF-sample; writes a shadow ray and, if the path continues, the next
      bounce's ray into `ray_queue_b`) → `intersect_shadow` (any-hit) →
      `accumulate_and_compact` (atomic-add unoccluded shadow contributions into
      the film buffer; ping-pong queues swap for the next bounce).
    - Material dispatch is **built now, even with one material**: pbrt generates
      one GPU kernel per material type via C++ template metaprogramming
      (`ForEachType` over a `MaterialEvalQueue`); WGSL has no generics to
      generate that from, so it's one hand-written WGSL entry point per type
      instead (currently just `shade_and_sample_diffuse`) plus a real per-tag
      queue/buffer. Adding material #2 means adding another entry point + queue
      buffer, not restructuring the dispatch. (Deliberately more machinery than
      Ch 9's BxDF dispatch, which still uses a single-kernel `switch` — that
      decision stands for in-kernel BxDF selection; this is the outer
      material-type fan-out pbrt itself keeps as separate kernels.)
    - `EscapedRayQueue` exists as a real (if currently unconsumed) queue: v0 has
      no infinite lights (cut as a whole missing subsystem, same as area lights
      before `PointLight`), so nothing reads it yet, but the queue itself is
      built now for structural fidelity rather than added later.
    - Queues: `atomicAdd` on a `u32` counter buffer per queue for append, reset
      host-side between dispatches.
    - The CPU `SimplePathIntegrator::li` stays the correctness oracle each kernel
      is validated against, same role Ch 2's Monte Carlo module already plays.
    - **Kernel bodies are real now (resolved 2026-08-07)** — see Ch 13's entry
      for the port details.
    - **Host-side dispatch loop and bind groups (resolved 2026-08-07)**:
      `wavefront::WavefrontPipelines` now builds one *explicit* shared
      `BindGroupLayout`/`PipelineLayout` (18 entries, matching
      shaders/wavefront.wgsl's bindings 0–17) instead of deriving an implicit
      per-kernel layout — required so the same layout can back two different
      `BindGroup`s. `wavefront::WavefrontBindGroups` builds exactly those two
      (`even`/`odd`), differing only in which physical `RayQueue` (`ray_queue_a`
      vs `ray_queue_b`) is bound at slots 2–5: WGSL bindings are static, so
      "read from whichever queue is current *this* bounce" has to be a
      bind-group swap, not a buffer-role rename. `WavefrontState::dispatch_wave`
      runs `generate_camera_rays` once (always under `bind_groups.even`, since
      that's what it populates) then `max_depth` bounces of `intersect_closest`
      -> `shade_and_sample_diffuse` -> `intersect_shadow` -> `accumulate_and_compact`,
      alternating `bind_groups.for_bounce(bounce)`; every kernel dispatches
      `ceil(samples_per_wave / 64)` workgroups unconditionally and bounds-checks
      itself via `atomicLoad` in-shader, so there's no host/device sync point
      between bounces to size each dispatch exactly. `gpu_accel::GpuScene::from_scene`
      is the one call that takes a `Scene` all the way to a built,
      dispatch-ready GPU scene (this is also where `SceneAccelerationStructure::build`'s
      `CommandEncoder::build_acceleration_structures` call finally lives).
    - **`accumulate_and_compact` only resets the *current* ray queue's count,
      never the *next* one** — a correctness requirement the ping-pong bind
      groups make non-obvious: `shade_and_sample_diffuse` just finished
      writing this bounce's continuation rays into what's bound as
      "ray_queue_b" this bounce; resetting its count in the same bounce's
      `accumulate_and_compact` would erase them before next bounce's
      `intersect_closest` (where that same physical buffer becomes
      "ray_queue_a") ever reads them. GPU-verified via a second ignored test
      (`wavefront_dispatch_wave_runs_without_validation_errors`) that runs a
      real tiny scene through `GpuScene::from_scene` + one `dispatch_wave`
      and checks the film buffer's total accumulated weight equals the wave's
      sample count exactly — catching an off-by-one in this bookkeeping that
      a shader-compile-only check can't.
    - **Two more real bugs this second test caught, neither guessable from
      documentation**: (1) WGSL's `vecN<u32>` has the *same* 16-byte base
      alignment as `vecN<f32>` regardless of the scalar type, so a `vec3<u32>`
      used as pure trailing padding (no real vector meaning) after an
      odd-offset scalar run gets pushed forward to the next 16-byte boundary
      — silently growing the struct past what the Rust-side `[u32; 3]`
      (align 4, no such push) actually is. Fixed by using `array<u32, 3>` for
      every such padding field instead (`GpuPrimitive`, `ShadowRayWorkItem`,
      `EscapedRayWorkItem`) — it has WGSL align 4, matching `[u32; 3]`
      exactly. Showed up as a `BindingSizeTooSmall` validation error at
      dispatch time (`GpuPrimitive`: shader expected 64 bytes/element, the
      buffer was built with 48), not at shader-compile time — this class of
      bug is exactly why the dispatch-level test exists, not just the
      compile-level one. (2) The `film` buffer needed `BufferUsages::COPY_SRC`
      added (it only had `STORAGE | COPY_DST`) — any real render loop needs
      to eventually copy it off the GPU, not just accumulate into it.
    - **GPU device limit found while verifying (2026-08-07)**: `intersect_closest`
      alone touches 9 storage buffers, past wgpu's default
      `max_storage_buffers_per_shader_stage` (8) — `gpu.rs` now requests
      `adapter.limits()` instead of `wgpu::Limits::default()` so this (and any
      future kernel that needs more bindings) keeps working.
    - **Outer render loop and CLI wiring (resolved 2026-08-07):**
      `Renderer::render_gpu` (`render.rs`) is the GPU path's counterpart to
      `Renderer::render` — same signature/callback contract, so `rspbr-cli`
      can pick either without touching anything else. v0 fixes
      `samples_per_wave == width * height` (see `WaveConfig`'s doc comment
      for why: one wave = one sample for every pixel at once, the special
      case of pbrt's real memory-budget-sized-wave model where the budget
      happens to cover a whole image — the general decoupling stays an open
      decision, tied to Ch 8's adaptive-sampling entry), so `render_gpu` is a
      plain loop issuing one `dispatch_wave` per `sample_index` in
      `0..samples_per_pixel`. `WavefrontState::read_film` (blocking
      `map_async` + `Device::poll`) reads the accumulated `film` buffer back
      once at the end; `film::RgbFilm::from_gpu_pixels` wraps that
      `(r, g, b, weight)` data in `RgbFilm` directly — no host-side spectral
      conversion needed, since `shade_and_sample_diffuse`/`intersect_shadow`
      already ran `pixel_sensor_to_rgb` on-GPU. `rspbr-cli` gained a `--gpu`
      flag (default off — the GPU path is GPU-*dispatch*-verified via the
      tests above, not yet visually verified at real image resolutions the
      way the CPU path has been by just existing this whole project); its
      progress bar counts waves (`samples_per_pixel` total), not pixels,
      since a wave finishes every pixel's sample at once — "per pixel"
      isn't a meaningful unit for this path.
- [ ] Ch 16 — Retrospective and the Future — ⛔ Skip (no code)

## Appendices

- [ ] Appendix A — Sampling Algorithms — ✅ Follow (portable both sides, same as Ch 2)
- [ ] Appendix B — Utilities — ✅ Follow where relevant
- [x] Appendix C — Processing the Scene Description — ⚠️ Adapt (resolved 2026-08-07)
  - Note: `pbrt_parser.rs` — a hand-written tokenizer + directive parser for
    (a subset of) pbrt's real `.pbrt` file grammar: quoted `"type name"`
    parameters, bracketed arrays, comments, the full transform-composition
    directive set (`Translate`/`Scale`/`Rotate`/`Transform`/`ConcatTransform`/
    `LookAt`/`Identity`), and the `AttributeBegin`/`End`+`TransformBegin`/`End`
    graphics-state stack — all real pbrt semantics, not narrowed. Only
    `Camera "perspective"`, `Film "rgb"`, `LightSource "point"`,
    `Material "diffuse"/"conductor"/"dielectric"`, and `Shape "sphere"` are
    actually acted on (this renderer's real scope); anything else that would
    silently change the image if skipped (unsupported shape/material/light/
    camera types, `AreaLightSource`, `Texture`, named materials, object
    instancing, `Include`/`Import`) is a hard parse error instead.
    `Sampler`/`Integrator`/`Accelerator`/`PixelFilter`/`ColorSpace` are parsed
    and discarded — this renderer's sampler/integrator/accelerator are fixed,
    so there's nothing for those directives to configure, but silently
    dropping them (not erroring) lets ordinary pbrt files load unedited.
    RGB-valued spectral parameters go through a hand-authored
    `rgb_to_illustrative_spectrum` ramp, not real Jakob–Hanika upsampling —
    same "illustrative, not measured" precedent as `rspbr-cli`'s hardcoded
    scene's reflectance curves. `rspbr-cli --scene <path>` uses this instead
    of the hardcoded demo scene.

## Open decisions to resolve before implementation

- [x] BVH traversal: wgpu native `RAY_QUERY` acceleration structures (Ch 7, resolved 2026-08-07)
- [x] `Shape`/`Material`/`Primitive`/`Spectrum`/`Light`: `dyn Trait` → `enum` (Ch 6/7/10/12,
      resolved 2026-08-07) — needed so `gpu_accel.rs` can read a `Scene`'s concrete
      shape/material/spectrum/light data back out; see Ch 7's note. `gpu_accel.rs` now reads
      an actual `Scene` via `SceneAccelerationStructure::from_scene`.
- [x] GPU-side spectrum evaluation (Ch 4/7, resolved 2026-08-07): every
      `Spectrum::PiecewiseLinear` a scene references uploads into a shared
      `spectrum_samples` pool; `shaders/spectrum.wgsl`'s `spectrum_eval` mirrors
      `Spectrum::eval`. See Ch 7's note.
- [x] GPU wavefront kernel bodies (Ch 13/15, resolved 2026-08-07): all five
      kernels in `shaders/wavefront.wgsl` are real, GPU-compiled logic — see
      Ch 13's note for what each ports and the one deliberate deviation
      (no separate unoccluded-shadow-contribution queue).
- [x] Host-side per-bounce dispatch loop and bind groups (Ch 15, resolved
      2026-08-07): `WavefrontBindGroups`' ping-pong bind-group swap,
      `WavefrontState::dispatch_wave`'s bounce loop, and
      `SceneAccelerationStructure::build`/`GpuScene::from_scene`'s actual
      `build_acceleration_structures` call — GPU-verified end-to-end (not
      just shader-compiled) via `wavefront_dispatch_wave_runs_without_validation_errors`,
      which also caught two real WGSL struct-layout bugs (`vecN<u32>` padding
      fields silently growing past their Rust-side size) a compile-only check
      couldn't. See Ch 15's note.
- [x] Outer multi-wave render loop and CLI wiring (Ch 15, resolved
      2026-08-07): `Renderer::render_gpu`, `RgbFilm::from_gpu_pixels`,
      `WavefrontState::read_film`, `rspbr-cli --gpu`. See Ch 15's note —
      including the one thing this has *not* had yet: a real-resolution
      visual sanity check of actual image output (only GPU-dispatch
      correctness on a tiny synthetic scene has been verified so far).
- [x] GPU RNG state: real 64-bit PCG32 via `Features::SHADER_INT64` (Ch 2/8, resolved
      and GPU-verified 2026-08-07) — see Ch 8's note; port lives in
      `shaders/sampling.wgsl`, verification test in `wavefront.rs`
- [x] Film accumulation mechanism: real atomic `f32` add via `Features::SHADER_FLOAT32_ATOMIC`
      (Ch 5, resolved and GPU-verified 2026-08-07) — see Ch 5's note; `film_add_sample`
      lives in `shaders/wavefront.wgsl`. Moot for the CPU path (v0's `render.rs` has no
      cross-thread pixel contention); this decision is specifically for the GPU path.
- [ ] Shape set beyond v0: triangles only, or triangles + sphere (Ch 6)
- [ ] Volumes: cut entirely from v1, or homogeneous-only stub (Ch 11)
- [ ] Adaptive per-pixel sampling: pbrt's `Sampler` has one fixed `samples_per_pixel`
      for the whole image. Post-v0 goal is per-pixel adaptive sample counts (driven
      by `Film`-tracked variance/energy) to fix fireflies/caustics without clamping —
      needs a render-loop/controller layer above `Sampler`, not a `Sampler` change
      alone. Resolve design (and how it interacts with the wavefront queue structure
      from Ch 15) once Step 7's integrator exists. (Ch 8)
- [ ] `Point3fi`/error-tracked positions: v0 uses plain `Point3` for hit points
      (`SurfaceInteraction`, `LightSampleContext`) with no rounding-error bound, so
      shadow-ray-origin offsetting has no principled epsilon yet. Decide whether to
      add `Interval`/`Point3fi` properly or a deliberate simplified error-bound
      scheme once Step 7's shadow rays exist and self-intersection artifacts appear
      (Ch 3 §3.9.4, Ch 6 §6.8).
