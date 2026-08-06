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
    splat/resolve pass. v0 sidesteps this entirely: one thread per pixel, one sample
    per `generate_ray` call, no cross-thread contention yet. Revisit before adding
    multi-sample-per-pixel-per-thread or filter-based reconstruction.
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
  - **Open decision**: hand-roll traversal (closer to book, portable to WebGPU) vs.
    delegate to wgpu's experimental `RAY_QUERY` / acceleration-structure feature
    (less code, native-only, unstable API). Pick before building the real BVH.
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

## Part III — Reflection and Materials

- [x] Ch 9 — Reflection Models — ⚠️ Adapt **(v0 Step 5)**
  - Note: pbrt's `TaggedPointer` polymorphism → Rust `enum` (host) + integer-tag
    `switch` (WGSL) once there's more than one BxDF; for v0, a single Diffuse
    (§9.2) implementation behind a `Bsdf` trait/interface is enough. Same dispatch
    pattern will apply to Ch 10 and Ch 12 once they grow multiple implementations.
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
- [ ] Ch 14 — Light Transport II: Volume Rendering — ⏭️ Defer
  - Note: `VolPathIntegrator` extends `PathIntegrator` — natural phase 2 once Ch 11
    volumes exist. Not a separate integrator, so doesn't violate the "one integrator"
    constraint.
- [ ] Ch 15 — Wavefront Rendering on GPUs — ⚠️ Adapt **(read early, not last)**
  - Note: **pull this chapter forward.** It's pbrt's own CUDA/OptiX answer to nearly
    every divergence above (SOA layout, queue-based dispatch, GPU-friendly
    polymorphism). Read it alongside Ch 5–13 as each GPU-specific fork comes up,
    not after finishing the rest of the book in order.
- [ ] Ch 16 — Retrospective and the Future — ⛔ Skip (no code)

## Appendices

- [ ] Appendix A — Sampling Algorithms — ✅ Follow (portable both sides, same as Ch 2)
- [ ] Appendix B — Utilities — ✅ Follow where relevant
- [ ] Appendix C — Processing the Scene Description — ⛔ Skip for v0 (no scene file
      format yet; `Scene` is built via host API calls only)

## Open decisions to resolve before implementation

- [ ] BVH traversal: hand-rolled WGSL loop vs. wgpu `RAY_QUERY` acceleration structures (Ch 7)
- [ ] Film accumulation mechanism: atomics vs. splat/resolve pass (Ch 5) — moot for v0,
      revisit once multiple samples/threads can hit the same pixel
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
