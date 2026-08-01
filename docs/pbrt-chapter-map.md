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

## Part I — Foundations

- [ ] Ch 1 — Introduction — ✅ Follow (no code)
- [ ] Ch 2 — Monte Carlo Integration — ✅ Follow
  - Note: implement once as a host-side Rust module with unit tests, then port to WGSL.
    Rust version becomes the correctness oracle for later sampling code.
- [ ] Ch 3 — Geometry and Transformations — ✅ Follow
  - Note: pbrt's `Vector3<T>` is generic (Float/Int) via C++ templates. WGSL has no
    generics — GPU side commits to concrete `f32`/`vec3<f32>` from the start.
- [ ] Ch 4 — Radiometry, Spectra, and Color — ✅ Follow
  - Note: `SampledSpectrum` (hero-wavelength, 4 samples) maps directly to `vec4<f32>`.

## Part II — Scene Representation

- [ ] Ch 5 — Cameras and Film — ⚠️ Adapt
  - Note: Film's filtered pixel reconstruction assumes sequential single-threaded
    splatting. On GPU, concurrent threads can hit overlapping pixels — needs atomic
    accumulation (atomic storage buffers) or a separate splat/resolve pass. Decide
    mechanism before implementing.
  - Note: restrict to one camera model (perspective) for v1.
- [ ] Ch 6 — Shapes — 🔻 Narrow
  - Note: triangle meshes only for v1 (+ maybe sphere for quick test scenes). Every
    extra analytic shape is another hand-written WGSL intersection branch — skip the
    full shape zoo (curves, bilinear patches, etc.) unless there's a specific need.
- [ ] Ch 7 — Primitives and Intersection Acceleration — ⚠️ Adapt
  - Note: pbrt's BVH traversal is recursive-pointer based; WGSL has no recursion, so
    traversal must be a stackless or fixed-stack loop over a flat node buffer.
  - **Open decision**: hand-roll traversal (closer to book, portable to WebGPU) vs.
    delegate to wgpu's experimental `RAY_QUERY` / acceleration-structure feature
    (less code, native-only, unstable API). Pick before starting this chapter.
- [ ] Ch 8 — Light Sources — ⚠️ Adapt
  - Note: pbrt's `TaggedPointer` polymorphism → Rust `enum` (host) + integer-tag
    `switch` (WGSL). Same translation pattern as Ch 9 and Ch 10.

## Part III — Reflection and Materials

- [ ] Ch 9 — Reflection Models (BxDFs) — ⚠️ Adapt
  - Note: same enum + tag-switch dispatch pattern as Ch 8.
- [ ] Ch 10 — Textures — ⚠️ Adapt
  - Note: same dispatch pattern. Image textures actually get simpler on GPU —
    `texture_2d` + hardware sampling replaces pbrt's own filtering/mipmap code.
- [ ] Ch 11 — Volume Scattering — ⏭️ Defer
  - Note: heterogeneous/grid media with delta tracking needs substantial extra
    machinery (majorant grids, large buffers). Defer entirely, or restrict to
    homogeneous media only if needed earlier than expected.

## Part IV — Light Transport

- [ ] Ch 12 — Light Transport I: Surface Reflection — ⚠️ Adapt **(the integrator)**
  - Note: this is the one integrator we build — equivalent to pbrt's `PathIntegrator`
    (unidirectional, next-event estimation + MIS + Russian roulette).
  - Structural change: pbrt expresses this as one recursive `Li()` call. We express
    the same logic as a sequence of wavefront kernels operating over queues:
    generate camera rays → intersect → shade/sample BSDF → trace shadow rays →
    accumulate → repeat per bounce.
- [ ] Ch 13 — Light Transport II: Volume Rendering — ⏭️ Defer
  - Note: `VolPathIntegrator` extends `PathIntegrator` — natural phase 2 once Ch 11
    volumes exist. Not a separate integrator, so doesn't violate the "one integrator"
    constraint.
- [ ] Ch 14 — Light Transport III: Bidirectional Methods — ⛔ Skip
  - Note: BDPT/MLT/SPPM need full light-subpath storage and vertex merging — doesn't
    fit a simple wavefront model without substantially more infrastructure. Read only.
- [ ] Ch 15 — Wavefront Rendering on GPUs — ⚠️ Adapt **(read early, not last)**
  - Note: **pull this chapter forward.** It's pbrt's own CUDA/OptiX answer to nearly
    every divergence above (SOA layout, queue-based dispatch, GPU-friendly
    polymorphism). Read it alongside Ch 5–12 as each GPU-specific fork comes up,
    not after finishing the rest of the book in order.
- [ ] Ch 16 — Retrospective — ⛔ Skip (no code)

## Appendices

- [ ] Appendix A — Sampling Algorithms — ✅ Follow (portable both sides, same as Ch 2)
- [ ] Appendix B — Utilities — ✅ Follow where relevant

## Open decisions to resolve before implementation

- [ ] BVH traversal: hand-rolled WGSL loop vs. wgpu `RAY_QUERY` acceleration structures (Ch 7)
- [ ] Film accumulation mechanism: atomics vs. splat/resolve pass (Ch 5)
- [ ] Shape set for v1: triangles only, or triangles + sphere (Ch 6)
- [ ] Volumes: cut entirely from v1, or homogeneous-only stub (Ch 11)
