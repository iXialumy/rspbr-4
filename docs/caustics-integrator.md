# Second integrator: GPU caustics

`rspbr`'s one integrator today is a unidirectional path tracer. It structurally
cannot render caustics: light focused through glass onto a diffuse surface arrives
via a specular chain that next-event estimation can't connect to. The plan is a
second integrator for this case, running on the GPU alongside the path tracer —
the one deliberate exception to the "one integrator" design stance (see
`README.md`).

Note that BDPT/MLT/SPPM were dropped from the printed pbrt-v4 4th edition and
survive only as an online supplement, so this whole area is off `docs/pbrt-chapter-map.md`'s book-chapter tracking.

## Requirements

- **Bias is acceptable.** Target is offline "movie quality" renders, not
  real-time — a converged-looking, slightly-blurred caustic beats a
  noisy-but-strictly-unbiased one.
- **General materials.** Any material combination, not just perfect mirror/glass.
- **General transport, not just directly-viewed caustics.** Caustic light that
  bounces further into the scene (e.g. through a second diffuse surface) must
  still show up, not just the light directly visible through the specular chain.

## Options considered and ruled out

- **Plain SPPM** (the original plan, see git history) — photon density estimation
  only, no BDPT-style connections. Too narrow once bias tolerance reopened other
  options: it inherits photon mapping's usual weakness at paths connections would
  handle well, and doesn't unify with the existing path tracer's strengths.
- **A dedicated caustic photon map bolted onto the path tracer** (classic Jensen
  two-pass: caustic photons visualized directly, everything else path-traced) —
  handles only the directly-viewed case. A camera ray that hits a diffuse surface
  lit by caustic light, then bounces again before reaching the camera, falls back
  to plain path tracing — exactly the case unidirectional PT can't sample either.
  A hand-classified hack (manually splitting "paths that need photon mapping" from
  "paths path tracing handles fine"), not a unified estimator.
- **Specular Manifold Sampling / Specular Polynomials** — unbiased and general in
  *transport*, integrates as an extra sampling technique inside the existing
  unidirectional wavefront kernels with no new spatial structures. But only finds
  *pure specular* chains (mirror/glass) — rules it out given the general-materials
  requirement.
- **ReSTIR (screen-space flavors: ReSTIR DI/GI/FG)** — real-time-oriented,
  reservoirs tied to pixels with motion-vector reprojection across frames. Wrong
  fit for an offline/progressive renderer, and not what's meant by "ReSTIR BDPT"
  below (world-space/path-space reservoir variants exist and decouple from
  screen-space, but that's a separate research thread from ReSTIR BDPT).

## The two candidates

Both give photon mapping's merging *and* BDPT's connections in one estimator, so
both satisfy "general materials + general transport."

### VCM (Vertex Connection and Merging)

Georgiev, Křivánek, Davidovič, Slusallek — SIGGRAPH Asia 2012.
[Paper/project page](https://cgg.mff.cuni.cz/~jaroslav/papers/2012-vcm/) ·
[reference implementation (SmallVCM)](http://www.smallvcm.com/) ·
concurrent, independently-derived equivalent formulation:
[Hachisuka, Pantaleoni, Jensen 2012](https://dl.acm.org/doi/10.1145/2366145.2366210)
· natural follow-up once/if participating media exist:
[UPBP (Křivánek et al., SIGGRAPH 2014)](https://history.siggraph.org/learning/unifying-points-beams-and-paths-in-volumetric-light-transport-simulation-by-krivanek-georgiev-hachisuka-vevoda-sik-et-al/)

Every path is estimated by summing BDPT *connections* and photon *merges* at
every vertex, combined via one MIS weight (over path length **and** over
connect-vs-merge). Biased-but-consistent — the merging term is a KDE, the same
bias source as photon mapping/SPPM. 13 years old, extremely well trodden, with a
trustworthy reference implementation to check against.

### ReSTIR BDPT

Lin, Kettunen, et al. — TOG 2025.
[Paper](https://cwyman.org/papers/tog25_ReSTIR_BDPT.pdf) ·
[ACM listing](https://dl.acm.org/doi/10.1145/3744898) ·
implementations: [Shmaug/ReSTIR-BDPT](https://github.com/Shmaug/ReSTIR-BDPT),
[EvanLuo42/ReSTIR-BDPT](https://github.com/EvanLuo42/ReSTIR-BDPT)

Full bidirectional path tracing, but candidate connection strategies are chosen
via GRIS-based reservoir resampling instead of evaluating/MIS-weighting all of
them directly, plus dedicated "caustics reservoirs" accumulated over time.
Foundational theory (read first):
[GRIS — Generalized Resampled Importance Sampling: Foundations of ReSTIR (Lin et
al., SIGGRAPH 2022)](http://www.cemyuksel.com/research/papers/sig22_GRIS.pdf) ·
[source](https://github.com/DQLin/ReSTIR_PT). Tutorial-level ramp-up:
[A Gentle Introduction to ReSTIR Path Reuse in Real-Time (SIGGRAPH 2023 course
notes)](https://intro-to-restir.cwyman.org/presentations/2023ReSTIR_Course_Notes.pdf).
Designed to stay unbiased (stricter than this project needs, but not a problem).

## Fit against this codebase

Checked against the actual architecture (`rspbr-core/src/wavefront.rs`,
`shaders/wavefront.wgsl`, `gpu_accel.rs`, `light.rs`) as of 2026-08-11:

- Camera-subpath-only wavefront path tracer: ping-pong ray queues per bounce,
  `PathState` addressed by wave-slot, one compute kernel per material type
  (`shade_and_sample_diffuse/conductor/dielectric`) that evaluates *and*
  importance-samples in the same call.
- Only `PointLight` (a delta light) implemented — no area lights yet.
- Custom hardware-accelerated BVH via wgpu's `EXPERIMENTAL_RAY_QUERY` (see
  `pbrt-chapter-map.md` Ch 7).
- No light-subpath tracing kernels, no spatial hash grid, no
  "evaluate BSDF at an arbitrary fixed direction" entry points (today's kernels
  only sample a *new* direction).

**Shared prerequisite for both (medium-high difficulty):** a light-subpath
tracing pass symmetric to the existing camera-subpath wavefront (new queues,
photon/light-vertex storage), plus splitting every `shade_and_sample_<material>`
kernel into a separate "eval at a given direction" variant per material (needed
to shade a connection, not just to sample the next bounce). Real new work, but
architecturally consistent with the existing per-material-kernel pattern
(`MaterialTag::ALL` already anticipates adding kernels per type).

**VCM past that point — medium difficulty.** The remaining new piece, a GPU
spatial hash grid for merging, is the same structure already independently
scoped as feasible for plain SPPM — direct reuse, not new risk. MIS weight
bookkeeping is fiddly but fully specified in the paper and checkable against
SmallVCM.

**ReSTIR BDPT past that point — high-to-very-high difficulty.** No
merging/hash-grid needed (a real simplification vs. VCM there), but the
reservoir + bidirectional hybrid shift-mapping (with Jacobians) machinery is new
in kind, not just in size. Public implementations target a
megakernel/per-thread-recursive style (Falcor/DXR), not this project's
queue-based wavefront architecture — "a reservoir depends on both a
camera-subpath vertex and a light-subpath vertex, possibly from different waves"
has no known-good pattern to port from.

## Current lean

**VCM** — lower risk, reuses ground already covered by the SPPM spatial-grid
scoping, has a trustworthy reference implementation. Revisit ReSTIR BDPT later if
VCM's merging-induced blur becomes an actual problem in practice.
