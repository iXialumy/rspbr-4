//! Ch 15 — Wavefront Rendering on GPUs. Buffers, pipelines, bind groups, and
//! the per-bounce dispatch loop for the wavefront kernels in
//! shaders/wavefront.wgsl.
//!
//! Structural fidelity to pbrt: ping-ponged ray queues instead of in-place
//! compaction, `PathState` sized to a wave rather than the image, and a
//! per-material-type queue/kernel even though v0 has only one material.

use crate::gpu::GpuContext;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SAMPLING_SHADER_SOURCE: &str = include_str!("../shaders/sampling.wgsl");
const SPECTRUM_SHADER_SOURCE: &str = include_str!("../shaders/spectrum.wgsl");
const SHADER_SOURCE: &str = include_str!("../shaders/wavefront.wgsl");

/// Mirrors `Ray` in shaders/wavefront.wgsl (`vec3<f32>` is 16-byte aligned,
/// hence `t_max`/`_pad` filling the fourth slot).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuRay {
    pub origin: [f32; 3],
    pub t_max: f32,
    pub direction: [f32; 3],
    pub _pad: f32,
}

/// Mirrors `WaveConfig` in shaders/wavefront.wgsl. `samples_per_wave`
/// decouples queue/`PathState` capacity from image size. v0 narrows
/// `generate_camera_rays` to map a wave's slots 1:1 onto image pixels, with
/// `sample_index` fixed per wave — `sample_index` stays a free field so a
/// host loop issuing one wave per sample needs no shader change.
/// `base_seed_hi`/`_lo` split a `u64` seed since a uniform-buffer `u64` field
/// would need extra alignment bookkeeping.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct WaveConfig {
    pub samples_per_wave: u32,
    pub image_width: u32,
    pub image_height: u32,
    pub max_depth: u32,
    pub light_count: u32,
    pub base_seed_hi: u32,
    pub base_seed_lo: u32,
    pub sample_index: u32,
}

/// Mirrors `PathState` in shaders/wavefront.wgsl. Addressed by wave-slot
/// index, not per pixel. `rng_state`/`rng_increment` are a `sampling.wgsl`
/// `Pcg32`; `_pad` gets them to 8-byte alignment after `pixel`/`depth`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct PathState {
    pub ray: GpuRay,
    pub beta: [f32; 4],
    pub l: [f32; 4],
    pub lambda: [f32; 4],
    pub lambda_pdf: [f32; 4],
    pub pixel: [u32; 2],
    pub depth: u32,
    pub _pad: u32,
    pub rng_state: u64,
    pub rng_increment: u64,
}

/// Mirrors `MaterialEvalWorkItem` in shaders/wavefront.wgsl; padded for
/// `vec3<f32>` 16-byte alignment. `primitive_index` lets
/// `shade_and_sample_diffuse` look up `GpuPrimitive`'s reflectance after
/// `intersect_closest` discards the rest of the hit context.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct MaterialEvalWorkItem {
    pub slot: u32,
    pub primitive_index: u32,
    pub _pad0: [u32; 2],
    pub p: [f32; 3],
    pub _pad1: f32,
    pub n: [f32; 3],
    pub _pad2: f32,
    pub ns: [f32; 3],
    pub _pad3: f32,
}

/// Mirrors `ShadowRayWorkItem` in shaders/wavefront.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ShadowRayWorkItem {
    pub ray: GpuRay,
    pub l_contrib: [f32; 4],
    pub slot: u32,
    pub _pad: [u32; 3],
}

/// Mirrors `EscapedRayWorkItem` in shaders/wavefront.wgsl. Unused for now —
/// v0 has no infinite lights — kept for structural fidelity to pbrt's
/// `EscapedRayQueue`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct EscapedRayWorkItem {
    pub ray: GpuRay,
    pub slot: u32,
    pub _pad: [u32; 3],
}

/// One of pbrt's `TaggedPointer` material types, one hand-written WGSL entry
/// point per variant (no generics in WGSL). Adding a material means adding a
/// variant to `ALL`, a queue buffer, and an entry point — not restructuring dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MaterialTag {
    Diffuse = 0,
    Conductor = 1,
    Dielectric = 2,
}

impl MaterialTag {
    pub const ALL: [MaterialTag; 3] = [MaterialTag::Diffuse, MaterialTag::Conductor, MaterialTag::Dielectric];

    fn label(self) -> &'static str {
        match self {
            MaterialTag::Diffuse => "diffuse",
            MaterialTag::Conductor => "conductor",
            MaterialTag::Dielectric => "dielectric",
        }
    }
}

/// One ray queue: wave-slot indices plus an atomic append counter. Two
/// ping-pong per bounce (`ray_queue_a`/`_b`) — pbrt's
/// `currentRayQueue`/`nextRayQueue`, swapped by the host, not compacted in place.
pub struct RayQueue {
    pub slots: wgpu::Buffer,
    pub count: wgpu::Buffer,
}

impl RayQueue {
    fn new(device: &wgpu::Device, capacity: u32, label: &str) -> Self {
        let slots = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (capacity as u64) * (std::mem::size_of::<u32>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} count")),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Self { slots, count }
    }
}

/// A `MaterialEvalWorkItem` queue for one material type — pbrt's per-type `MaterialEvalQueue`.
pub struct MaterialEvalQueue {
    pub items: wgpu::Buffer,
    pub count: wgpu::Buffer,
}

impl MaterialEvalQueue {
    fn new(device: &wgpu::Device, capacity: u32, label: &str) -> Self {
        let items = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (capacity as u64) * (std::mem::size_of::<MaterialEvalWorkItem>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let count = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&format!("{label} count")),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        Self { items, count }
    }
}

/// One `@group(0)` entry per binding in shaders/wavefront.wgsl (0–21).
/// Shared explicitly by every pipeline (rather than each deriving its own
/// implicit layout) so two `BindGroup`s built against it — differing only in
/// which `RayQueue` is bound at slots 2–5 — can swap under any pipeline for
/// the ping-pong trick (see `WavefrontBindGroups`).
fn bind_group_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    fn buffer(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    let storage = wgpu::BufferBindingType::Storage { read_only: false };
    let storage_ro = wgpu::BufferBindingType::Storage { read_only: true };
    let uniform = wgpu::BufferBindingType::Uniform;

    vec![
        buffer(0, uniform),      // wave_config
        buffer(1, storage),      // path_states
        buffer(2, storage),      // ray_queue_a
        buffer(3, storage),      // ray_queue_a_count
        buffer(4, storage),      // ray_queue_b
        buffer(5, storage),      // ray_queue_b_count
        buffer(6, storage),      // diffuse_eval_queue
        buffer(7, storage),      // diffuse_eval_queue_count
        buffer(8, storage),      // conductor_eval_queue
        buffer(9, storage),      // conductor_eval_queue_count
        buffer(10, storage),     // dielectric_eval_queue
        buffer(11, storage),     // dielectric_eval_queue_count
        buffer(12, storage),     // shadow_queue
        buffer(13, storage),     // shadow_queue_count
        buffer(14, storage),     // escaped_ray_queue
        buffer(15, storage),     // escaped_ray_queue_count
        buffer(16, storage),     // film
        wgpu::BindGroupLayoutEntry {
            binding: 17, // scene_tlas
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
            count: None,
        },
        buffer(18, storage_ro),  // primitives
        buffer(19, storage_ro),  // spectrum_samples (spectrum.wgsl)
        buffer(20, storage_ro),  // lights
        buffer(21, uniform),     // camera
    ]
}

/// Binding pair `(items, count)` for each `MaterialTag`'s eval queue, in the
/// fixed order the layout/shader hardcode (bindings 6–11).
fn material_queue_bindings(tag: MaterialTag) -> (u32, u32) {
    match tag {
        MaterialTag::Diffuse => (6, 7),
        MaterialTag::Conductor => (8, 9),
        MaterialTag::Dielectric => (10, 11),
    }
}

/// The wavefront kernels, in dispatch order. `bind_group_layout` is exposed
/// so `WavefrontBindGroups::new` can build bind groups against the same
/// layout every pipeline here shares.
pub struct WavefrontPipelines {
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub generate_camera_rays: wgpu::ComputePipeline,
    pub intersect_closest: wgpu::ComputePipeline,
    pub material_shade_pipelines: Vec<(MaterialTag, wgpu::ComputePipeline)>,
    pub intersect_shadow: wgpu::ComputePipeline,
    pub accumulate_and_compact: wgpu::ComputePipeline,
}

impl WavefrontPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        // WGSL has no #include: concatenate sampling.wgsl + spectrum.wgsl +
        // wavefront.wgsl into one module. `enable` must precede every global
        // declaration (naga rejects it later), so it goes first, standalone.
        let combined_source = format!(
            "enable wgpu_ray_query;\n{SAMPLING_SHADER_SOURCE}\n{SPECTRUM_SHADER_SOURCE}\n{SHADER_SOURCE}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("wavefront"),
            source: wgpu::ShaderSource::Wgsl(combined_source.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wavefront bind group layout"),
            entries: &bind_group_layout_entries(),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wavefront pipeline layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let make = |label: &str, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };

        Self {
            generate_camera_rays: make("generate_camera_rays", "generate_camera_rays"),
            intersect_closest: make("intersect_closest", "intersect_closest"),
            material_shade_pipelines: MaterialTag::ALL
                .iter()
                .map(|&tag| {
                    let entry_point = format!("shade_and_sample_{}", tag.label());
                    (tag, make(&entry_point, &entry_point))
                })
                .collect(),
            intersect_shadow: make("intersect_shadow", "intersect_shadow"),
            accumulate_and_compact: make("accumulate_and_compact", "accumulate_and_compact"),
            bind_group_layout,
        }
    }
}

/// Storage buffers for one wavefront render. `path_states` and the ray/queue
/// buffers are sized to `samples_per_wave`; only `film` is sized to the image.
pub struct WavefrontBuffers {
    pub wave_config: wgpu::Buffer,
    pub path_states: wgpu::Buffer,
    pub ray_queue_a: RayQueue,
    pub ray_queue_b: RayQueue,
    pub material_eval_queues: Vec<(MaterialTag, MaterialEvalQueue)>,
    pub shadow_queue: wgpu::Buffer,
    pub shadow_queue_count: wgpu::Buffer,
    pub escaped_ray_queue: wgpu::Buffer,
    pub escaped_ray_queue_count: wgpu::Buffer,
    pub film: wgpu::Buffer,
}

impl WavefrontBuffers {
    pub fn new(device: &wgpu::Device, config: WaveConfig) -> Self {
        let capacity = config.samples_per_wave;
        let pixel_count = (config.image_width * config.image_height) as usize;

        let wave_config = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wavefront wave config"),
            contents: bytemuck::bytes_of(&config),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let path_states = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront path states"),
            size: (capacity as u64) * (std::mem::size_of::<PathState>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let ray_queue_a = RayQueue::new(device, capacity, "wavefront ray queue a");
        let ray_queue_b = RayQueue::new(device, capacity, "wavefront ray queue b");

        let material_eval_queues = MaterialTag::ALL
            .iter()
            .map(|&tag| {
                let label = format!("wavefront {} eval queue", tag.label());
                (tag, MaterialEvalQueue::new(device, capacity, &label))
            })
            .collect();

        let shadow_queue = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront shadow queue"),
            size: (capacity as u64) * (std::mem::size_of::<ShadowRayWorkItem>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_queue_count = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wavefront shadow queue count"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let escaped_ray_queue = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront escaped ray queue"),
            size: (capacity as u64) * (std::mem::size_of::<EscapedRayWorkItem>() as u64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let escaped_ray_queue_count = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("wavefront escaped ray queue count"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Flat r/g/b/weight f32 lanes (atomics can't wrap vec4<f32> directly).
        let film = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront film"),
            size: (pixel_count as u64) * (std::mem::size_of::<[f32; 4]>() as u64),
            // COPY_SRC: the only buffer that needs reading back to the host.
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        Self {
            wave_config,
            path_states,
            ray_queue_a,
            ray_queue_b,
            material_eval_queues,
            shadow_queue,
            shadow_queue_count,
            escaped_ray_queue,
            escaped_ray_queue_count,
            film,
        }
    }
}

/// The two bind groups a wavefront render alternates between, one per bounce
/// parity — pbrt's `currentRayQueue`/`nextRayQueue` swap, expressed as a
/// bind-group swap since WGSL bindings are static (a kernel can't be told
/// "read the other buffer this time" except by rebinding).
///
/// `even`: ray_queue_a at 2/3, ray_queue_b at 4/5 — what `generate_camera_rays`
/// populates, so bounce 0 uses this. `odd` swaps them. `for_bounce` picks by
/// parity.
///
/// Also why `accumulate_and_compact` only resets binding 3 (this bounce's
/// current-queue count), never binding 5: that holds the count a shade
/// kernel just wrote for next bounce, read via the other bind group —
/// resetting it here would erase it unread.
pub struct WavefrontBindGroups {
    pub even: wgpu::BindGroup,
    pub odd: wgpu::BindGroup,
}

impl WavefrontBindGroups {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffers: &WavefrontBuffers,
        scene: &crate::gpu_accel::GpuScene,
    ) -> Self {
        let make = |label: &str, current: &RayQueue, next: &RayQueue| {
            let mut entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: buffers.wave_config.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffers.path_states.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: current.slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: current.count.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: next.slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: next.count.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: buffers.shadow_queue.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: buffers.shadow_queue_count.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: buffers.escaped_ray_queue.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: buffers.escaped_ray_queue_count.as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 16, resource: buffers.film.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::AccelerationStructure(&scene.acceleration.tlas),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: scene.acceleration.primitives.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: scene.acceleration.spectrum_samples.as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 20, resource: scene.acceleration.lights.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 21, resource: scene.camera_uniform.as_entire_binding() },
            ];
            for &(tag, ref queue) in &buffers.material_eval_queues {
                let (items_binding, count_binding) = material_queue_bindings(tag);
                entries.push(wgpu::BindGroupEntry { binding: items_binding, resource: queue.items.as_entire_binding() });
                entries.push(wgpu::BindGroupEntry { binding: count_binding, resource: queue.count.as_entire_binding() });
            }

            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
        };

        Self {
            even: make("wavefront bind group (even bounce)", &buffers.ray_queue_a, &buffers.ray_queue_b),
            odd: make("wavefront bind group (odd bounce)", &buffers.ray_queue_b, &buffers.ray_queue_a),
        }
    }

    pub fn for_bounce(&self, bounce: u32) -> &wgpu::BindGroup {
        if bounce.is_multiple_of(2) { &self.even } else { &self.odd }
    }
}

/// Everything one wavefront render needs: pipelines, per-render buffers, and
/// the bind groups tying them (plus a `GpuScene`) together.
pub struct WavefrontState {
    pub pipelines: WavefrontPipelines,
    pub buffers: WavefrontBuffers,
    pub bind_groups: WavefrontBindGroups,
}

impl WavefrontState {
    /// `scene` must already be built (`GpuScene::from_scene` does this) —
    /// its `tlas` gets bound immediately.
    pub fn new(gpu: &GpuContext, config: WaveConfig, scene: &crate::gpu_accel::GpuScene) -> Self {
        let pipelines = WavefrontPipelines::new(&gpu.device);
        let buffers = WavefrontBuffers::new(&gpu.device, config);
        let bind_groups = WavefrontBindGroups::new(&gpu.device, &pipelines.bind_group_layout, &buffers, scene);
        Self { pipelines, buffers, bind_groups }
    }

    /// Dispatches one full wave: `generate_camera_rays` once, then
    /// `max_depth` bounces of intersect/shade/shadow/compact, alternating
    /// bind groups by parity. One `CommandEncoder`/submission — wgpu
    /// serializes compute passes within a command buffer, so no manual
    /// barriers are needed.
    ///
    /// Always dispatches `ceil(samples_per_wave / 64)` workgroups (each
    /// kernel bounds-checks itself against an atomic queue count on the GPU)
    /// rather than reading counts back to the host to size dispatches
    /// exactly — trades some idle threads for no per-bounce host/device sync.
    pub fn dispatch_wave(&self, gpu: &GpuContext, config: WaveConfig) {
        gpu.queue.write_buffer(&self.buffers.wave_config, 0, bytemuck::bytes_of(&config));

        let workgroups = config.samples_per_wave.div_ceil(64);
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("wavefront wave") });

        let mut dispatch = |label: &'static str, pipeline: &wgpu::ComputePipeline, bind_group: &wgpu::BindGroup, groups: u32| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        };

        dispatch(
            "generate_camera_rays",
            &self.pipelines.generate_camera_rays,
            self.bind_groups.for_bounce(0),
            workgroups,
        );

        for bounce in 0..config.max_depth {
            let bind_group = self.bind_groups.for_bounce(bounce);
            dispatch("intersect_closest", &self.pipelines.intersect_closest, bind_group, workgroups);
            for (tag, pipeline) in &self.pipelines.material_shade_pipelines {
                dispatch(tag.label(), pipeline, bind_group, workgroups);
            }
            dispatch("intersect_shadow", &self.pipelines.intersect_shadow, bind_group, workgroups);
            dispatch("accumulate_and_compact", &self.pipelines.accumulate_and_compact, bind_group, 1);
        }

        gpu.queue.submit(Some(encoder.finish()));
    }

    /// Blocking read of the accumulated `film` buffer: `(r, g, b, weight)`
    /// per pixel, row-major, already resolved by the GPU kernels. Fine for a
    /// CLI-style one-shot render; a live viewport would want the non-blocking
    /// `map_async` callback instead.
    pub fn read_film(&self, gpu: &GpuContext) -> Vec<[f32; 4]> {
        let size = self.buffers.film.size();
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("wavefront film readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("wavefront film readback copy") });
        encoder.copy_buffer_to_buffer(&self.buffers.film, 0, &staging, 0, size);
        gpu.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            tx.send(result).expect("readback channel closed");
        });
        gpu.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed");
        rx.recv().expect("map_async never signaled").expect("film buffer map failed");

        let view = slice.get_mapped_range().expect("film buffer mapped range failed");
        let pixels: Vec<[f32; 4]> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::GpuContext;

    /// Requires a real GPU (Vulkan, RAY_QUERY + SHADER_INT64) — ignored by
    /// default. Run: `cargo test -p rspbr-core -- --ignored wavefront_shader`.
    /// Compiles the shader for real, catching naga errors static review can't.
    #[test]
    #[ignore = "requires a GPU with RAY_QUERY + SHADER_INT64 (Vulkan)"]
    fn wavefront_shader_compiles_on_gpu() {
        let gpu = pollster::block_on(GpuContext::new()).expect("failed to create GPU context");

        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _pipelines = WavefrontPipelines::new(&gpu.device);
        let error = pollster::block_on(scope.pop());

        assert!(error.is_none(), "wavefront shader validation error: {error:?}");
    }

    /// A tiny (4x4, one sample, 4-bounce) real scene — one sphere each of
    /// diffuse/conductor/dielectric, side by side — pushed through
    /// `GpuScene::from_scene` + one `dispatch_wave`. Where
    /// `wavefront_shader_compiles_on_gpu` only proves the WGSL is
    /// well-formed, this proves the bind groups actually match what the
    /// compiled pipelines expect — a mismatch only shows up as a dispatch-time
    /// validation error. Also checks every sample contributed weight 1.0
    /// exactly once: with 4 bounces budgeted, a conductor/dielectric ray is
    /// likely to survive to the last one without a natural termination
    /// (misses are rare with 3 spheres filling the frame, and neither
    /// material can zero `beta` outright), which is exactly the case that
    /// exposed the "surviving to `max_depth` drops its weight" bug fixed in
    /// wavefront.wgsl's shade kernels.
    #[test]
    #[ignore = "requires a GPU with RAY_QUERY + SHADER_INT64 (Vulkan)"]
    fn wavefront_dispatch_wave_runs_without_validation_errors() {
        use crate::accel::{GeometricPrimitive, Primitive};
        use crate::camera::PerspectiveCamera;
        use crate::film::RgbFilm;
        use crate::geometry::{Bounds2, Transform, Vec2, Vector3};
        use crate::gpu_accel::GpuScene;
        use crate::light::{Light, PointLight};
        use crate::material::{ConductorMaterial, DielectricMaterial, DiffuseMaterial, Material};
        use crate::scene::Scene;
        use crate::shapes::{Shape, Sphere};
        use crate::spectrum::{ConstantSpectrum, Spectrum};

        let gpu = pollster::block_on(GpuContext::new()).expect("failed to create GPU context");

        let mut scene = Scene::new();
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(0.7, Transform::translate(Vector3::new(-1.5, 0.0, 0.0)))),
            Material::Diffuse(DiffuseMaterial::new(Spectrum::Constant(ConstantSpectrum::new(0.8)))),
        )));
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(0.7, Transform::IDENTITY)),
            Material::Conductor(ConductorMaterial::new(
                Spectrum::Constant(ConstantSpectrum::new(0.2)),
                Spectrum::Constant(ConstantSpectrum::new(3.0)),
            )),
        )));
        scene.add_primitive(Primitive::Geometric(GeometricPrimitive::new(
            Shape::Sphere(Sphere::new(0.7, Transform::translate(Vector3::new(1.5, 0.0, 0.0)))),
            Material::Dielectric(DielectricMaterial::new(1.5)),
        )));
        scene.add_light(Light::Point(PointLight::new(
            Transform::translate(Vector3::new(2.0, 3.0, -4.0)),
            Spectrum::Constant(ConstantSpectrum::new(50.0)),
            1.0,
        )));
        let film: Box<dyn crate::film::Film> = Box::new(RgbFilm::new(4, 4));
        scene.set_camera(PerspectiveCamera::new(
            Transform::translate(Vector3::new(0.0, 0.0, -8.0)),
            film,
            50.0,
            Bounds2 { min: Vec2::new(-1.0, -1.0), max: Vec2::new(1.0, 1.0) },
        ));

        let gpu_scene = GpuScene::from_scene(&gpu, &scene);
        let config = WaveConfig {
            samples_per_wave: 16,
            image_width: 4,
            image_height: 4,
            max_depth: 4,
            light_count: gpu_scene.acceleration.light_count,
            base_seed_hi: 0,
            base_seed_lo: 0,
            sample_index: 0,
        };
        let state = WavefrontState::new(&gpu, config, &gpu_scene);

        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        state.dispatch_wave(&gpu, config);
        let error = pollster::block_on(scope.pop());
        assert!(error.is_none(), "wavefront dispatch validation error: {error:?}");

        let pixels = state.read_film(&gpu);
        let total_weight: f32 = pixels.iter().map(|p| p[3]).sum();
        assert_eq!(
            total_weight, config.samples_per_wave as f32,
            "expected each of the wave's {} samples to add film weight exactly once, got {pixels:?}",
            config.samples_per_wave
        );
    }
}
