//! wgpu device/context management.
//!
//! Kept separate from `render` so embedding hosts that already own a wgpu
//! `Device`/`Queue` (e.g. a Blender viewport integration sharing a device with its
//! own renderer) can eventually construct a `GpuContext` from existing handles
//! instead of requesting a new one. Not yet exposed — `Renderer::new` currently
//! always creates its own device.

use crate::error::RenderError;

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    pub async fn new() -> Result<Self, RenderError> {
        let instance = wgpu::Instance::default();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await?;

        // `EXPERIMENTAL_RAY_QUERY` backs the BLAS/TLAS acceleration structures
        // in `gpu_accel.rs` (Ch 7's traversal open decision, resolved in favor
        // of wgpu's native ray query over a hand-rolled WGSL BVH). `SHADER_INT64`
        // backs shaders/sampling.wgsl's PCG32 port, which needs real 64-bit
        // state to match pbrt's own RNG bit-for-bit (Ch 2/8's GPU RNG decision)
        // rather than emulating it over pairs of `u32`. `SHADER_FLOAT32_ATOMIC`
        // backs the film accumulation buffer in shaders/wavefront.wgsl (Ch 5's
        // decision) — real atomic `f32` add, matching pbrt's own CUDA
        // `atomicAdd(float*, float)`, instead of a fixed-point `i32` emulation.
        // All three Vulkan-only, native-only — see those modules' doc comments.
        //
        // `max_storage_buffers_per_shader_stage` bumped past wgpu's default
        // (8): `intersect_closest` alone touches 9 storage buffers (ray
        // queue, its count, `primitives`, `escaped_ray_queue` + its count,
        // `diffuse_eval_queue` + its count, `film`, `path_states`) — real,
        // GPU-verified 2026-08-07 (the default limit rejected the implicit
        // bind group layout for that kernel specifically). Requesting the
        // adapter's own reported limit, not a fixed bump, so this keeps
        // working as more storage buffers get added (a second material
        // queue, say) without silently falling back to a too-small default.
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
                    | wgpu::Features::SHADER_INT64
                    | wgpu::Features::SHADER_FLOAT32_ATOMIC,
                required_limits: adapter.limits(),
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..Default::default()
            })
            .await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }
}
