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
            .await
            .ok_or(RenderError::NoAdapter)?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await?;

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }
}
