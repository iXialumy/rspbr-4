//! Ch 7 — Primitives and Intersection Acceleration, GPU side. Builds wgpu's
//! native BLAS/TLAS (`EXPERIMENTAL_RAY_QUERY`, Vulkan-only) from scene
//! geometry instead of a hand-rolled WGSL BVH.
//!
//! v0: `Sphere` is the only shape, so every primitive gets a one-AABB
//! `Blas`, instanced into a shared `Tlas` with the primitive's index as
//! `TlasInstance::custom_data` for `intersect_closest` to look up.
//!
//! Every `Spectrum` a scene uses is uploaded into one shared
//! `spectrum_samples` buffer of `(lambda, value)` pairs; `GpuSpectrum` is a
//! tag plus an offset/count into it (or just a scalar for `Constant`), so
//! reflectance/intensity are sampled per-wavelength on the GPU, not reduced
//! to RGB ahead of time.
//!
//! `GpuScene::from_scene` is the one call a host makes to go from a `Scene`
//! to a dispatch-ready scene — it also runs the acceleration-structure build.

use crate::accel::{GeometricPrimitive, NaiveAggregate, Primitive};
use crate::geometry::Point3;
use crate::gpu::GpuContext;
use crate::light::Light;
use crate::material::Material;
use crate::scene::Scene;
use crate::shapes::Shape;
use crate::spectrum::Spectrum;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const SPECTRUM_TAG_CONSTANT: u32 = 0;
const SPECTRUM_TAG_PIECEWISE_LINEAR: u32 = 1;

/// Mirrors `GpuSpectrum` in shaders/spectrum.wgsl. `offset`/`count` index
/// into `spectrum_samples` (unused for `Constant`); `constant_value` is
/// `ConstantSpectrum::c` (unused for `PiecewiseLinear`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuSpectrum {
    pub tag: u32,
    pub offset: u32,
    pub count: u32,
    pub constant_value: f32,
}

/// Appends `spectrum`'s samples (if any) to `pool`, returns the describing `GpuSpectrum`.
fn push_spectrum(spectrum: &Spectrum, pool: &mut Vec<[f32; 2]>) -> GpuSpectrum {
    match spectrum {
        Spectrum::Constant(c) => GpuSpectrum {
            tag: SPECTRUM_TAG_CONSTANT,
            offset: 0,
            count: 0,
            constant_value: c.c,
        },
        Spectrum::PiecewiseLinear(pl) => {
            let offset = pool.len() as u32;
            let mut count = 0u32;
            for (lambda, value) in pl.samples() {
                pool.push([lambda, value]);
                count += 1;
            }
            GpuSpectrum {
                tag: SPECTRUM_TAG_PIECEWISE_LINEAR,
                offset,
                count,
                constant_value: 0.0,
            }
        }
    }
}

/// Plain-data description of one primitive, pending upload. v0: sphere shape,
/// one of three smooth materials. `reflectance` is diffuse-only; `eta`/`k`
/// are conductor-only (`eta` doubles as dielectric's scalar IOR, stored as a
/// `Constant` `GpuSpectrum` — no separate raw-f32 field needed). Unused
/// fields per material are zeroed, not meaningfully read on the GPU side.
#[derive(Clone, Copy, Debug)]
pub struct GpuPrimitiveDesc {
    pub center: [f32; 3],
    pub radius: f32,
    pub material_tag: u32,
    pub reflectance: GpuSpectrum,
    pub eta: GpuSpectrum,
    pub k: GpuSpectrum,
}

/// Per-primitive metadata a hit needs. Mirrors the same-named struct in
/// shaders/wavefront.wgsl; indexed by `TlasInstance::custom_data`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuPrimitive {
    pub center: [f32; 3],
    pub radius: f32,
    pub material_tag: u32,
    pub _pad0: [u32; 3],
    pub reflectance: GpuSpectrum,
    pub eta: GpuSpectrum,
    pub k: GpuSpectrum,
}

/// Plain-data description of one light, pending upload. v0: `PointLight` only.
#[derive(Clone, Copy, Debug)]
pub struct GpuLightDesc {
    pub position: [f32; 3],
    pub scale: f32,
    pub intensity: GpuSpectrum,
}

/// Mirrors `GpuLight` in shaders/wavefront.wgsl field-for-field.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuLight {
    pub position: [f32; 3],
    pub scale: f32,
    pub intensity: GpuSpectrum,
}

/// Mirrors `CameraUniform` in shaders/wavefront.wgsl. `to_cols_array` is
/// already column-major, matching WGSL's `mat4x4<f32>` — no transpose needed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuCameraUniform {
    pub camera_from_raster: [f32; 16],
    pub render_from_camera: [f32; 16],
}

impl GpuCameraUniform {
    pub fn from_camera(camera: &crate::camera::PerspectiveCamera) -> Self {
        use crate::camera::Camera;
        Self {
            camera_from_raster: camera.camera_from_raster().m.to_cols_array(),
            render_from_camera: camera.get_transform().render_from_camera.m.to_cols_array(),
        }
    }
}

/// One `Blas` per primitive plus the shared `Tlas`, metadata buffers, and
/// spectrum pool. `new`/`from_scene` only allocate — call `build` once
/// before binding `tlas` into a dispatch.
pub struct SceneAccelerationStructure {
    pub blases: Vec<wgpu::Blas>,
    pub aabb_buffers: Vec<wgpu::Buffer>,
    pub tlas: wgpu::Tlas,
    pub primitives: wgpu::Buffer,
    pub lights: wgpu::Buffer,
    pub light_count: u32,
    pub spectrum_samples: wgpu::Buffer,
}

impl SceneAccelerationStructure {
    /// Flattens `scene` into primitive/light descs (collecting spectra into
    /// one shared pool) and builds the acceleration structure.
    pub fn from_scene(device: &wgpu::Device, scene: &Scene) -> Self {
        let mut spectrum_pool: Vec<[f32; 2]> = Vec::new();

        let mut prim_descs = Vec::new();
        flatten_primitives(&scene.aggregate, &mut spectrum_pool, &mut prim_descs);

        let light_descs: Vec<GpuLightDesc> = scene
            .lights
            .iter()
            .map(|light| gpu_light_desc(light, &mut spectrum_pool))
            .collect();

        Self::new(device, &prim_descs, &light_descs, &spectrum_pool)
    }

    pub fn new(
        device: &wgpu::Device,
        primitives: &[GpuPrimitiveDesc],
        lights: &[GpuLightDesc],
        spectrum_pool: &[[f32; 2]],
    ) -> Self {
        let mut blases = Vec::with_capacity(primitives.len());
        let mut aabb_buffers = Vec::with_capacity(primitives.len());

        for (i, prim) in primitives.iter().enumerate() {
            let size = wgpu::BlasAABBGeometrySizeDescriptor {
                primitive_count: 1,
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            };

            let blas = device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some(&format!("primitive {i} blas")),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::AABBs {
                    descriptors: vec![size],
                },
            );

            // One `wgpu::Aabb` (min/max, 6 f32s) per primitive — a sphere's
            // object-space bounds, matching `Shape::bounds()` on the CPU side.
            let min = [
                prim.center[0] - prim.radius,
                prim.center[1] - prim.radius,
                prim.center[2] - prim.radius,
            ];
            let max = [
                prim.center[0] + prim.radius,
                prim.center[1] + prim.radius,
                prim.center[2] + prim.radius,
            ];
            let aabb_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("primitive {i} aabb")),
                contents: bytemuck::cast_slice(&[min[0], min[1], min[2], max[0], max[1], max[2]]),
                usage: wgpu::BufferUsages::BLAS_INPUT,
            });

            blases.push(blas);
            aabb_buffers.push(aabb_buffer);
        }

        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("scene tlas"),
            max_instances: primitives.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });

        // Identity per instance: center/radius are already in render space.
        const IDENTITY_3X4: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for (i, blas) in blases.iter().enumerate() {
            tlas[i] = Some(wgpu::TlasInstance::new(blas, IDENTITY_3X4, i as u32, 0xff));
        }

        let primitive_metadata: Vec<GpuPrimitive> = primitives
            .iter()
            .map(|p| GpuPrimitive {
                center: p.center,
                radius: p.radius,
                material_tag: p.material_tag,
                _pad0: [0; 3],
                reflectance: p.reflectance,
                eta: p.eta,
                k: p.k,
            })
            .collect();
        let primitives_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene primitive metadata"),
            contents: bytemuck::cast_slice(&primitive_metadata),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        // Storage buffers can't be zero-sized; a scene with no lights/no
        // piecewise-linear spectra still needs a valid (if unused) binding.
        let light_metadata: Vec<GpuLight> = lights
            .iter()
            .map(|l| GpuLight {
                position: l.position,
                scale: l.scale,
                intensity: l.intensity,
            })
            .collect();
        let lights_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene lights"),
            contents: if light_metadata.is_empty() {
                bytemuck::bytes_of(&GpuLight {
                    position: [0.0; 3],
                    scale: 0.0,
                    intensity: GpuSpectrum {
                        tag: SPECTRUM_TAG_CONSTANT,
                        offset: 0,
                        count: 0,
                        constant_value: 0.0,
                    },
                })
            } else {
                bytemuck::cast_slice(&light_metadata)
            },
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let spectrum_samples_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene spectrum samples"),
            contents: if spectrum_pool.is_empty() {
                bytemuck::bytes_of(&[0.0f32, 0.0])
            } else {
                bytemuck::cast_slice(spectrum_pool)
            },
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            blases,
            aabb_buffers,
            tlas,
            primitives: primitives_buffer,
            lights: lights_buffer,
            light_count: light_metadata.len() as u32,
            spectrum_samples: spectrum_samples_buffer,
        }
    }

    /// Builds every `Blas` and the shared `Tlas`. Must run once before
    /// `tlas` is bound into a dispatch — a bind group can reference an
    /// unbuilt TLAS, but using it requires it (and its BLASes) built first.
    pub fn build(&self, gpu: &GpuContext) {
        let blas_entries: Vec<wgpu::BlasBuildEntry> = self
            .blases
            .iter()
            .zip(self.aabb_buffers.iter())
            .map(|(blas, aabb_buffer)| wgpu::BlasBuildEntry {
                blas,
                geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                    size: &wgpu::BlasAABBGeometrySizeDescriptor {
                        primitive_count: 1,
                        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                    },
                    stride: wgpu::AABB_GEOMETRY_MIN_STRIDE,
                    aabb_buffer,
                    primitive_offset: 0,
                }]),
            })
            .collect();

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scene acceleration structure build"),
            });
        encoder.build_acceleration_structures(blas_entries.iter(), std::iter::once(&self.tlas));
        gpu.queue.submit(Some(encoder.finish()));
    }
}

/// Everything a wavefront dispatch needs to read a `Scene`'s geometry,
/// lights, and camera on the GPU. Built once per scene, unlike
/// `WavefrontBuffers`, which is per-render-wave.
pub struct GpuScene {
    pub acceleration: SceneAccelerationStructure,
    pub camera_uniform: wgpu::Buffer,
}

impl GpuScene {
    /// Builds every GPU-side scene buffer and the acceleration structure —
    /// the result is dispatch-ready immediately, no separate build step.
    pub fn from_scene(gpu: &GpuContext, scene: &Scene) -> Self {
        let acceleration = SceneAccelerationStructure::from_scene(&gpu.device, scene);
        acceleration.build(gpu);

        let camera = scene
            .camera
            .as_ref()
            .expect("GpuScene::from_scene requires scene.camera to be set");
        let camera_uniform = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene camera uniform"),
            contents: bytemuck::bytes_of(&GpuCameraUniform::from_camera(camera)),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self { acceleration, camera_uniform }
    }
}

/// Recurses through nested aggregates and collects every `Primitive::Geometric` leaf.
fn flatten_primitives(
    aggregate: &NaiveAggregate,
    spectrum_pool: &mut Vec<[f32; 2]>,
    out: &mut Vec<GpuPrimitiveDesc>,
) {
    for primitive in &aggregate.primitives {
        match primitive {
            Primitive::Geometric(p) => out.push(gpu_primitive_desc(p, spectrum_pool)),
            Primitive::Aggregate(nested) => flatten_primitives(nested, spectrum_pool, out),
        }
    }
}

/// `GpuSpectrum` for a field a given material doesn't use — never sampled on
/// the GPU side, so any zero `Constant` works.
fn unused_spectrum() -> GpuSpectrum {
    GpuSpectrum { tag: SPECTRUM_TAG_CONSTANT, offset: 0, count: 0, constant_value: 0.0 }
}

/// `radius` is taken as-is — correct for translate-only transforms (every
/// current scene), not a general answer under non-uniform scale.
fn gpu_primitive_desc(primitive: &GeometricPrimitive, spectrum_pool: &mut Vec<[f32; 2]>) -> GpuPrimitiveDesc {
    use crate::wavefront::MaterialTag;

    let Shape::Sphere(sphere) = &primitive.shape;
    let center = sphere.render_from_object.apply_point(Point3::ZERO);
    let center = [center.0.x, center.0.y, center.0.z];
    let radius = sphere.radius;

    match &primitive.material {
        Material::Diffuse(diffuse) => GpuPrimitiveDesc {
            center,
            radius,
            material_tag: MaterialTag::Diffuse as u32,
            reflectance: push_spectrum(&diffuse.reflectance, spectrum_pool),
            eta: unused_spectrum(),
            k: unused_spectrum(),
        },
        Material::Conductor(conductor) => GpuPrimitiveDesc {
            center,
            radius,
            material_tag: MaterialTag::Conductor as u32,
            reflectance: unused_spectrum(),
            eta: push_spectrum(&conductor.eta, spectrum_pool),
            k: push_spectrum(&conductor.k, spectrum_pool),
        },
        Material::Dielectric(dielectric) => GpuPrimitiveDesc {
            center,
            radius,
            material_tag: MaterialTag::Dielectric as u32,
            reflectance: unused_spectrum(),
            eta: GpuSpectrum { tag: SPECTRUM_TAG_CONSTANT, offset: 0, count: 0, constant_value: dielectric.eta },
            k: unused_spectrum(),
        },
    }
}

fn gpu_light_desc(light: &Light, spectrum_pool: &mut Vec<[f32; 2]>) -> GpuLightDesc {
    let Light::Point(point) = light;
    let position = point.render_from_light.apply_point(Point3::ZERO);

    GpuLightDesc {
        position: [position.0.x, position.0.y, position.0.z],
        scale: point.scale,
        intensity: push_spectrum(&point.intensity, spectrum_pool),
    }
}
