//! GPU ray tracing (Wave 8): wgpu/Vulkan BLAS/TLAS + ray-query
//! compute pass. Compiled only with feature `wgpu`; constructed
//! only on the hardware path ([`crate::raytrace::select_path`]
//! returns `HardwareRayQuery`), so raster-fallback devices
//! (GF65 GTX 1660 Ti, llvmpipe, GL) never allocate an acceleration
//! structure, never compile the ray-query shader, and pay nothing.
//!
//! Pinned wgpu 24.0.5 DOES expose the experimental RT API
//! (`EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE` +
//! `EXPERIMENTAL_RAY_QUERY`, Vulkan-only, `Device::create_blas` /
//! `create_tlas`, `CommandEncoder::build_acceleration_structures`,
//! naga WGSL `ray_query`/`acceleration_structure`). No feature-flag
//! stub was needed; the blocker for hardware proof is purely the
//! absence of RT-capable hardware (RTX-class Vulkan driver), not
//! the API. Everything in this file is therefore real code that
//! has simply never executed on a device that can run it —
//! RT-unproven until RTX proof, and labelled so wherever it
//! surfaces.
//!
//! The scene source of truth is [`RtScene`] (CPU BVH mirror), so
//! the GPU traces byte-identical geometry/materials to the
//! software reference the tests validate against.

use crate::math3::{Mat4, Vec3};
use crate::raytrace::{
    select_path, tlas_transform, RtCapability, RtPath, RtScene, RtSettings, RT_MODE_GI,
    RT_MODE_REFLECTION, RT_MODE_SHADOW, RT_TMIN, RT_WGSL,
};

pub const RT_FEATURES: wgpu::Features =
    wgpu::Features::EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE
        .union(wgpu::Features::EXPERIMENTAL_RAY_QUERY);

/// Read capability from a live adapter. `software` comes from the
/// backend's existing `is_software_adapter` verdict so there is
/// one software definition in the engine, not two.
pub fn capability_from_adapter(adapter: &wgpu::Adapter, software: bool) -> RtCapability {
    let info = adapter.get_info();
    let features = adapter.features();
    RtCapability {
        adapter_name: info.name,
        backend: format!("{:?}", info.backend),
        software_adapter: software,
        accel_struct: features
            .contains(wgpu::Features::EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE),
        ray_query: features.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
    }
}

/// Features to request at device creation: the RT pair only when
/// selection picks hardware. On every fallback path this is empty,
/// so device creation on the GF65 is bit-identical to before
/// Wave 8 (zero-regression guarantee, by construction).
pub fn required_features(settings: &RtSettings, cap: &RtCapability) -> wgpu::Features {
    if select_path(settings, cap).is_hardware() {
        RT_FEATURES
    } else {
        wgpu::Features::empty()
    }
}

/// Per-pixel input to the RT compute pass (48 bytes, WGSL
/// `RtPixel`). The frame graph fills these from the G-buffer
/// (world position reconstructed from linear depth, normal target,
/// camera view direction); tests/example fill them directly.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPixelInput {
    pub origin: Vec3,
    pub normal: Vec3,
    pub roughness: f32,
    pub view_dir: Vec3,
}

impl RtPixelInput {
    fn pack(&self, out: &mut Vec<u8>) {
        for v in [
            self.origin.x,
            self.origin.y,
            self.origin.z,
            1.0,
            self.normal.x,
            self.normal.y,
            self.normal.z,
            self.roughness,
            self.view_dir.x,
            self.view_dir.y,
            self.view_dir.z,
            0.0,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Uniform params (64 bytes, WGSL `RtParams`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RtPassParams {
    pub mode: u32,
    pub count: u32,
    pub max_distance: f32,
    /// Direction TOWARD the directional light (shadow mode).
    pub light_dir: Vec3,
    pub env_color: Vec3,
    pub ambient: Vec3,
}

impl RtPassParams {
    fn pack(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.mode.to_le_bytes());
        out[4..8].copy_from_slice(&self.count.to_le_bytes());
        out[8..12].copy_from_slice(&self.max_distance.to_le_bytes());
        out[12..16].copy_from_slice(&RT_TMIN.to_le_bytes());
        for (i, v) in [self.light_dir, self.env_color, self.ambient]
            .iter()
            .enumerate()
        {
            let base = 16 + i * 16;
            out[base..base + 4].copy_from_slice(&v.x.to_le_bytes());
            out[base + 4..base + 8].copy_from_slice(&v.y.to_le_bytes());
            out[base + 8..base + 12].copy_from_slice(&v.z.to_le_bytes());
        }
        out
    }
}

fn storage_buffer(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    // wgpu buffers may not be zero-sized; pad empty tables to 16.
    let size = (bytes.len() as u64).max(16);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    });
    if !bytes.is_empty() {
        // Caller writes via queue; see GpuRayTracer::new.
    }
    buffer
}

/// Owns the GPU AS + pass resources for one [`RtScene`].
/// Rebuild policy: BLASes are static (build once); TLAS rebuilds
/// when instance transforms change (`update_instance_transform` +
/// `encode_build`). No refit/update-mode claims: wgpu 24 documents
/// incremental update as unimplemented, so every build is a full
/// build and the cost is the caller's to schedule (scene load /
/// transform change, not per frame for static city geometry).
pub struct GpuRayTracer {
    blas: Vec<wgpu::Blas>,
    blas_sizes: Vec<wgpu::BlasTriangleGeometrySizeDescriptor>,
    vertex_buffers: Vec<wgpu::Buffer>,
    index_buffers: Vec<wgpu::Buffer>,
    tlas_package: wgpu::TlasPackage,
    pipeline: wgpu::ComputePipeline,
    bind_layout: wgpu::BindGroupLayout,
    params_buffer: wgpu::Buffer,
    pixel_buffer: wgpu::Buffer,
    output_buffer: wgpu::Buffer,
    material_buffer: wgpu::Buffer,
    tri_material_buffer: wgpu::Buffer,
    instance_buffer: wgpu::Buffer,
    max_pixels: u32,
    built: bool,
}

impl GpuRayTracer {
    /// Build GPU resources for `scene`. Loud `Err` when the device
    /// lacks the RT features — constructing this on a fallback
    /// device is a caller bug and must never silently degrade
    /// (selection already decided; see `select_path`).
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &RtScene,
        max_pixels: u32,
    ) -> Result<Self, String> {
        if !device.features().contains(RT_FEATURES) {
            return Err(
                "ray-tracing: device lacks EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE + EXPERIMENTAL_RAY_QUERY; raster fallback required"
                    .into(),
            );
        }
        if max_pixels == 0 {
            return Err("ray-tracing: max_pixels must be > 0".into());
        }
        if scene.instances.is_empty() {
            return Err("ray-tracing: scene has no instances".into());
        }

        let mut blas = Vec::with_capacity(scene.blas.len());
        let mut blas_sizes = Vec::with_capacity(scene.blas.len());
        let mut vertex_buffers = Vec::with_capacity(scene.blas.len());
        let mut index_buffers = Vec::with_capacity(scene.blas.len());
        // Flattened material / tri->material / instance tables.
        // Instance info is indexed by custom_index in the shader;
        // scene build assigns custom_index == instance index
        // unless the caller overrode it, so size the table by the
        // largest custom index and fill by that key.
        let mut materials_bytes: Vec<u8> = Vec::new();
        let mut tri_material_bytes: Vec<u8> = Vec::new();
        let mut blas_tri_offset: Vec<u32> = Vec::with_capacity(scene.blas.len());
        let mut blas_material_offset: Vec<u32> = Vec::with_capacity(scene.blas.len());
        for b in &scene.blas {
            blas_tri_offset.push((tri_material_bytes.len() / 4) as u32);
            blas_material_offset.push((materials_bytes.len() / 32) as u32);
            for m in &b.materials {
                for v in [
                    m.base_color[0],
                    m.base_color[1],
                    m.base_color[2],
                    m.roughness,
                    m.emissive[0],
                    m.emissive[1],
                    m.emissive[2],
                    m.metallic,
                ] {
                    materials_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            for &tm in &b.tri_material {
                tri_material_bytes.extend_from_slice(&tm.to_le_bytes());
            }

            let mut vbytes: Vec<u8> = Vec::with_capacity(b.vertices.len() * 12);
            for v in &b.vertices {
                for c in v {
                    vbytes.extend_from_slice(&c.to_le_bytes());
                }
            }
            let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt-blas-vertices"),
                size: (vbytes.len() as u64).max(12),
                usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&vertex_buffer, 0, &vbytes);
            let mut ibytes: Vec<u8> = Vec::with_capacity(b.indices.len() * 4);
            for i in &b.indices {
                ibytes.extend_from_slice(&i.to_le_bytes());
            }
            let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rt-blas-indices"),
                size: (ibytes.len() as u64).max(4),
                usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&index_buffer, 0, &ibytes);

            let size = wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: b.vertices.len() as u32,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(b.indices.len() as u32),
                // OPAQUE is required: naga has no candidate
                // intersections, non-opaque geometry never hits.
                flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
            };
            let blas_obj = device.create_blas(
                &wgpu::CreateBlasDescriptor {
                    label: Some("rt-blas"),
                    flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: wgpu::AccelerationStructureUpdateMode::Build,
                },
                wgpu::BlasGeometrySizeDescriptors::Triangles {
                    descriptors: vec![size.clone()],
                },
            );
            blas.push(blas_obj);
            blas_sizes.push(size);
            vertex_buffers.push(vertex_buffer);
            index_buffers.push(index_buffer);
        }

        let table_len = scene
            .instances
            .iter()
            .map(|i| i.custom_index as usize + 1)
            .max()
            .unwrap_or(0);
        let mut instance_bytes = vec![0u8; table_len * 16];
        for inst in &scene.instances {
            let off = inst.custom_index as usize * 16;
            instance_bytes[off..off + 4].copy_from_slice(&blas_tri_offset[inst.blas].to_le_bytes());
            instance_bytes[off + 4..off + 8]
                .copy_from_slice(&blas_material_offset[inst.blas].to_le_bytes());
        }

        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("rt-tlas"),
            max_instances: scene.instances.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        let mut tlas_package = wgpu::TlasPackage::new(tlas);
        for (i, inst) in scene.instances.iter().enumerate() {
            tlas_package[i] = Some(wgpu::TlasInstance::new(
                &blas[inst.blas],
                tlas_transform(inst.transform),
                inst.custom_index,
                inst.mask,
            ));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-rt-ray-query"),
            source: wgpu::ShaderSource::Wgsl(RT_WGSL.into()),
        });
        let storage_entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rt-bind-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure,
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rt-pipeline-layout"),
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("rt-ray-query-pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let params_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-params"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let pixel_buffer = storage_buffer(
            device,
            "rt-pixels",
            &vec![0u8; max_pixels as usize * 48],
            wgpu::BufferUsages::empty(),
        );
        let output_buffer = storage_buffer(
            device,
            "rt-output",
            &vec![0u8; max_pixels as usize * 16],
            wgpu::BufferUsages::COPY_SRC,
        );
        let material_buffer = storage_buffer(
            device,
            "rt-materials",
            &materials_bytes,
            wgpu::BufferUsages::empty(),
        );
        queue.write_buffer(&material_buffer, 0, &materials_bytes);
        let tri_material_buffer = storage_buffer(
            device,
            "rt-tri-material",
            &tri_material_bytes,
            wgpu::BufferUsages::empty(),
        );
        queue.write_buffer(&tri_material_buffer, 0, &tri_material_bytes);
        let instance_buffer = storage_buffer(
            device,
            "rt-instances",
            &instance_bytes,
            wgpu::BufferUsages::empty(),
        );
        queue.write_buffer(&instance_buffer, 0, &instance_bytes);

        Ok(GpuRayTracer {
            blas,
            blas_sizes,
            vertex_buffers,
            index_buffers,
            tlas_package,
            pipeline,
            bind_layout,
            params_buffer,
            pixel_buffer,
            output_buffer,
            material_buffer,
            tri_material_buffer,
            instance_buffer,
            max_pixels,
            built: false,
        })
    }

    pub fn is_built(&self) -> bool {
        self.built
    }
    pub fn max_pixels(&self) -> u32 {
        self.max_pixels
    }
    /// Output storage buffer (vec4 per pixel) for frame-graph
    /// compositing once wired; readback helper below for proof.
    pub fn output_buffer(&self) -> &wgpu::Buffer {
        &self.output_buffer
    }

    /// Move one TLAS instance; caller re-encodes `encode_build`
    /// before the next dispatch (full TLAS rebuild).
    pub fn update_instance_transform(&mut self, index: usize, transform: Mat4) {
        if let Some(Some(inst)) = self.tlas_package.get_mut_single(index) {
            inst.transform = tlas_transform(transform);
        }
        self.built = false;
    }

    /// Encode BLAS + TLAS builds into `encoder`. Must be submitted
    /// before any dispatch that traces this scene.
    pub fn encode_build(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let entries: Vec<wgpu::BlasBuildEntry> = self
            .blas
            .iter()
            .enumerate()
            .map(|(i, blas)| wgpu::BlasBuildEntry {
                blas,
                geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                    wgpu::BlasTriangleGeometry {
                        size: &self.blas_sizes[i],
                        vertex_buffer: &self.vertex_buffers[i],
                        first_vertex: 0,
                        vertex_stride: 12,
                        index_buffer: Some(&self.index_buffers[i]),
                        first_index: Some(0),
                        transform_buffer: None,
                        transform_buffer_offset: None,
                    },
                ]),
            })
            .collect();
        encoder.build_acceleration_structures(entries.iter(), [&self.tlas_package]);
        self.built = true;
    }

    fn encode_pass(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        params: RtPassParams,
        pixels: &[RtPixelInput],
    ) -> Result<(), String> {
        if !self.built {
            return Err("ray-tracing: encode_build must run before dispatch".into());
        }
        if pixels.len() > self.max_pixels as usize {
            return Err(format!(
                "ray-tracing: {} pixels exceeds max_pixels {}",
                pixels.len(),
                self.max_pixels
            ));
        }
        if pixels.is_empty() {
            return Ok(());
        }
        let mut pbytes: Vec<u8> = Vec::with_capacity(pixels.len() * 48);
        for p in pixels {
            p.pack(&mut pbytes);
        }
        queue.write_buffer(&self.pixel_buffer, 0, &pbytes);
        let mut params = params;
        params.count = pixels.len() as u32;
        queue.write_buffer(&self.params_buffer, 0, &params.pack());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rt-bind-group"),
            layout: &self.bind_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.tlas_package.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.pixel_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: self.material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: self.tri_material_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: self.instance_buffer.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("rt-ray-query-pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((pixels.len() as u32).div_ceil(64), 1, 1);
        Ok(())
    }

    /// Reflection pass: output rgb = hit/env colour, a = confidence.
    pub fn encode_reflections(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pixels: &[RtPixelInput],
        env_color: Vec3,
        ambient: Vec3,
        max_distance: f32,
    ) -> Result<(), String> {
        self.encode_pass(
            device,
            queue,
            encoder,
            RtPassParams {
                mode: RT_MODE_REFLECTION,
                count: 0,
                max_distance,
                light_dir: Vec3::UP,
                env_color,
                ambient,
            },
            pixels,
        )
    }

    /// Shadow pass: output = visibility (1 lit, 0 occluded).
    pub fn encode_shadows(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pixels: &[RtPixelInput],
        light_dir: Vec3,
        max_distance: f32,
    ) -> Result<(), String> {
        self.encode_pass(
            device,
            queue,
            encoder,
            RtPassParams {
                mode: RT_MODE_SHADOW,
                count: 0,
                max_distance,
                light_dir,
                env_color: Vec3::ZERO,
                ambient: Vec3::ZERO,
            },
            pixels,
        )
    }

    /// GI scaffold pass (4-ray hemisphere, no denoiser). Real
    /// dispatch, scaffold quality — settings.gi defaults off and
    /// nothing calls this until a denoiser/temporal filter exists.
    pub fn encode_gi_scaffold(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pixels: &[RtPixelInput],
        sky_color: Vec3,
        ambient: Vec3,
        max_distance: f32,
    ) -> Result<(), String> {
        self.encode_pass(
            device,
            queue,
            encoder,
            RtPassParams {
                mode: RT_MODE_GI,
                count: 0,
                max_distance,
                light_dir: Vec3::UP,
                env_color: sky_color,
                ambient,
            },
            pixels,
        )
    }

    /// Read back `count` output vec4s (proof/example path; stalls
    /// the queue, never for per-frame use).
    pub fn read_output(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        count: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let count = count.min(self.max_pixels);
        let size = count as u64 * 16;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rt-readback"),
            size: size.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rt-readback-encoder"),
        });
        encoder.copy_buffer_to_buffer(&self.output_buffer, 0, &staging, 0, size);
        queue.submit([encoder.finish()]);
        let slice = staging.slice(..size);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| format!("ray-tracing readback channel: {e}"))?
            .map_err(|e| format!("ray-tracing readback map: {e:?}"))?;
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let mut px = [0f32; 4];
            for (k, v) in px.iter_mut().enumerate() {
                let off = i * 16 + k * 4;
                *v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
            }
            out.push(px);
        }
        drop(data);
        staging.unmap();
        Ok(out)
    }
}

/// One-line status combining selection + build state, for
/// STATUS/logs. Never claims proof.
pub fn status_label(settings: &RtSettings, cap: &RtCapability) -> String {
    match select_path(settings, cap) {
        RtPath::HardwareRayQuery => format!(
            "{} [adapter {} {}]",
            RtPath::HardwareRayQuery.label(),
            cap.adapter_name,
            cap.backend
        ),
        raster => format!(
            "{} [adapter {} {}]",
            raster.label(),
            cap.adapter_name,
            cap.backend
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raytrace::{RtBlas, RtInstance, RtMaterial, RtMode};

    #[test]
    fn required_features_only_on_hardware_path() {
        let auto = RtSettings {
            mode: RtMode::Auto,
            ..Default::default()
        };
        // GF65 / llvmpipe: empty — device creation unchanged.
        assert!(required_features(&auto, &RtCapability::gf65_gtx1660ti()).is_empty());
        assert!(required_features(&auto, &RtCapability::llvmpipe()).is_empty());
        let rtx = RtCapability {
            adapter_name: "RTX".into(),
            backend: "Vulkan".into(),
            software_adapter: false,
            accel_struct: true,
            ray_query: true,
        };
        assert_eq!(required_features(&auto, &rtx), RT_FEATURES);
        // Off by default even on RTX.
        assert!(required_features(&RtSettings::default(), &rtx).is_empty());
    }

    #[test]
    fn packing_layouts_match_wgsl() {
        let px = RtPixelInput {
            origin: Vec3::new(1.0, 2.0, 3.0),
            normal: Vec3::UP,
            roughness: 0.25,
            view_dir: Vec3::new(0.0, 0.0, 1.0),
        };
        let mut bytes = Vec::new();
        px.pack(&mut bytes);
        assert_eq!(bytes.len(), 48);
        let f = |off: usize| f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        assert_eq!(f(0), 1.0);
        assert_eq!(f(16 + 12), 0.25); // normal_rough.w
        let params = RtPassParams {
            mode: RT_MODE_SHADOW,
            count: 7,
            max_distance: 50.0,
            light_dir: Vec3::UP,
            env_color: Vec3::ZERO,
            ambient: Vec3::splat(0.5),
        }
        .pack();
        assert_eq!(params.len(), 64);
        assert_eq!(u32::from_le_bytes(params[0..4].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(params[4..8].try_into().unwrap()), 7);
    }

    #[test]
    fn gpu_construction_refused_without_rt_features() {
        // On llvmpipe/GL (CI, this sandbox) construction must be a
        // loud Err, never a half-built tracer. On a real RTX
        // device this test instead builds + dispatches + compares
        // against the CPU reference — the RTX proof harness.
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            }))
        else {
            eprintln!("raytrace_gpu test: no adapter, skipping");
            return;
        };
        let info = adapter.get_info();
        let software = crate::wgpu_backend::is_software_adapter(&info.name, info.device_type);
        let cap = capability_from_adapter(&adapter, software);
        let settings = RtSettings {
            mode: RtMode::Auto,
            ..Default::default()
        };
        let path = select_path(&settings, &cap);
        eprintln!(
            "raytrace_gpu test adapter: {}",
            status_label(&settings, &cap)
        );
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("rt-test"),
                required_features: required_features(&settings, &cap),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("device");
        // Ground + red wall, same scene as the CPU tests.
        let ground = RtBlas::from_parts(
            vec![
                [-1.0, 0.0, -1.0],
                [1.0, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            vec![0, 2, 1, 0, 3, 2],
            RtMaterial::default(),
        );
        let wall = RtBlas::from_parts(
            vec![
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.0, 3.0, 0.0],
                [-2.0, 3.0, 0.0],
            ],
            vec![0, 1, 2, 0, 2, 3],
            RtMaterial {
                base_color: [1.0, 0.0, 0.0],
                emissive: [0.5, 0.0, 0.0],
                ..Default::default()
            },
        );
        let scene = RtScene::build(
            vec![ground, wall],
            vec![
                RtInstance::new(0, Mat4::IDENTITY),
                RtInstance::new(1, Mat4::from_translation(Vec3::new(0.0, 0.0, -5.0))),
            ],
        )
        .unwrap();
        match path {
            RtPath::Raster { .. } => {
                let err = GpuRayTracer::new(&device, &queue, &scene, 4)
                    .err()
                    .expect("fallback device must refuse GPU tracer");
                assert!(err.contains("raster fallback"), "{err}");
            }
            RtPath::HardwareRayQuery => {
                // RTX proof path: build AS, dispatch reflection,
                // compare with CPU reference.
                let mut tracer = GpuRayTracer::new(&device, &queue, &scene, 4).expect("tracer");
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("rt-test-encoder"),
                });
                tracer.encode_build(&mut encoder);
                let pixels = [RtPixelInput {
                    origin: Vec3::ZERO,
                    normal: Vec3::UP,
                    roughness: 0.1,
                    view_dir: Vec3::new(0.0, 0.447, 0.894),
                }];
                tracer
                    .encode_reflections(
                        &device,
                        &queue,
                        &mut encoder,
                        &pixels,
                        Vec3::new(0.1, 0.1, 0.3),
                        Vec3::splat(0.5),
                        100.0,
                    )
                    .expect("dispatch");
                queue.submit([encoder.finish()]);
                let out = tracer.read_output(&device, &queue, 1).expect("readback");
                assert!(
                    out[0][0] > 0.9,
                    "GPU reflection hits red wall: {:?}",
                    out[0]
                );
                assert!(out[0][3] > 0.9, "confidence: {:?}", out[0]);
            }
        }
    }
}
