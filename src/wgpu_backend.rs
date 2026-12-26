//! wgpu backend behind the draw-list (slice 2, 2026-12-25).
//!
//! Renders the same painter-ordered draw-list the RN Views
//! fallback draws, as instanced quads on a real GPU device:
//! Vulkan where an ICD exists, GL (Mesa EGL/GLES — what the
//! SevynOS image stages today) otherwise, and a software adapter
//! (llvmpipe/SwiftShader class) only as the last resort. The
//! adapter actually chosen is reported verbatim (backend, device
//! name, device type, software flag) so the app labels the
//! surface honestly — a CPU adapter is never dressed as GPU.
//!
//! Presentation: the frame renders into an offscreen texture and
//! is read back to RGBA for the surface host (sevyn-gamed), which
//! publishes it into the /sevyn-game-<id> SHM segment the Fabric
//! SevynGameView composites — the MapFrame/WebFrame pattern, not
//! a WebView/canvas disguise. A direct wl_subsurface swapchain
//! is the follow-up once Genesis exposes subsurface placement to
//! app windows; until then this is the smallest real surface.
//!
//! Shader: instanced quad, rounded-corner SDF (coins/player read
//! round, same radius the draw-list carries), top-light vertical
//! gradient as the directional term, fog already applied CPU-side
//! in instance.rs. Depth test off, draw in list order: painter's
//! algorithm identical to the RN Views path.

use crate::instance::{instances_from_draw_list, parse_hex_color, InstanceQuad, SKY_HEX};
use crate::render::Quad;

const SHADER: &str = r#"
struct Viewport { size: vec2<f32>, _pad: vec2<f32> };
@group(0) @binding(0) var<uniform> viewport: Viewport;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec4<f32>,
  @location(1) local: vec2<f32>,
  @location(2) half_size: vec2<f32>,
  @location(3) radius: f32,
  @location(4) shade: f32,
  @location(5) material: f32,
  @location(6) phase: f32,
  @location(7) uv: vec2<f32>,
  @location(8) screen: vec2<f32>,
};

@vertex
fn vs_main(
  @builtin(vertex_index) vi: u32,
  @location(0) rect: vec4<f32>,
  @location(1) color: vec4<f32>,
  @location(2) extra: vec4<f32>,
) -> VsOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
    vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0),
  );
  let c = corners[vi];
  let px = rect.xy + c * rect.zw;
  var out: VsOut;
  out.pos = vec4<f32>(
    px.x / viewport.size.x * 2.0 - 1.0,
    1.0 - px.y / viewport.size.y * 2.0,
    0.0, 1.0,
  );
  out.color = color;
  out.local = (c - vec2<f32>(0.5, 0.5)) * rect.zw;
  out.half_size = rect.zw * 0.5;
  out.radius = extra.x;
  out.shade = extra.y;
  out.material = extra.z;
  out.phase = extra.w;
  out.uv = c;
  out.screen = px / viewport.size;
  return out;
}

fn hash(p: vec2<f32>) -> f32 {
  return fract(sin(dot(p, vec2<f32>(127.1, 311.7))) * 43758.5453);
}
fn grain(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i), hash(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash(i + vec2<f32>(0.0, 1.0)), hash(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y,
  );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let r = min(in.radius, min(in.half_size.x, in.half_size.y));
  let q = abs(in.local) - (in.half_size - vec2<f32>(r, r));
  let d = length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - r;
  let coverage = clamp(0.5 - d, 0.0, 1.0);
  if (coverage <= 0.0) { discard; }
  let mat = i32(in.material + 0.5);
  var rgb = in.color.rgb;
  var alpha = in.color.a;
  let t = clamp(in.local.y / max(in.half_size.y, 1.0) * 0.5 + 0.5, 0.0, 1.0);
  var light = mix(1.08, 0.88, t) * in.shade;

  if (mat == 4) {
    let top = vec3<f32>(0.36, 0.66, 0.92);
    let horizon = vec3<f32>(0.84, 0.95, 1.0);
    rgb = mix(top, horizon, clamp(in.screen.y / 0.62, 0.0, 1.0));
    let sun_d = distance(in.screen * vec2<f32>(1.6, 1.0), vec2<f32>(1.25, 0.16));
    rgb += vec3<f32>(1.0, 0.92, 0.66) * pow(clamp(1.0 - sun_d, 0.0, 1.0), 3.0) * 0.55;
    light = 1.0;
  } else if (mat == 1) {
    let n = grain(vec2<f32>(in.local.x * 0.32, in.local.y * 0.32 + in.phase * 7.0));
    let speckle = hash(floor(vec2<f32>(in.local.x * 0.9, in.local.y * 0.9 + in.phase * 19.0)));
    rgb *= 0.80 + n * 0.34 + step(0.93, speckle) * 0.28;
    let wear = smoothstep(0.30, 0.0, abs(fract(in.uv.x * 3.0) - 0.5));
    rgb *= 1.0 - wear * 0.10;
  } else if (mat == 2) {
    let blades = grain(vec2<f32>(in.local.x * 1.4 + in.phase * 2.0, in.local.y * 0.22));
    let patches = grain(vec2<f32>(in.uv.x * 9.0, in.phase * 0.55));
    rgb *= 0.72 + blades * 0.36 + patches * 0.12;
    rgb = mix(rgb, rgb * vec3<f32>(0.82, 1.08, 0.78), patches * 0.6);
  } else if (mat == 3) {
    let chip = grain(vec2<f32>(in.local.x * 0.7, in.local.y * 0.7 + in.phase * 11.0));
    alpha *= 0.72 + chip * 0.28;
    rgb *= 0.90 + chip * 0.14;
  } else if (mat == 5) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    let dist = length(c);
    let rim = smoothstep(0.68, 0.80, dist) * smoothstep(1.0, 0.92, dist);
    rgb = mix(rgb, rgb * vec3<f32>(0.72, 0.52, 0.10), rim * 0.85);
    let shine = pow(clamp(1.0 - distance(c, vec2<f32>(-0.34, -0.38)), 0.0, 1.0), 2.4);
    rgb += vec3<f32>(1.0, 0.94, 0.72) * shine * (0.35 + 0.30 * abs(sin(in.phase)));
    let emboss = smoothstep(0.05, 0.0, abs(dist - 0.52));
    rgb *= 1.0 - emboss * 0.16;
    light = mix(1.04, 0.96, t) * in.shade;
  } else if (mat == 6 || mat == 7 || mat == 8) {
    let stripe = step(0.5, fract((in.local.x + in.local.y) / 15.0));
    let dark = vec3<f32>(0.10, 0.11, 0.14);
    if (mat == 8) {
      rgb = mix(rgb, rgb * 1.35 + vec3<f32>(0.08, 0.03, 0.14), stripe * 0.75);
    } else {
      rgb = mix(rgb, dark, stripe * 0.82);
    }
    let frame = step(in.uv.x, 0.045) + step(0.955, in.uv.x)
      + step(in.uv.y, 0.07) + step(0.93, in.uv.y);
    rgb *= 1.0 - clamp(frame, 0.0, 1.0) * 0.30;
  } else if (mat == 9) {
    let leaves = grain(vec2<f32>(in.local.x * 0.30 + in.phase, in.local.y * 0.30));
    let clumps = grain(vec2<f32>(in.local.x * 0.08 + in.phase * 0.4, in.local.y * 0.08));
    rgb *= 0.66 + leaves * 0.55 + clumps * 0.28;
    rgb = mix(rgb, rgb * vec3<f32>(0.80, 1.14, 0.76), (1.0 - t) * 0.45);
  } else if (mat == 10) {
    let bark = 0.78 + 0.22 * sin(in.local.x * 1.7 + in.phase)
      + grain(vec2<f32>(in.local.x * 0.6, in.local.y * 0.18)) * 0.18;
    rgb *= bark;
  } else if (mat == 11) {
    let seam = smoothstep(0.035, 0.0, abs(in.uv.x - 0.5));
    rgb *= 0.94 + grain(in.local * 0.55) * 0.10 - seam * 0.14;
    rgb *= 0.86 + 0.14 * sin(in.uv.x * 3.14159);
  } else if (mat == 12) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    alpha *= clamp(1.15 - length(c), 0.0, 1.0);
    light = 1.0;
  } else if (mat == 13) {
    let c = in.local / max(in.half_size, vec2<f32>(1.0, 1.0));
    alpha *= clamp(1.1 - length(c), 0.0, 1.0);
    light = 1.0;
  }
  return vec4<f32>(rgb * light, alpha * coverage);
}
"#;


/// What adapter the backend actually got — reported to the app
/// so the surface label is honest (software is labeled software).
#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub backend: String,    // "Vulkan" | "Gl" | ...
    pub name: String,       // device name from the driver
    pub device_type: String, // "DiscreteGpu" | "IntegratedGpu" | "Cpu" | ...
    pub software: bool,     // device_type == Cpu
}

pub struct WgpuRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    pub info: AdapterInfo,
}

fn request_adapter(instance: &wgpu::Instance, fallback: bool) -> Option<wgpu::Adapter> {
    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: fallback,
        compatible_surface: None,
    }))
}

impl WgpuRenderer {
    /// Create the renderer on the best adapter available. Err
    /// (with the reason) when no adapter/device exists at all —
    /// the caller falls back to RN Views and labels it.
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        // Real GPU first; software adapter only if nothing else.
        let adapter = request_adapter(&instance, false)
            .or_else(|| request_adapter(&instance, true))
            .ok_or_else(|| "no wgpu adapter (Vulkan/GL unavailable)".to_string())?;
        let ai = adapter.get_info();
        let info = AdapterInfo {
            backend: format!("{:?}", ai.backend),
            name: ai.name.clone(),
            device_type: format!("{:?}", ai.device_type),
            software: ai.device_type == wgpu::DeviceType::Cpu,
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("sevyn-game-engine"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::downlevel_defaults(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .map_err(|e| format!("wgpu device request failed: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sevyn-game-quads"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("viewport"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bind_layout],
            push_constant_ranges: &[],
        });
        // Instance layout: rect(4) + color(4) + radius/shade/material/phase(4).
        let instance_layout = wgpu::VertexBufferLayout {
            array_stride: 48,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 16,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 2,
                },
            ],
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sevyn-game-quads"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[instance_layout],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            uniform,
            bind_group,
            info,
        })
    }

    /// Render one draw-list frame at w x h into RGBA bytes
    /// (row-major, alpha 255). Sky clears the frame.
    pub fn render(&self, quads: &[Quad], width: u32, height: u32) -> Result<Vec<u8>, String> {
        let instances = instances_from_draw_list(quads);
        self.render_instances(&instances, width, height)
    }

    pub fn render_instances(
        &self,
        instances: &[InstanceQuad],
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, String> {
        if width == 0 || height == 0 || width > 1920 || height > 1080 {
            return Err(format!("bad frame size {width}x{height}"));
        }
        let sky = parse_hex_color(SKY_HEX).unwrap();
        self.queue.write_buffer(
            &self.uniform,
            0,
            &[
                (width as f32).to_le_bytes(),
                (height as f32).to_le_bytes(),
                [0u8; 4],
                [0u8; 4],
            ]
            .concat(),
        );
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sevyn-game-frame"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());

        // Instance buffer (48 bytes per instance).
        let mut bytes = Vec::with_capacity(instances.len() * 48);
        for i in instances {
            for v in i.rect.iter().chain(i.color.iter()) {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            bytes.extend_from_slice(&i.radius.to_le_bytes());
            bytes.extend_from_slice(&i.shade.to_le_bytes());
            bytes.extend_from_slice(&i.material.to_le_bytes());
            bytes.extend_from_slice(&i.phase.to_le_bytes());
        }
        let instance_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instances"),
            size: bytes.len().max(48) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !bytes.is_empty() {
            self.queue.write_buffer(&instance_buf, 0, &bytes);
        }

        let padded_row = (width * 4).div_ceil(256) * 256;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (padded_row * height) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sevyn-game-frame"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: sky[0] as f64,
                            g: sky[1] as f64,
                            b: sky[2] as f64,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if !instances.is_empty() {
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_vertex_buffer(0, instance_buf.slice(..));
                pass.draw(0..6, 0..instances.len() as u32);
            }
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| "wgpu readback channel closed".to_string())?
            .map_err(|e| format!("wgpu readback map failed: {e:?}"))?;
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((width * height * 4) as usize);
        for row in 0..height {
            let start = (row * padded_row) as usize;
            out.extend_from_slice(&data[start..start + (width * 4) as usize]);
        }
        drop(data);
        readback.unmap();
        // Opaque surface: force alpha (SDF fringe blends colour,
        // the segment contract is alpha 255).
        for px in out.chunks_exact_mut(4) {
            px[3] = 255;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::draw_list;
    use crate::runner::{Input, Runner, FIXED_DT};

    /// Real wgpu render when an adapter exists; honest skip (not
    /// a fake pass) when the test box has no Vulkan/GL adapter.
    #[test]
    fn wgpu_renders_draw_list_or_reports_no_adapter() {
        let renderer = match WgpuRenderer::new() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP wgpu render test: {e}");
                return;
            }
        };
        eprintln!(
            "wgpu adapter: {} {} {} software={}",
            renderer.info.backend, renderer.info.name, renderer.info.device_type,
            renderer.info.software
        );
        let mut r = Runner::new(7, 0);
        r.advance(0.0, Input { start: true, ..Default::default() });
        for _ in 0..60 {
            r.advance(FIXED_DT, Input::default());
        }
        let quads = draw_list(&r, 320.0, 240.0);
        let rgba = renderer.render(&quads, 320, 240).expect("render");
        assert_eq!(rgba.len(), 320 * 240 * 4);
        // Sky gradient at top, track/player below: not blank.
        // (Slice 3 sky bands shade procedurally; the top row is
        // the gradient top, bluer than the flat SKY clear.)
        let sky = parse_hex_color(SKY_HEX).unwrap();
        let top = &rgba[0..4];
        assert!(top[2] > top[0], "sky gradient blue-dominant: {top:?}");
        let non_sky = rgba
            .chunks_exact(4)
            .filter(|p| (p[0] as f32 / 255.0 - sky[0]).abs() > 0.05)
            .count();
        assert!(non_sky > 1000, "track/entities painted: {non_sky}");
        assert!(rgba.chunks_exact(4).all(|p| p[3] == 255));
    }
}
