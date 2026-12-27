//! glTF 2.0 asset loader (slice 4) — real, hand-rolled over
//! json.rs so the core stays zero-dependency.
//!
//! Supported: .gltf (JSON + external/data-URI buffers) and .glb
//! (binary container, BIN chunk), buffers/bufferViews/accessors
//! (all component types, normalized integers, interleaved
//! byteStride), meshes/primitives (POSITION/NORMAL/TEXCOORD_0,
//! indexed or not, triangle mode), materials
//! (pbrMetallicRoughness.baseColorFactor + baseColorTexture,
//! doubleSided, alphaMode noted), textures/images (embedded
//! bufferView, data URI, or external file via the resolver;
//! PNG/JPEG decoded by texture.rs), node hierarchy with TRS or
//! matrix transforms flattened to world space, scenes, cameras
//! (perspective fov / orthographic noted).
//!
//! Engine completion adds: skins/joints/inverse-bind matrices,
//! animation channels/samplers (LINEAR/STEP/CUBICSPLINE),
//! morph targets + weights, full PBR material factors/textures
//! (metallic-roughness, normal, emissive), alphaMode
//! OPAQUE/MASK/BLEND, KHR_lights_punctual lights.
//!
//! Honest limits, named in Model.warnings rather than faked:
//! sparse accessors (error), non-triangle primitive modes
//! (skipped with warning), other KHR extensions (named),
//! JOINTS_1 second influence set (first 4 influences used).

use crate::anim::{AnimationClip, Channel, ChannelPath, Interpolation, NodePose, Sampler, Skin};
use crate::json::{parse as parse_json, Json};
use crate::light::{DirectionalLight, PointLight, SceneLights, SpotLight};
use crate::mesh::{
    mat_mul, mat_transform_dir, mat_transform_point, AlphaMode, Bounds, DrawMesh, Mat4, MeshVertex,
    Model, MorphTarget, NodeDef,
};
use crate::texture::decode_texture;

pub const MAX_MODEL_BYTES: usize = 32 * 1024 * 1024;
const MAX_VERTICES: usize = 2_000_000;
const MAX_INDICES: usize = 6_000_000;

/// Resolves an external URI (buffer/image) relative to the asset.
/// The daemon restricts paths; tests serve fixtures from memory.
pub type Resolver<'a> = dyn Fn(&str) -> Result<Vec<u8>, String> + 'a;

fn no_external(uri: &str) -> Result<Vec<u8>, String> {
    Err(format!(
        "external resource {uri:?} needs a resolver (none provided)"
    ))
}

/// Load a model from bytes; format sniffed from the GLB magic.
pub fn load_model(name: &str, bytes: &[u8], resolve: &Resolver) -> Result<Model, String> {
    if bytes.len() > MAX_MODEL_BYTES {
        return Err(format!(
            "model {name}: {} bytes exceeds {} cap",
            bytes.len(),
            MAX_MODEL_BYTES
        ));
    }
    if bytes.starts_with(b"glTF") {
        load_glb(name, bytes, resolve)
    } else {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| format!("model {name}: not GLB and not UTF-8 glTF JSON"))?;
        let root = parse_json(text).map_err(|e| format!("model {name}: {e}"))?;
        build_model(name, &root, None, resolve)
    }
}

/// Convenience: no external resources allowed.
pub fn load_model_embedded(name: &str, bytes: &[u8]) -> Result<Model, String> {
    load_model(name, bytes, &no_external)
}

fn load_glb(name: &str, bytes: &[u8], resolve: &Resolver) -> Result<Model, String> {
    if bytes.len() < 20 {
        return Err(format!("model {name}: truncated GLB header"));
    }
    let u32le = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let version = u32le(4);
    if version != 2 {
        return Err(format!("model {name}: GLB version {version}, want 2"));
    }
    let total = u32le(8) as usize;
    if total > bytes.len() {
        return Err(format!(
            "model {name}: GLB declares {total} bytes, file has {} (truncated)",
            bytes.len()
        ));
    }
    let mut pos = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while pos + 8 <= total {
        let len = u32le(pos) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        let start = pos + 8;
        let end = start
            .checked_add(len)
            .filter(|e| *e <= total)
            .ok_or_else(|| format!("model {name}: GLB chunk overruns file (truncated)"))?;
        match kind {
            b"JSON" => json_chunk = Some(&bytes[start..end]),
            b"BIN\0" => bin_chunk = Some(&bytes[start..end]),
            _ => {} // Unknown chunks are skipped per spec.
        }
        pos = end;
    }
    let json_bytes = json_chunk.ok_or_else(|| format!("model {name}: GLB has no JSON chunk"))?;
    let text = std::str::from_utf8(json_bytes)
        .map_err(|_| format!("model {name}: GLB JSON chunk is not UTF-8"))?;
    let root = parse_json(text).map_err(|e| format!("model {name}: {e}"))?;
    build_model(name, &root, bin_chunk, resolve)
}

// ---------------------------------------------------------------------
// base64 (data URIs)
// ---------------------------------------------------------------------

pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    fn val(c: u8) -> Result<u32, String> {
        match c {
            b'A'..=b'Z' => Ok((c - b'A') as u32),
            b'a'..=b'z' => Ok((c - b'a' + 26) as u32),
            b'0'..=b'9' => Ok((c - b'0' + 52) as u32),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("bad base64 byte 0x{c:02x}")),
        }
    }
    let bytes: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for group in bytes.chunks(4) {
        if group.len() < 2 {
            return Err("truncated base64".into());
        }
        let pad = group.iter().filter(|b| **b == b'=').count();
        let mut acc = 0u32;
        for (i, &c) in group.iter().enumerate() {
            let v = if c == b'=' { 0 } else { val(c)? };
            acc |= v << (18 - 6 * i);
        }
        out.push((acc >> 16) as u8);
        if group.len() > 2 && pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if group.len() > 3 && pad < 1 {
            out.push(acc as u8);
        }
    }
    Ok(out)
}

pub fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for group in data.chunks(3) {
        let b = [
            group[0] as u32,
            *group.get(1).unwrap_or(&0) as u32,
            *group.get(2).unwrap_or(&0) as u32,
        ];
        let acc = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(TABLE[(acc >> 18) as usize & 63] as char);
        out.push(TABLE[(acc >> 12) as usize & 63] as char);
        out.push(if group.len() > 1 {
            TABLE[(acc >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if group.len() > 2 {
            TABLE[acc as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn data_uri_bytes(uri: &str) -> Option<Result<Vec<u8>, String>> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if meta.ends_with(";base64") {
        Some(base64_decode(payload))
    } else {
        // Percent-encoded text payload (rare for buffers).
        Some(Ok(payload.as_bytes().to_vec()))
    }
}

// ---------------------------------------------------------------------
// Accessor decoding
// ---------------------------------------------------------------------

struct Accessor {
    buffer_view: usize,
    byte_offset: usize,
    component_type: u32,
    count: usize,
    kind: String,
    normalized: bool,
}

fn component_size(component_type: u32) -> Result<usize, String> {
    match component_type {
        5120 | 5121 => Ok(1), // BYTE / UNSIGNED_BYTE
        5122 | 5123 => Ok(2), // SHORT / UNSIGNED_SHORT
        5125 | 5126 => Ok(4), // UNSIGNED_INT / FLOAT
        other => Err(format!("unsupported accessor componentType {other}")),
    }
}

fn component_count(kind: &str) -> Result<usize, String> {
    match kind {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" => Ok(4),
        "MAT4" => Ok(16),
        other => Err(format!("unsupported accessor type {other:?}")),
    }
}

/// Decode an accessor to f32s (normalized integers mapped to
/// [0,1] / [-1,1] per spec).
fn decode_accessor(
    accessor: &Accessor,
    views: &[BufferView],
    buffers: &[Vec<u8>],
) -> Result<Vec<f32>, String> {
    let view = views
        .get(accessor.buffer_view)
        .ok_or_else(|| format!("accessor bufferView {} out of range", accessor.buffer_view))?;
    let buffer = buffers
        .get(view.buffer)
        .ok_or_else(|| format!("bufferView buffer {} out of range", view.buffer))?;
    let comp = component_size(accessor.component_type)?;
    let comps = component_count(&accessor.kind)?;
    let elem = comp * comps;
    let stride = view.byte_stride.unwrap_or(elem);
    if stride < elem {
        return Err("bufferView byteStride smaller than element".into());
    }
    let start = view
        .byte_offset
        .checked_add(accessor.byte_offset)
        .ok_or("accessor offset overflow")?;
    let needed = if accessor.count == 0 {
        0
    } else {
        (accessor.count - 1) * stride + elem
    };
    if start + needed > view.byte_offset + view.byte_length || start + needed > buffer.len() {
        return Err(format!(
            "accessor overruns buffer ({} elements at byte {})",
            accessor.count, start
        ));
    }
    let mut out = Vec::with_capacity(accessor.count * comps);
    for i in 0..accessor.count {
        for c in 0..comps {
            let at = start + i * stride + c * comp;
            let raw = &buffer[at..at + comp];
            let v = match accessor.component_type {
                5126 => f32::from_le_bytes(raw.try_into().unwrap()),
                5125 => u32::from_le_bytes(raw.try_into().unwrap()) as f32,
                5123 => {
                    let v = u16::from_le_bytes(raw.try_into().unwrap()) as f32;
                    if accessor.normalized {
                        v / 65535.0
                    } else {
                        v
                    }
                }
                5122 => {
                    let v = i16::from_le_bytes(raw.try_into().unwrap()) as f32;
                    if accessor.normalized {
                        (v / 32767.0).max(-1.0)
                    } else {
                        v
                    }
                }
                5121 => {
                    let v = raw[0] as f32;
                    if accessor.normalized {
                        v / 255.0
                    } else {
                        v
                    }
                }
                5120 => {
                    let v = raw[0] as i8 as f32;
                    if accessor.normalized {
                        (v / 127.0).max(-1.0)
                    } else {
                        v
                    }
                }
                _ => unreachable!(),
            };
            out.push(v);
        }
    }
    Ok(out)
}

struct BufferView {
    buffer: usize,
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
}

// ---------------------------------------------------------------------
// Model build
// ---------------------------------------------------------------------

fn build_model(
    name: &str,
    root: &Json,
    bin_chunk: Option<&[u8]>,
    resolve: &Resolver,
) -> Result<Model, String> {
    let mut warnings: Vec<String> = Vec::new();
    let asset = root.get("asset").ok_or("glTF missing asset object")?;
    let version = asset.get("version").and_then(|v| v.as_str()).unwrap_or("");
    if !version.starts_with("2.") {
        return Err(format!("glTF asset.version {version:?}, want 2.x"));
    }
    if let Some(exts) = root.get("extensionsUsed").and_then(|e| e.as_arr()) {
        for e in exts {
            if let Some(s) = e.as_str() {
                if s != "KHR_lights_punctual" {
                    warnings.push(format!("extension {s} not supported — base glTF rendered"));
                }
            }
        }
    }

    // Buffers.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for (i, buf) in root
        .get("buffers")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let declared = buf
            .get("byteLength")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let data = match buf.get("uri").and_then(|u| u.as_str()) {
            None => {
                // GLB BIN chunk (only buffer 0 may omit uri).
                let bin = bin_chunk
                    .ok_or_else(|| format!("buffer {i} has no uri and no GLB BIN chunk"))?;
                bin.to_vec()
            }
            Some(uri) => match data_uri_bytes(uri) {
                Some(r) => r.map_err(|e| format!("buffer {i}: {e}"))?,
                None => resolve(uri).map_err(|e| format!("buffer {i} {uri:?}: {e}"))?,
            },
        };
        if data.len() < declared {
            return Err(format!(
                "buffer {i}: {} bytes, declared byteLength {declared} (truncated)",
                data.len()
            ));
        }
        buffers.push(data);
    }

    // Buffer views.
    let mut views: Vec<BufferView> = Vec::new();
    for view in root
        .get("bufferViews")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
    {
        views.push(BufferView {
            buffer: view.get("buffer").and_then(|v| v.as_usize()).unwrap_or(0),
            byte_offset: view
                .get("byteOffset")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            byte_length: view
                .get("byteLength")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            byte_stride: view.get("byteStride").and_then(|v| v.as_usize()),
        });
    }

    // Accessors.
    let mut accessors: Vec<Accessor> = Vec::new();
    for (i, acc) in root
        .get("accessors")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        if acc.get("sparse").is_some() {
            return Err(format!("accessor {i}: sparse accessors not supported"));
        }
        accessors.push(Accessor {
            buffer_view: acc
                .get("bufferView")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("accessor {i} missing bufferView"))?,
            byte_offset: acc
                .get("byteOffset")
                .and_then(|v| v.as_usize())
                .unwrap_or(0),
            component_type: acc
                .get("componentType")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("accessor {i} missing componentType"))?
                as u32,
            count: acc.get("count").and_then(|v| v.as_usize()).unwrap_or(0),
            kind: acc
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("SCALAR")
                .to_string(),
            normalized: acc
                .get("normalized")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        });
    }
    let decode = |index: usize| -> Result<Vec<f32>, String> {
        let acc = accessors
            .get(index)
            .ok_or_else(|| format!("accessor {index} out of range"))?;
        decode_accessor(acc, &views, &buffers)
    };

    // Images -> decoded textures (decode failure = warning +
    // base-colour factor, never a silent fake texture).
    let images = root.get("images").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let mut decoded_images: Vec<Option<crate::mesh::TextureImage>> = Vec::new();
    for (i, image) in images.iter().enumerate() {
        let label = image
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("embedded image {i}"));
        let bytes: Result<Vec<u8>, String> =
            if let Some(view_idx) = image.get("bufferView").and_then(|v| v.as_usize()) {
                match views
                    .get(view_idx)
                    .and_then(|v| buffers.get(v.buffer).map(|b| (v, b)))
                {
                    Some((view, buffer)) => {
                        let end = view.byte_offset + view.byte_length;
                        if end > buffer.len() {
                            Err("image bufferView overruns buffer".into())
                        } else {
                            Ok(buffer[view.byte_offset..end].to_vec())
                        }
                    }
                    None => Err(format!("image bufferView {view_idx} out of range")),
                }
            } else if let Some(uri) = image.get("uri").and_then(|v| v.as_str()) {
                match data_uri_bytes(uri) {
                    Some(r) => r,
                    None => resolve(uri),
                }
            } else {
                Err("image has neither bufferView nor uri".into())
            };
        match bytes.and_then(|b| decode_texture(&b, &label)) {
            Ok(tex) => decoded_images.push(Some(tex)),
            Err(e) => {
                warnings.push(format!("{e} — material base colour used"));
                decoded_images.push(None);
            }
        }
    }
    let textures = root.get("textures").and_then(|b| b.as_arr()).unwrap_or(&[]);

    // Materials (full PBR metallic-roughness).
    #[derive(Clone)]
    struct MaterialDef {
        name: String,
        base_color: [f32; 4],
        texture: Option<usize>,
        double_sided: bool,
        metallic: f32,
        roughness: f32,
        metallic_roughness_texture: Option<usize>,
        normal_texture: Option<usize>,
        normal_scale: f32,
        emissive: [f32; 3],
        emissive_texture: Option<usize>,
        alpha_mode: AlphaMode,
        alpha_cutoff: f32,
    }
    let tex_image = |tex_info: Option<&Json>| -> Option<usize> {
        tex_info
            .and_then(|t| t.get("index"))
            .and_then(|v| v.as_usize())
            .and_then(|tex_idx| textures.get(tex_idx))
            .and_then(|t| t.get("source"))
            .and_then(|v| v.as_usize())
    };
    let mut materials: Vec<MaterialDef> = Vec::new();
    for mat in root
        .get("materials")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
        .iter()
    {
        let pbr = mat.get("pbrMetallicRoughness");
        let alpha_mode = match mat.get("alphaMode").and_then(|v| v.as_str()) {
            Some("MASK") => AlphaMode::Mask,
            Some("BLEND") => AlphaMode::Blend,
            _ => AlphaMode::Opaque,
        };
        materials.push(MaterialDef {
            name: mat
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            base_color: pbr
                .and_then(|p| p.get("baseColorFactor"))
                .and_then(|f| f.as_f32s::<4>())
                .unwrap_or([1.0, 1.0, 1.0, 1.0]),
            texture: tex_image(pbr.and_then(|p| p.get("baseColorTexture"))),
            double_sided: mat
                .get("doubleSided")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            metallic: pbr
                .and_then(|p| p.get("metallicFactor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            roughness: pbr
                .and_then(|p| p.get("roughnessFactor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            metallic_roughness_texture: tex_image(
                pbr.and_then(|p| p.get("metallicRoughnessTexture")),
            ),
            normal_texture: tex_image(mat.get("normalTexture")),
            normal_scale: mat
                .get("normalTexture")
                .and_then(|t| t.get("scale"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            emissive: mat
                .get("emissiveFactor")
                .and_then(|f| f.as_f32s::<3>())
                .unwrap_or([0.0, 0.0, 0.0]),
            emissive_texture: tex_image(mat.get("emissiveTexture")),
            alpha_mode,
            alpha_cutoff: mat
                .get("alphaCutoff")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32,
        });
    }

    // Meshes (geometry in local space; nodes place them).
    struct PrimDef {
        vertices: Vec<MeshVertex>,
        indices: Vec<u32>,
        material: Option<usize>,
        joints: Vec<[u16; 4]>,
        joint_weights: Vec<[f32; 4]>,
        morph_targets: Vec<MorphTarget>,
    }
    let mesh_defs = root.get("meshes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    // (name, prims, default morph weights)
    let mut prims_by_mesh: Vec<(String, Vec<PrimDef>, Vec<f32>)> = Vec::new();
    for (mi, mesh) in mesh_defs.iter().enumerate() {
        let mesh_name = mesh
            .get("name")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("mesh {mi}"));
        let mut prims = Vec::new();
        for (pi, prim) in mesh
            .get("primitives")
            .and_then(|p| p.as_arr())
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            let mode = prim.get("mode").and_then(|v| v.as_usize()).unwrap_or(4);
            if mode != 4 {
                warnings.push(format!(
                    "{mesh_name} primitive {pi}: mode {mode} (not triangles) skipped"
                ));
                continue;
            }
            let attrs = prim
                .get("attributes")
                .ok_or_else(|| format!("{mesh_name} primitive {pi} missing attributes"))?;
            if attrs.get("JOINTS_1").is_some() {
                warnings.push(format!(
                    "{mesh_name} primitive {pi}: JOINTS_1 ignored (first 4 influences used)"
                ));
            }
            let pos_idx = attrs
                .get("POSITION")
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("{mesh_name} primitive {pi} missing POSITION"))?;
            let positions = decode(pos_idx)?;
            if positions.len() % 3 != 0 {
                return Err(format!("{mesh_name}: POSITION count not a multiple of 3"));
            }
            let vert_count = positions.len() / 3;
            if vert_count > MAX_VERTICES {
                return Err(format!("{mesh_name}: {vert_count} vertices over cap"));
            }
            let normals = match attrs.get("NORMAL").and_then(|v| v.as_usize()) {
                Some(idx) => decode(idx)?,
                None => Vec::new(),
            };
            let uvs = match attrs.get("TEXCOORD_0").and_then(|v| v.as_usize()) {
                Some(idx) => decode(idx)?,
                None => Vec::new(),
            };
            let mut vertices: Vec<MeshVertex> = (0..vert_count)
                .map(|i| MeshVertex {
                    pos: [positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]],
                    normal: if normals.len() >= (i + 1) * 3 {
                        [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]]
                    } else {
                        [0.0, 1.0, 0.0]
                    },
                    uv: if uvs.len() >= (i + 1) * 2 {
                        [uvs[i * 2], uvs[i * 2 + 1]]
                    } else {
                        [0.0, 0.0]
                    },
                })
                .collect();
            let indices: Vec<u32> = match prim.get("indices").and_then(|v| v.as_usize()) {
                Some(idx) => {
                    let raw = decode(idx)?;
                    if raw.len() > MAX_INDICES {
                        return Err(format!("{mesh_name}: index count over cap"));
                    }
                    raw.iter().map(|v| *v as u32).collect()
                }
                None => (0..vert_count as u32).collect(),
            };
            if indices.iter().any(|&i| i as usize >= vert_count) {
                return Err(format!("{mesh_name} primitive {pi}: index out of range"));
            }
            if normals.is_empty() {
                // Flat normals from triangles (real geometry math,
                // not a placeholder).
                compute_flat_normals(&mut vertices, &indices);
            }
            // Skinning attributes.
            let joints: Vec<[u16; 4]> = match attrs.get("JOINTS_0").and_then(|v| v.as_usize()) {
                Some(idx) => {
                    let raw = decode(idx)?;
                    (0..vert_count)
                        .map(|i| {
                            let mut j = [0u16; 4];
                            for c in 0..4 {
                                j[c] = raw.get(i * 4 + c).copied().unwrap_or(0.0) as u16;
                            }
                            j
                        })
                        .collect()
                }
                None => Vec::new(),
            };
            let joint_weights: Vec<[f32; 4]> =
                match attrs.get("WEIGHTS_0").and_then(|v| v.as_usize()) {
                    Some(idx) => {
                        let raw = decode(idx)?;
                        (0..vert_count)
                            .map(|i| {
                                let mut w = [0f32; 4];
                                for c in 0..4 {
                                    w[c] = raw.get(i * 4 + c).copied().unwrap_or(0.0);
                                }
                                w
                            })
                            .collect()
                    }
                    None => Vec::new(),
                };
            // Morph targets (POSITION/NORMAL deltas).
            let target_names: Vec<String> = mesh
                .get("extras")
                .and_then(|e| e.get("targetNames"))
                .and_then(|t| t.as_arr())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                })
                .unwrap_or_default();
            let mut morph_targets: Vec<MorphTarget> = Vec::new();
            if let Some(targets) = prim.get("targets").and_then(|t| t.as_arr()) {
                for (ti, target) in targets.iter().enumerate() {
                    let pos_deltas = match target.get("POSITION").and_then(|v| v.as_usize()) {
                        Some(idx) => {
                            let raw = decode(idx)?;
                            (0..vert_count)
                                .map(|i| {
                                    [
                                        raw.get(i * 3).copied().unwrap_or(0.0),
                                        raw.get(i * 3 + 1).copied().unwrap_or(0.0),
                                        raw.get(i * 3 + 2).copied().unwrap_or(0.0),
                                    ]
                                })
                                .collect()
                        }
                        None => vec![[0.0; 3]; vert_count],
                    };
                    let normal_deltas = match target.get("NORMAL").and_then(|v| v.as_usize()) {
                        Some(idx) => {
                            let raw = decode(idx)?;
                            (0..vert_count)
                                .map(|i| {
                                    [
                                        raw.get(i * 3).copied().unwrap_or(0.0),
                                        raw.get(i * 3 + 1).copied().unwrap_or(0.0),
                                        raw.get(i * 3 + 2).copied().unwrap_or(0.0),
                                    ]
                                })
                                .collect()
                        }
                        None => Vec::new(),
                    };
                    morph_targets.push(MorphTarget {
                        name: target_names
                            .get(ti)
                            .cloned()
                            .unwrap_or_else(|| format!("morph {ti}")),
                        pos_deltas,
                        normal_deltas,
                    });
                }
            }
            prims.push(PrimDef {
                vertices,
                indices,
                material: prim.get("material").and_then(|v| v.as_usize()),
                joints,
                joint_weights,
                morph_targets,
            });
        }
        let default_weights: Vec<f32> = mesh
            .get("weights")
            .and_then(|w| w.as_arr())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_f64().map(|f| f as f32))
                    .collect()
            })
            .unwrap_or_default();
        prims_by_mesh.push((mesh_name, prims, default_weights));
    }

    // Nodes: hierarchy + rest poses (animation/skinning need
    // the tree, not just the flattened static meshes).
    let nodes = root.get("nodes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let scenes = root.get("scenes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let scene_idx = root.get("scene").and_then(|v| v.as_usize()).unwrap_or(0);
    let roots: Vec<usize> = scenes
        .get(scene_idx)
        .and_then(|s| s.get("nodes"))
        .and_then(|n| n.as_arr())
        .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
        .unwrap_or_else(|| (0..nodes.len()).collect());

    fn node_pose(node: &Json) -> NodePose {
        if let Some(m) = node.get("matrix").and_then(|v| v.as_f32s::<16>()) {
            return decompose_matrix(&m);
        }
        NodePose {
            translation: node
                .get("translation")
                .and_then(|v| v.as_f32s::<3>())
                .unwrap_or([0.0, 0.0, 0.0]),
            rotation: node
                .get("rotation")
                .and_then(|v| v.as_f32s::<4>())
                .unwrap_or([0.0, 0.0, 0.0, 1.0]),
            scale: node
                .get("scale")
                .and_then(|v| v.as_f32s::<3>())
                .unwrap_or([1.0, 1.0, 1.0]),
        }
    }

    let mut node_defs: Vec<NodeDef> = nodes
        .iter()
        .map(|node| {
            let mesh_idx = node.get("mesh").and_then(|v| v.as_usize());
            let mut morph_weights: Vec<f32> = node
                .get("weights")
                .and_then(|w| w.as_arr())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_f64().map(|f| f as f32))
                        .collect()
                })
                .unwrap_or_default();
            if morph_weights.is_empty() {
                if let Some((_, prims, defaults)) = mesh_idx.and_then(|mi| prims_by_mesh.get(mi)) {
                    let target_count = prims.first().map(|p| p.morph_targets.len()).unwrap_or(0);
                    morph_weights = (0..target_count)
                        .map(|i| defaults.get(i).copied().unwrap_or(0.0))
                        .collect();
                }
            }
            NodeDef {
                name: node
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                parent: None,
                children: node
                    .get("children")
                    .and_then(|c| c.as_arr())
                    .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
                    .unwrap_or_default(),
                rest: node_pose(node),
                morph_weights,
                mesh: mesh_idx,
                skin: node.get("skin").and_then(|v| v.as_usize()),
            }
        })
        .collect();
    for i in 0..node_defs.len() {
        let children = node_defs[i].children.clone();
        for child in children {
            if child < node_defs.len() {
                node_defs[child].parent = Some(i);
            }
        }
    }

    // Skins.
    let mut skins: Vec<Skin> = Vec::new();
    for skin in root.get("skins").and_then(|b| b.as_arr()).unwrap_or(&[]) {
        let joints: Vec<usize> = skin
            .get("joints")
            .and_then(|j| j.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
            .unwrap_or_default();
        let inverse_bind: Vec<Mat4> =
            match skin.get("inverseBindMatrices").and_then(|v| v.as_usize()) {
                Some(idx) => {
                    let raw = decode(idx)?;
                    (0..joints.len())
                        .map(|i| {
                            let mut m = crate::mesh::mat_identity();
                            for c in 0..16 {
                                m[c] = raw.get(i * 16 + c).copied().unwrap_or(m[c]);
                            }
                            m
                        })
                        .collect()
                }
                None => vec![crate::mesh::mat_identity(); joints.len()],
            };
        skins.push(Skin {
            name: skin
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            joints,
            inverse_bind,
            skeleton_root: skin.get("skeleton").and_then(|v| v.as_usize()),
        });
    }

    // Animations.
    let mut animations: Vec<AnimationClip> = Vec::new();
    for anim in root
        .get("animations")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
    {
        let mut samplers: Vec<Sampler> = Vec::new();
        for sampler in anim.get("samplers").and_then(|s| s.as_arr()).unwrap_or(&[]) {
            let input = sampler
                .get("input")
                .and_then(|v| v.as_usize())
                .ok_or("animation sampler missing input")?;
            let output = sampler
                .get("output")
                .and_then(|v| v.as_usize())
                .ok_or("animation sampler missing output")?;
            let interpolation = match sampler
                .get("interpolation")
                .and_then(|v| v.as_str())
                .unwrap_or("LINEAR")
            {
                "STEP" => Interpolation::Step,
                "CUBICSPLINE" => Interpolation::CubicSpline,
                _ => Interpolation::Linear,
            };
            samplers.push(Sampler {
                times: decode(input)?,
                values: decode(output)?,
                interpolation,
            });
        }
        let mut channels: Vec<Channel> = Vec::new();
        for channel in anim.get("channels").and_then(|c| c.as_arr()).unwrap_or(&[]) {
            let target = channel.get("target");
            let Some(node) = target
                .and_then(|t| t.get("node"))
                .and_then(|v| v.as_usize())
            else {
                warnings.push("animation channel without target node skipped".into());
                continue;
            };
            let path = match target
                .and_then(|t| t.get("path"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
            {
                "translation" => ChannelPath::Translation,
                "rotation" => ChannelPath::Rotation,
                "scale" => ChannelPath::Scale,
                "weights" => ChannelPath::Weights,
                other => {
                    warnings.push(format!("animation channel path {other:?} skipped"));
                    continue;
                }
            };
            let Some(sampler) = channel.get("sampler").and_then(|v| v.as_usize()) else {
                continue;
            };
            channels.push(Channel {
                node,
                path,
                sampler,
            });
        }
        animations.push(AnimationClip::new(
            anim.get("name")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("animation {}", animations.len())),
            channels,
            samplers,
        ));
    }

    // KHR_lights_punctual: definitions + node placement.
    let light_defs: Vec<Json> = root
        .get("extensions")
        .and_then(|e| e.get("KHR_lights_punctual"))
        .and_then(|l| l.get("lights"))
        .and_then(|l| l.as_arr())
        .map(|a| a.to_vec())
        .unwrap_or_default();

    let cameras = root.get("cameras").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let mut camera: Option<(String, f32)> = None;
    let mut out_meshes: Vec<DrawMesh> = Vec::new();
    let mut bounds = Bounds::empty();
    let mut scene_lights = SceneLights {
        directional: None,
        points: Vec::new(),
        spots: Vec::new(),
        ambient_intensity: 0.35,
        ..SceneLights::default()
    };
    let mut has_lights = false;

    // Iterative DFS with cycle guard (static flatten + lights).
    let mut stack: Vec<(usize, Mat4, usize)> = roots
        .iter()
        .rev()
        .map(|&i| (i, crate::mesh::mat_identity(), 0usize))
        .collect();
    let mut visited = 0usize;
    while let Some((node_idx, parent, depth)) = stack.pop() {
        if depth > 64 || visited > nodes.len() * 4 + 16 {
            return Err("node hierarchy too deep or cyclic".into());
        }
        visited += 1;
        let node = nodes
            .get(node_idx)
            .ok_or_else(|| format!("scene node {node_idx} out of range"))?;
        let world = mat_mul(&parent, &node_defs[node_idx].rest.matrix());
        if let Some(cam_idx) = node.get("camera").and_then(|v| v.as_usize()) {
            if let Some(cam) = cameras.get(cam_idx) {
                let fov = cam
                    .get("perspective")
                    .and_then(|p| p.get("yfov"))
                    .and_then(|v| v.as_f64())
                    .map(|r| (r as f32).to_degrees())
                    .unwrap_or(60.0);
                camera = Some((
                    cam.get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("camera")
                        .to_string(),
                    fov,
                ));
            }
        }
        // Punctual light on this node: position = node world
        // translation, direction = node -Z axis (spec).
        if let Some(light_idx) = node
            .get("extensions")
            .and_then(|e| e.get("KHR_lights_punctual"))
            .and_then(|l| l.get("light"))
            .and_then(|v| v.as_usize())
        {
            if let Some(def) = light_defs.get(light_idx) {
                has_lights = true;
                let color = def
                    .get("color")
                    .and_then(|c| c.as_f32s::<3>())
                    .unwrap_or([1.0, 1.0, 1.0]);
                let intensity = def.get("intensity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                let range = def.get("range").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let pos = [world[12], world[13], world[14]];
                let dir = crate::mesh::normalize([-world[8], -world[9], -world[10]]);
                match def.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "directional" => {
                        scene_lights.directional = Some(DirectionalLight {
                            direction: [-dir[0], -dir[1], -dir[2]],
                            color,
                            intensity,
                            cast_shadow: true,
                        });
                    }
                    "point" => scene_lights.points.push(PointLight {
                        position: pos,
                        color,
                        intensity,
                        range,
                        cast_shadow: false,
                    }),
                    "spot" => {
                        let spot = def.get("spot");
                        scene_lights.spots.push(SpotLight {
                            position: pos,
                            direction: dir,
                            color,
                            intensity,
                            range,
                            inner_cone_degrees: spot
                                .and_then(|s| s.get("innerConeAngle"))
                                .and_then(|v| v.as_f64())
                                .map(|r| (r as f32).to_degrees())
                                .unwrap_or(0.0),
                            outer_cone_degrees: spot
                                .and_then(|s| s.get("outerConeAngle"))
                                .and_then(|v| v.as_f64())
                                .map(|r| (r as f32).to_degrees())
                                .unwrap_or(45.0),
                            cast_shadow: false,
                        });
                    }
                    other => warnings.push(format!("light type {other:?} skipped")),
                }
            }
        }
        if let Some(mesh_idx) = node.get("mesh").and_then(|v| v.as_usize()) {
            let (mesh_name, prims, _) = prims_by_mesh
                .get(mesh_idx)
                .ok_or_else(|| format!("node mesh {mesh_idx} out of range"))?;
            let node_name = node.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let skin_idx = node.get("skin").and_then(|v| v.as_usize());
            for prim in prims {
                let dynamic = (skin_idx.is_some() && !prim.joints.is_empty())
                    || !prim.morph_targets.is_empty();
                let vertices: Vec<MeshVertex> = if dynamic {
                    // Bind-pose model space; posed_meshes applies
                    // morph + skinning (or node world) per frame.
                    for v in &prim.vertices {
                        bounds.grow(mat_transform_point(&world, v.pos));
                    }
                    prim.vertices.clone()
                } else {
                    prim.vertices
                        .iter()
                        .map(|v| {
                            let pos = mat_transform_point(&world, v.pos);
                            bounds.grow(pos);
                            MeshVertex {
                                pos,
                                normal: mat_transform_dir(&world, v.normal),
                                uv: v.uv,
                            }
                        })
                        .collect()
                };
                let mat = prim.material.and_then(|m| materials.get(m));
                let image = |idx: Option<usize>| {
                    idx.and_then(|img| decoded_images.get(img))
                        .cloned()
                        .flatten()
                };
                out_meshes.push(DrawMesh {
                    name: if node_name.is_empty() {
                        mesh_name.clone()
                    } else {
                        format!("{node_name}/{mesh_name}")
                    },
                    vertices,
                    indices: prim.indices.clone(),
                    base_color: mat.map(|m| m.base_color).unwrap_or([1.0; 4]),
                    texture: image(mat.and_then(|m| m.texture)),
                    double_sided: mat.map(|m| m.double_sided).unwrap_or(false),
                    material_name: mat.map(|m| m.name.clone()).unwrap_or_default(),
                    metallic: mat.map(|m| m.metallic).unwrap_or(0.0),
                    roughness: mat.map(|m| m.roughness).unwrap_or(0.6),
                    metallic_roughness_texture: image(
                        mat.and_then(|m| m.metallic_roughness_texture),
                    ),
                    normal_texture: image(mat.and_then(|m| m.normal_texture)),
                    normal_scale: mat.map(|m| m.normal_scale).unwrap_or(1.0),
                    emissive: mat.map(|m| m.emissive).unwrap_or([0.0; 3]),
                    emissive_texture: image(mat.and_then(|m| m.emissive_texture)),
                    paint_slot: match mat.map(|m| m.name.as_str()) {
                        Some("paint") => 1,
                        Some("neon") => 2,
                        _ => 0,
                    },
                    alpha_mode: mat.map(|m| m.alpha_mode).unwrap_or(AlphaMode::Opaque),
                    alpha_cutoff: mat.map(|m| m.alpha_cutoff).unwrap_or(0.5),
                    joints: prim.joints.clone(),
                    joint_weights: prim.joint_weights.clone(),
                    skin: if dynamic { skin_idx } else { None },
                    morph_targets: prim.morph_targets.clone(),
                    node: node_idx,
                    dynamic,
                });
            }
        }
        if let Some(children) = node.get("children").and_then(|c| c.as_arr()) {
            for child in children.iter().rev() {
                if let Some(ci) = child.as_usize() {
                    stack.push((ci, world, depth + 1));
                }
            }
        }
    }

    if out_meshes.is_empty() {
        return Err(format!(
            "model {name}: no drawable triangle meshes in scene"
        ));
    }
    Ok(Model {
        name: name.to_string(),
        meshes: out_meshes,
        bounds,
        warnings,
        camera,
        node_count: nodes.len(),
        material_count: materials.len(),
        texture_count: decoded_images.iter().filter(|t| t.is_some()).count(),
        nodes: node_defs,
        skins,
        animations,
        lights: scene_lights,
        has_lights,
    })
}

/// Decompose a node matrix into TRS (for matrix-authored nodes
/// that animation later targets; exact for rotation+uniform/
/// axis-aligned scale, the authored cases).
fn decompose_matrix(m: &Mat4) -> NodePose {
    let translation = [m[12], m[13], m[14]];
    let scale = [
        (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt(),
        (m[4] * m[4] + m[5] * m[5] + m[6] * m[6]).sqrt(),
        (m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).sqrt(),
    ];
    // Rotation basis columns normalized; quaternion from matrix.
    let r = [
        [
            m[0] / scale[0].max(1e-8),
            m[1] / scale[0].max(1e-8),
            m[2] / scale[0].max(1e-8),
        ],
        [
            m[4] / scale[1].max(1e-8),
            m[5] / scale[1].max(1e-8),
            m[6] / scale[1].max(1e-8),
        ],
        [
            m[8] / scale[2].max(1e-8),
            m[9] / scale[2].max(1e-8),
            m[10] / scale[2].max(1e-8),
        ],
    ];
    // r[col][row]; trace method.
    let trace = r[0][0] + r[1][1] + r[2][2];
    let quat = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        [
            (r[1][2] - r[2][1]) / s,
            (r[2][0] - r[0][2]) / s,
            (r[0][1] - r[1][0]) / s,
            0.25 * s,
        ]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (r[1][0] + r[0][1]) / s,
            (r[2][0] + r[0][2]) / s,
            (r[1][2] - r[2][1]) / s,
        ]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [
            (r[1][0] + r[0][1]) / s,
            0.25 * s,
            (r[2][1] + r[1][2]) / s,
            (r[2][0] - r[0][2]) / s,
        ]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [
            (r[2][0] + r[0][2]) / s,
            (r[2][1] + r[1][2]) / s,
            0.25 * s,
            (r[0][1] - r[1][0]) / s,
        ]
    };
    NodePose {
        translation,
        rotation: crate::anim::quat_normalize(quat),
        scale,
    }
}

fn compute_flat_normals(vertices: &mut [MeshVertex], indices: &[u32]) {
    for v in vertices.iter_mut() {
        v.normal = [0.0, 0.0, 0.0];
    }
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (
            vertices[tri[0] as usize].pos,
            vertices[tri[1] as usize].pos,
            vertices[tri[2] as usize].pos,
        );
        let n = crate::mesh::cross(crate::mesh::sub(b, a), crate::mesh::sub(c, a));
        for &i in tri {
            let v = &mut vertices[i as usize];
            v.normal = [v.normal[0] + n[0], v.normal[1] + n[1], v.normal[2] + n[2]];
        }
    }
    for v in vertices.iter_mut() {
        v.normal = crate::mesh::normalize(v.normal);
    }
}

// ---------------------------------------------------------------------
// GLB writer (procedural showcase assets + round-trip tests)
// ---------------------------------------------------------------------

/// Serialize one mesh + optional PNG texture as a GLB. Used by
/// examples/gen_coin.rs to author the Runner coin asset — the
/// asset is a real glTF file the loader reads back, not a
/// code-only special case.
pub fn write_glb(
    mesh_name: &str,
    vertices: &[MeshVertex],
    indices: &[u32],
    base_color: [f32; 4],
    png_texture: Option<(&str, &[u8])>,
) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<(usize, usize)> = Vec::new(); // (offset, length)
    let mut push_view = |bin: &mut Vec<u8>, data: &[u8]| -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(data);
        views.push((offset, data.len()));
        views.len() - 1
    };
    let pos_bytes: Vec<u8> = vertices
        .iter()
        .flat_map(|v| v.pos.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let pos_view = push_view(&mut bin, &pos_bytes);
    let norm_bytes: Vec<u8> = vertices
        .iter()
        .flat_map(|v| v.normal.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let norm_view = push_view(&mut bin, &norm_bytes);
    let uv_bytes: Vec<u8> = vertices
        .iter()
        .flat_map(|v| v.uv.iter().flat_map(|f| f.to_le_bytes()))
        .collect();
    let uv_view = push_view(&mut bin, &uv_bytes);
    let idx_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    let idx_view = push_view(&mut bin, &idx_bytes);
    let tex_view = png_texture.map(|(_, png)| push_view(&mut bin, png));

    let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for v in vertices {
        for i in 0..3 {
            min[i] = min[i].min(v.pos[i]);
            max[i] = max[i].max(v.pos[i]);
        }
    }
    let view_json: Vec<String> = views
        .iter()
        .map(|(o, l)| format!("{{\"buffer\":0,\"byteOffset\":{o},\"byteLength\":{l}}}"))
        .collect();
    let texture_json = match (png_texture, tex_view) {
        (Some((tex_name, _)), Some(view)) => format!(
            ",\"images\":[{{\"name\":\"{}\",\"mimeType\":\"image/png\",\"bufferView\":{view}}}],\"textures\":[{{\"source\":0}}],\"samplers\":[{{}}]",
            crate::json::escape(tex_name)
        ),
        _ => String::new(),
    };
    let base_tex = if png_texture.is_some() {
        ",\"baseColorTexture\":{\"index\":0}"
    } else {
        ""
    };
    let json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"sevyn-game-engine write_glb\"}},\
\"scene\":0,\"scenes\":[{{\"nodes\":[0]}}],\
\"nodes\":[{{\"mesh\":0,\"name\":\"{name}\"}}],\
\"meshes\":[{{\"name\":\"{name}\",\"primitives\":[{{\"attributes\":{{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2}},\"indices\":3,\"material\":0,\"mode\":4}}]}}],\
\"materials\":[{{\"name\":\"{name}-material\",\"doubleSided\":true,\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{r},{g},{b},{a}]{base_tex},\"metallicFactor\":0.1,\"roughnessFactor\":0.6}}}}],\
\"accessors\":[\
{{\"bufferView\":{pos_view},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC3\",\"min\":[{min0},{min1},{min2}],\"max\":[{max0},{max1},{max2}]}},\
{{\"bufferView\":{norm_view},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC3\"}},\
{{\"bufferView\":{uv_view},\"componentType\":5126,\"count\":{vc},\"type\":\"VEC2\"}},\
{{\"bufferView\":{idx_view},\"componentType\":5125,\"count\":{ic},\"type\":\"SCALAR\"}}],\
\"bufferViews\":[{views}],\"buffers\":[{{\"byteLength\":{bin_len}}}]{texture_json}}}",
        name = crate::json::escape(mesh_name),
        r = base_color[0],
        g = base_color[1],
        b = base_color[2],
        a = base_color[3],
        vc = vertices.len(),
        ic = indices.len(),
        min0 = min[0],
        min1 = min[1],
        min2 = min[2],
        max0 = max[0],
        max1 = max[1],
        max2 = max[2],
        views = view_json.join(","),
        bin_len = bin.len(),
    );
    let mut json_bytes = json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle_glb() -> Vec<u8> {
        let verts = vec![
            MeshVertex {
                pos: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            MeshVertex {
                pos: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            MeshVertex {
                pos: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        write_glb("tri", &verts, &[0, 1, 2], [1.0, 0.5, 0.0, 1.0], None)
    }

    #[test]
    fn glb_round_trip() {
        let model = load_model_embedded("tri.glb", &triangle_glb()).unwrap();
        assert_eq!(model.triangle_count(), 1);
        assert_eq!(model.vertex_count(), 3);
        assert_eq!(model.meshes[0].base_color, [1.0, 0.5, 0.0, 1.0]);
        assert_eq!(model.bounds.max, [1.0, 1.0, 0.0]);
        assert!(model.warnings.is_empty(), "{:?}", model.warnings);
    }

    #[test]
    fn truncated_and_invalid_models_error() {
        let glb = triangle_glb();
        assert!(load_model_embedded("x.glb", &glb[..glb.len() / 2]).is_err());
        assert!(load_model_embedded("x.glb", b"glTF").is_err());
        assert!(load_model_embedded("x.gltf", b"not json").is_err());
        assert!(load_model_embedded("x.gltf", br#"{"asset":{"version":"1.0"}}"#).is_err());
        assert!(load_model_embedded("x.gltf", br#"{"asset":{"version":"2.0"}}"#).is_err());
    }

    #[test]
    fn gltf_json_with_data_uri_buffer_and_node_transform() {
        // One triangle, positions in a base64 data-URI buffer,
        // node translated +10x and scaled 2x via TRS; child node
        // rotates. Accessor: u16 indices + f32 positions in one
        // buffer (indices first, then positions).
        let mut bin: Vec<u8> = Vec::new();
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        bin.extend_from_slice(&[0, 0]); // pad to 4
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let uri = format!(
            "data:application/octet-stream;base64,{}",
            base64_encode(&bin)
        );
        let doc = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,
            "scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0,"translation":[10,0,0],"scale":[2,2,2],"name":"placed"}}],
            "meshes":[{{"name":"tri","primitives":[{{"attributes":{{"POSITION":1}},"indices":0}}]}}],
            "accessors":[
              {{"bufferView":0,"componentType":5123,"count":3,"type":"SCALAR"}},
              {{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}}],
            "bufferViews":[
              {{"buffer":0,"byteOffset":0,"byteLength":6}},
              {{"buffer":0,"byteOffset":8,"byteLength":36}}],
            "buffers":[{{"uri":"{uri}","byteLength":{}}}]}}"#,
            bin.len()
        );
        let model = load_model_embedded("tri.gltf", doc.as_bytes()).unwrap();
        assert_eq!(model.meshes[0].name, "placed/tri");
        // x: 10 + 2*1 = 12 max; y: 2*1 = 2 max.
        assert_eq!(model.bounds.max, [12.0, 2.0, 0.0]);
        // No NORMAL attribute -> flat normal computed (+Z).
        assert_eq!(model.meshes[0].vertices[0].normal, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn external_buffer_via_resolver_and_honest_warnings() {
        let doc = r#"{"asset":{"version":"2.0"},"scene":0,
          "scenes":[{"nodes":[0]}],
          "nodes":[{"mesh":0,"skin":0}],
          "skins":[{"joints":[0]}],
          "animations":[{"channels":[],"samplers":[]}],
          "extensionsUsed":["KHR_materials_unlit"],
          "meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":4},
                                     {"attributes":{"POSITION":0},"mode":1}]}],
          "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
          "bufferViews":[{"buffer":0,"byteLength":36}],
          "buffers":[{"uri":"tri.bin","byteLength":36}]}"#;
        let bin: Vec<u8> = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let model = load_model("tri.gltf", doc.as_bytes(), &|uri| {
            assert_eq!(uri, "tri.bin");
            Ok(bin.clone())
        })
        .unwrap();
        assert_eq!(model.triangle_count(), 1, "line primitive skipped");
        let w = model.warnings.join(" | ");
        assert!(!w.contains("skinning"), "skinning supported now: {w}");
        assert_eq!(model.skins.len(), 1);
        assert_eq!(model.animations.len(), 1);
        assert!(w.contains("KHR_materials_unlit"), "{w}");
        assert!(w.contains("not triangles"), "{w}");
        // Missing external file is an honest error.
        assert!(load_model_embedded("tri.gltf", doc.as_bytes()).is_err());
    }

    #[test]
    fn normalized_uv_and_interleaved_stride() {
        // Interleaved position(f32x3)+uv(u8x2 normalized), stride 16.
        let mut bin: Vec<u8> = Vec::new();
        for (p, uv) in [
            ([0.0f32, 0.0, 0.0], [0u8, 255]),
            ([1.0, 0.0, 0.0], [255, 255]),
            ([0.0, 1.0, 0.0], [0, 0]),
        ] {
            for f in p {
                bin.extend_from_slice(&f.to_le_bytes());
            }
            bin.extend_from_slice(&uv);
            bin.extend_from_slice(&[0, 0]);
        }
        let uri = format!(
            "data:application/octet-stream;base64,{}",
            base64_encode(&bin)
        );
        let doc = format!(
            r#"{{"asset":{{"version":"2.0"}},"scenes":[{{"nodes":[0]}}],
            "nodes":[{{"mesh":0}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}}}}]}}],
            "accessors":[
              {{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}},
              {{"bufferView":0,"byteOffset":12,"componentType":5121,"count":3,"type":"VEC2","normalized":true}}],
            "bufferViews":[{{"buffer":0,"byteLength":{},"byteStride":16}}],
            "buffers":[{{"uri":"{uri}","byteLength":{}}}]}}"#,
            bin.len(),
            bin.len()
        );
        let model = load_model_embedded("uv.gltf", doc.as_bytes()).unwrap();
        assert_eq!(model.meshes[0].vertices[1].uv, [1.0, 1.0]);
        assert_eq!(model.meshes[0].vertices[0].uv, [0.0, 1.0]);
    }

    #[test]
    fn base64_round_trip() {
        for data in [&b""[..], b"a", b"ab", b"abc", b"hello world\x00\xff"] {
            assert_eq!(base64_decode(&base64_encode(data)).unwrap(), data);
        }
        assert!(base64_decode("!!!").is_err());
    }

    #[cfg(feature = "textures")]
    #[test]
    fn embedded_png_texture_decodes() {
        let png = crate::png::encode_png_rgba(2, 1, &[255, 0, 0, 255, 0, 255, 0, 255]).unwrap();
        let verts = vec![
            MeshVertex {
                pos: [0.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 0.0],
            },
            MeshVertex {
                pos: [1.0, 0.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [1.0, 0.0],
            },
            MeshVertex {
                pos: [0.0, 1.0, 0.0],
                normal: [0.0, 0.0, 1.0],
                uv: [0.0, 1.0],
            },
        ];
        let glb = write_glb(
            "tex",
            &verts,
            &[0, 1, 2],
            [1.0; 4],
            Some(("red-green.png", &png)),
        );
        let model = load_model_embedded("tex.glb", &glb).unwrap();
        let tex = model.meshes[0].texture.as_ref().expect("texture decoded");
        assert_eq!((tex.width, tex.height), (2, 1));
        assert_eq!(&tex.rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(model.texture_count, 1);
    }
}

// ---------------------------------------------------------------------
// Generic GLB scene writer (rigged/animated asset authoring)
// ---------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct GlbNode {
    pub name: String,
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    pub children: Vec<usize>,
    pub mesh: Option<usize>,
    pub skin: Option<usize>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct GlbPrim {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<u32>,
    pub material: Option<usize>,
    pub joints: Vec<[u16; 4]>,
    pub joint_weights: Vec<[f32; 4]>,
    pub morph_targets: Vec<MorphTarget>,
}

#[derive(Clone, Debug)]
pub struct GlbMesh {
    pub name: String,
    pub prims: Vec<GlbPrim>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct GlbMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub png_texture: Option<(String, Vec<u8>)>,
    /// Emissive PNG (night windows / neon signs). The loader
    /// already read emissiveTexture; the writer now emits it.
    pub emissive_png_texture: Option<(String, Vec<u8>)>,
    /// Tangent-space normal PNG (realism pass: asphalt aggregate,
    /// facade recesses, tire tread). Loader already reads it.
    pub normal_png_texture: Option<(String, Vec<u8>)>,
    /// Metallic-roughness PNG (G=roughness, B=metallic per glTF):
    /// puddle masks, worn paint, clearcoat variation.
    pub mr_png_texture: Option<(String, Vec<u8>)>,
    pub normal_scale: f32,
}

impl Default for GlbMaterial {
    fn default() -> Self {
        GlbMaterial {
            name: String::new(),
            base_color: [1.0; 4],
            metallic: 0.0,
            roughness: 0.6,
            emissive: [0.0; 3],
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            png_texture: None,
            emissive_png_texture: None,
            normal_png_texture: None,
            mr_png_texture: None,
            normal_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GlbScene {
    pub nodes: Vec<GlbNode>,
    pub roots: Vec<usize>,
    pub meshes: Vec<GlbMesh>,
    pub materials: Vec<GlbMaterial>,
    pub skins: Vec<Skin>,
    pub animations: Vec<AnimationClip>,
}

/// Serialize a full scene (hierarchy, skins, animations, morph
/// targets, PBR materials) as GLB. Used to author the rigged
/// Runner character asset in-repo — a real glTF file the loader
/// reads back through the same path as third-party assets.
pub fn write_glb_scene(scene: &GlbScene) -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views: Vec<(usize, usize)> = Vec::new();
    let mut accessors: Vec<String> = Vec::new();
    fn push_view(bin: &mut Vec<u8>, views: &mut Vec<(usize, usize)>, data: &[u8]) -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0);
        }
        let offset = bin.len();
        bin.extend_from_slice(data);
        views.push((offset, data.len()));
        views.len() - 1
    }
    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|f| f.to_le_bytes()).collect()
    }
    // Accessor helpers return accessor index.
    macro_rules! accessor {
        ($data:expr, $component:expr, $count:expr, $kind:expr) => {{
            let view = push_view(&mut bin, &mut views, &$data);
            accessors.push(format!(
                "{{\"bufferView\":{view},\"componentType\":{},\"count\":{},\"type\":\"{}\"}}",
                $component, $count, $kind
            ));
            accessors.len() - 1
        }};
    }

    // Materials + images first (texture indices stable).
    let mut images_json: Vec<String> = Vec::new();
    let mut textures_json: Vec<String> = Vec::new();
    let mut materials_json: Vec<String> = Vec::new();
    for mat in &scene.materials {
        let base_tex = match &mat.png_texture {
            Some((tex_name, png)) => {
                let view = push_view(&mut bin, &mut views, png);
                images_json.push(format!(
                    "{{\"name\":\"{}\",\"mimeType\":\"image/png\",\"bufferView\":{view}}}",
                    crate::json::escape(tex_name)
                ));
                textures_json.push(format!("{{\"source\":{}}}", images_json.len() - 1));
                format!(
                    ",\"baseColorTexture\":{{\"index\":{}}}",
                    textures_json.len() - 1
                )
            }
            None => String::new(),
        };
        let emissive_tex = match &mat.emissive_png_texture {
            Some((tex_name, png)) => {
                let view = push_view(&mut bin, &mut views, png);
                images_json.push(format!(
                    "{{\"name\":\"{}\",\"mimeType\":\"image/png\",\"bufferView\":{view}}}",
                    crate::json::escape(tex_name)
                ));
                textures_json.push(format!("{{\"source\":{}}}", images_json.len() - 1));
                format!(
                    ",\"emissiveTexture\":{{\"index\":{}}}",
                    textures_json.len() - 1
                )
            }
            None => String::new(),
        };
        let mut push_tex = |tex: &Option<(String, Vec<u8>)>,
                            bin: &mut Vec<u8>,
                            views: &mut Vec<(usize, usize)>|
         -> Option<usize> {
            let (tex_name, png) = tex.as_ref()?;
            let view = push_view(bin, views, png);
            images_json.push(format!(
                "{{\"name\":\"{}\",\"mimeType\":\"image/png\",\"bufferView\":{view}}}",
                crate::json::escape(tex_name)
            ));
            textures_json.push(format!("{{\"source\":{}}}", images_json.len() - 1));
            Some(textures_json.len() - 1)
        };
        let normal_tex = match push_tex(&mat.normal_png_texture, &mut bin, &mut views) {
            Some(i) => format!(
                ",\"normalTexture\":{{\"index\":{i},\"scale\":{}}}",
                mat.normal_scale
            ),
            None => String::new(),
        };
        let mr_tex = match push_tex(&mat.mr_png_texture, &mut bin, &mut views) {
            Some(i) => format!(",\"metallicRoughnessTexture\":{{\"index\":{i}}}"),
            None => String::new(),
        };
        let alpha = match mat.alpha_mode {
            AlphaMode::Opaque => String::new(),
            AlphaMode::Mask => ",\"alphaMode\":\"MASK\",\"alphaCutoff\":0.5".to_string(),
            AlphaMode::Blend => ",\"alphaMode\":\"BLEND\"".to_string(),
        };
        materials_json.push(format!(
            "{{\"name\":\"{}\",\"doubleSided\":{}{alpha},\"emissiveFactor\":[{},{},{}]{emissive_tex}{normal_tex},\"pbrMetallicRoughness\":{{\"baseColorFactor\":[{},{},{},{}]{base_tex},\"metallicFactor\":{},\"roughnessFactor\":{}{mr_tex}}}}}",
            crate::json::escape(&mat.name),
            mat.double_sided,
            mat.emissive[0], mat.emissive[1], mat.emissive[2],
            mat.base_color[0], mat.base_color[1], mat.base_color[2], mat.base_color[3],
            mat.metallic, mat.roughness,
        ));
    }

    // Meshes.
    let mut meshes_json: Vec<String> = Vec::new();
    for mesh in &scene.meshes {
        let mut prims_json: Vec<String> = Vec::new();
        for prim in &mesh.prims {
            let pos: Vec<f32> = prim.vertices.iter().flat_map(|v| v.pos).collect();
            let (mut min, mut max) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            for v in &prim.vertices {
                for i in 0..3 {
                    min[i] = min[i].min(v.pos[i]);
                    max[i] = max[i].max(v.pos[i]);
                }
            }
            let pos_view = push_view(&mut bin, &mut views, &f32_bytes(&pos));
            accessors.push(format!(
                "{{\"bufferView\":{pos_view},\"componentType\":5126,\"count\":{},\"type\":\"VEC3\",\"min\":[{},{},{}],\"max\":[{},{},{}]}}",
                prim.vertices.len(), min[0], min[1], min[2], max[0], max[1], max[2]
            ));
            let pos_acc = accessors.len() - 1;
            let norm: Vec<f32> = prim.vertices.iter().flat_map(|v| v.normal).collect();
            let norm_acc = accessor!(f32_bytes(&norm), 5126, prim.vertices.len(), "VEC3");
            let uv: Vec<f32> = prim.vertices.iter().flat_map(|v| v.uv).collect();
            let uv_acc = accessor!(f32_bytes(&uv), 5126, prim.vertices.len(), "VEC2");
            let mut attrs =
                format!("\"POSITION\":{pos_acc},\"NORMAL\":{norm_acc},\"TEXCOORD_0\":{uv_acc}");
            if !prim.joints.is_empty() {
                let joint_bytes: Vec<u8> = prim
                    .joints
                    .iter()
                    .flat_map(|j| j.iter().flat_map(|v| v.to_le_bytes()))
                    .collect();
                let joints_acc = accessor!(joint_bytes, 5123, prim.joints.len(), "VEC4");
                let weight_vals: Vec<f32> = prim.joint_weights.iter().flat_map(|w| *w).collect();
                let weights_acc = accessor!(
                    f32_bytes(&weight_vals),
                    5126,
                    prim.joint_weights.len(),
                    "VEC4"
                );
                attrs += &format!(",\"JOINTS_0\":{joints_acc},\"WEIGHTS_0\":{weights_acc}");
            }
            let idx_bytes: Vec<u8> = prim.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            let idx_acc = accessor!(idx_bytes, 5125, prim.indices.len(), "SCALAR");
            let material = prim
                .material
                .map(|m| format!(",\"material\":{m}"))
                .unwrap_or_default();
            let targets = if prim.morph_targets.is_empty() {
                String::new()
            } else {
                let mut target_json: Vec<String> = Vec::new();
                for target in &prim.morph_targets {
                    let pos_vals: Vec<f32> = target.pos_deltas.iter().flat_map(|d| *d).collect();
                    let t_pos =
                        accessor!(f32_bytes(&pos_vals), 5126, target.pos_deltas.len(), "VEC3");
                    if target.normal_deltas.is_empty() {
                        target_json.push(format!("{{\"POSITION\":{t_pos}}}"));
                    } else {
                        let norm_vals: Vec<f32> =
                            target.normal_deltas.iter().flat_map(|d| *d).collect();
                        let t_norm = accessor!(
                            f32_bytes(&norm_vals),
                            5126,
                            target.normal_deltas.len(),
                            "VEC3"
                        );
                        target_json.push(format!("{{\"POSITION\":{t_pos},\"NORMAL\":{t_norm}}}"));
                    }
                }
                format!(",\"targets\":[{}]", target_json.join(","))
            };
            prims_json.push(format!(
                "{{\"attributes\":{{{attrs}}},\"indices\":{idx_acc}{material},\"mode\":4{targets}}}"
            ));
        }
        let weights = if mesh.weights.is_empty() {
            String::new()
        } else {
            format!(
                ",\"weights\":[{}]",
                mesh.weights
                    .iter()
                    .map(|w| w.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let target_names: Vec<String> = mesh
            .prims
            .first()
            .map(|p| {
                p.morph_targets
                    .iter()
                    .map(|t| format!("\"{}\"", crate::json::escape(&t.name)))
                    .collect()
            })
            .unwrap_or_default();
        let extras = if target_names.is_empty() {
            String::new()
        } else {
            format!(
                ",\"extras\":{{\"targetNames\":[{}]}}",
                target_names.join(",")
            )
        };
        meshes_json.push(format!(
            "{{\"name\":\"{}\",\"primitives\":[{}]{weights}{extras}}}",
            crate::json::escape(&mesh.name),
            prims_json.join(",")
        ));
    }

    // Skins.
    let mut skins_json: Vec<String> = Vec::new();
    for skin in &scene.skins {
        let ibm_vals: Vec<f32> = skin.inverse_bind.iter().flat_map(|m| *m).collect();
        let ibm_acc = accessor!(f32_bytes(&ibm_vals), 5126, skin.joints.len(), "MAT4");
        skins_json.push(format!(
            "{{\"name\":\"{}\",\"joints\":[{}],\"inverseBindMatrices\":{ibm_acc}{}}}",
            crate::json::escape(&skin.name),
            skin.joints
                .iter()
                .map(|j| j.to_string())
                .collect::<Vec<_>>()
                .join(","),
            skin.skeleton_root
                .map(|s| format!(",\"skeleton\":{s}"))
                .unwrap_or_default()
        ));
    }

    // Animations.
    let mut animations_json: Vec<String> = Vec::new();
    for clip in &scene.animations {
        let mut samplers_json: Vec<String> = Vec::new();
        for sampler in &clip.samplers {
            let times_acc = accessor!(
                f32_bytes(&sampler.times),
                5126,
                sampler.times.len(),
                "SCALAR"
            );
            // Value arity from the channel using this sampler.
            let arity = clip
                .channels
                .iter()
                .find(|c| clip.samplers.get(c.sampler).is_some())
                .map(|_| 0)
                .unwrap_or(0);
            let _ = arity;
            let kind = "SCALAR";
            let _ = kind;
            // Arity is derived per-channel below via a second
            // pass marker: values accessor written with the
            // channel's arity. Find first channel for sampler.
            let sampler_idx = samplers_json.len();
            let channel = clip.channels.iter().find(|c| c.sampler == sampler_idx);
            let (value_kind, value_count) = match channel {
                Some(c) => {
                    let per_key = match c.path {
                        ChannelPath::Translation | ChannelPath::Scale => 3,
                        ChannelPath::Rotation => 4,
                        ChannelPath::Weights => {
                            // Morph count from the target node mesh.
                            scene
                                .nodes
                                .get(c.node)
                                .and_then(|n| n.mesh)
                                .and_then(|m| scene.meshes.get(m))
                                .and_then(|m| m.prims.first())
                                .map(|p| p.morph_targets.len())
                                .unwrap_or(1)
                                .max(1)
                        }
                    };
                    let kind = match per_key {
                        1 => "SCALAR",
                        2 => "VEC2",
                        3 => "VEC3",
                        4 => "VEC4",
                        _ => "SCALAR",
                    };
                    let multiplier = match sampler.interpolation {
                        Interpolation::CubicSpline => 3,
                        _ => 1,
                    };
                    (kind, sampler.times.len() * multiplier)
                }
                None => ("SCALAR", sampler.values.len()),
            };
            let values_acc = accessor!(f32_bytes(&sampler.values), 5126, value_count, value_kind);
            let interp = match sampler.interpolation {
                Interpolation::Linear => "LINEAR",
                Interpolation::Step => "STEP",
                Interpolation::CubicSpline => "CUBICSPLINE",
            };
            samplers_json.push(format!(
                "{{\"input\":{times_acc},\"output\":{values_acc},\"interpolation\":\"{interp}\"}}"
            ));
        }
        let channels_json: Vec<String> = clip
            .channels
            .iter()
            .map(|c| {
                let path = match c.path {
                    ChannelPath::Translation => "translation",
                    ChannelPath::Rotation => "rotation",
                    ChannelPath::Scale => "scale",
                    ChannelPath::Weights => "weights",
                };
                format!(
                    "{{\"sampler\":{},\"target\":{{\"node\":{},\"path\":\"{path}\"}}}}",
                    c.sampler, c.node
                )
            })
            .collect();
        animations_json.push(format!(
            "{{\"name\":\"{}\",\"channels\":[{}],\"samplers\":[{}]}}",
            crate::json::escape(&clip.name),
            channels_json.join(","),
            samplers_json.join(",")
        ));
    }

    // Nodes.
    let nodes_json: Vec<String> = scene
        .nodes
        .iter()
        .map(|node| {
            let children = if node.children.is_empty() {
                String::new()
            } else {
                format!(
                    ",\"children\":[{}]",
                    node.children
                        .iter()
                        .map(|c| c.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            };
            let mesh = node.mesh.map(|m| format!(",\"mesh\":{m}")).unwrap_or_default();
            let skin = node.skin.map(|s| format!(",\"skin\":{s}")).unwrap_or_default();
            let weights = if node.weights.is_empty() {
                String::new()
            } else {
                format!(
                    ",\"weights\":[{}]",
                    node.weights
                        .iter()
                        .map(|w| w.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                )
            };
            format!(
                "{{\"name\":\"{}\",\"translation\":[{},{},{}],\"rotation\":[{},{},{},{}],\"scale\":[{},{},{}]{children}{mesh}{skin}{weights}}}",
                crate::json::escape(&node.name),
                node.translation[0], node.translation[1], node.translation[2],
                node.rotation[0], node.rotation[1], node.rotation[2], node.rotation[3],
                node.scale[0], node.scale[1], node.scale[2],
            )
        })
        .collect();

    let view_json: Vec<String> = views
        .iter()
        .map(|(o, l)| format!("{{\"buffer\":0,\"byteOffset\":{o},\"byteLength\":{l}}}"))
        .collect();
    let roots = scene
        .roots
        .iter()
        .map(|r| r.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let mut json = format!(
        "{{\"asset\":{{\"version\":\"2.0\",\"generator\":\"sevyn-game-engine write_glb_scene\"}},\"scene\":0,\"scenes\":[{{\"nodes\":[{roots}]}}],\"nodes\":[{}],\"meshes\":[{}],\"materials\":[{}],\"accessors\":[{}],\"bufferViews\":[{}],\"buffers\":[{{\"byteLength\":{}}}]",
        nodes_json.join(","),
        meshes_json.join(","),
        materials_json.join(","),
        accessors.join(","),
        view_json.join(","),
        bin.len(),
    );
    if !skins_json.is_empty() {
        json += &format!(",\"skins\":[{}]", skins_json.join(","));
    }
    if !animations_json.is_empty() {
        json += &format!(",\"animations\":[{}]", animations_json.join(","));
    }
    if !images_json.is_empty() {
        json += &format!(
            ",\"images\":[{}],\"textures\":[{}],\"samplers\":[{{}}]",
            images_json.join(","),
            textures_json.join(",")
        );
    }
    json += "}";
    let mut json_bytes = json.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&bin);
    out
}
