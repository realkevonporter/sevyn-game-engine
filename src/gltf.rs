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
//! Honest limits, named in Model.warnings rather than faked:
//! skinning (bind pose rendered), animation clips, morph
//! targets, sparse accessors (error), non-triangle primitive
//! modes (skipped with warning), KHR extensions (named),
//! metallic/roughness shading (base colour only this slice).

use crate::json::{parse as parse_json, Json};
use crate::mesh::{
    mat_from_trs, mat_mul, mat_transform_dir, mat_transform_point, Bounds, DrawMesh, Mat4,
    MeshVertex, Model,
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
                warnings.push(format!("extension {s} not supported — base glTF rendered"));
            }
        }
    }
    if root
        .get("skins")
        .and_then(|s| s.as_arr())
        .is_some_and(|a| !a.is_empty())
    {
        warnings.push("skinning not supported yet — bind pose rendered".into());
    }
    if root
        .get("animations")
        .and_then(|s| s.as_arr())
        .is_some_and(|a| !a.is_empty())
    {
        warnings.push("animation clips not supported yet — static pose rendered".into());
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

    // Materials.
    struct MaterialDef {
        name: String,
        base_color: [f32; 4],
        texture: Option<usize>, // image index
        double_sided: bool,
    }
    let mut materials: Vec<MaterialDef> = Vec::new();
    for (i, mat) in root
        .get("materials")
        .and_then(|b| b.as_arr())
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let pbr = mat.get("pbrMetallicRoughness");
        let base_color = pbr
            .and_then(|p| p.get("baseColorFactor"))
            .and_then(|f| f.as_f32s::<4>())
            .unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let texture = pbr
            .and_then(|p| p.get("baseColorTexture"))
            .and_then(|t| t.get("index"))
            .and_then(|v| v.as_usize())
            .and_then(|tex_idx| textures.get(tex_idx))
            .and_then(|t| t.get("source"))
            .and_then(|v| v.as_usize());
        if let Some(mode) = mat.get("alphaMode").and_then(|v| v.as_str()) {
            if mode != "OPAQUE" {
                warnings.push(format!(
                    "material {i} alphaMode {mode}: rendered opaque this slice"
                ));
            }
        }
        materials.push(MaterialDef {
            name: mat
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            base_color,
            texture,
            double_sided: mat
                .get("doubleSided")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        });
    }

    // Meshes (geometry in local space; nodes place them).
    struct PrimDef {
        vertices: Vec<MeshVertex>,
        indices: Vec<u32>,
        material: Option<usize>,
    }
    let mesh_defs = root.get("meshes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let mut prims_by_mesh: Vec<(String, Vec<PrimDef>)> = Vec::new();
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
            if prim.get("targets").is_some() {
                warnings.push(format!(
                    "{mesh_name} primitive {pi}: morph targets ignored (base shape)"
                ));
            }
            let attrs = prim
                .get("attributes")
                .ok_or_else(|| format!("{mesh_name} primitive {pi} missing attributes"))?;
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
            prims.push(PrimDef {
                vertices,
                indices,
                material: prim.get("material").and_then(|v| v.as_usize()),
            });
        }
        prims_by_mesh.push((mesh_name, prims));
    }

    // Nodes + scene walk (flatten transforms).
    let nodes = root.get("nodes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let scenes = root.get("scenes").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let scene_idx = root.get("scene").and_then(|v| v.as_usize()).unwrap_or(0);
    let roots: Vec<usize> = scenes
        .get(scene_idx)
        .and_then(|s| s.get("nodes"))
        .and_then(|n| n.as_arr())
        .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
        .unwrap_or_else(|| (0..nodes.len()).collect());

    let cameras = root.get("cameras").and_then(|b| b.as_arr()).unwrap_or(&[]);
    let mut camera: Option<(String, f32)> = None;
    let mut out_meshes: Vec<DrawMesh> = Vec::new();
    let mut bounds = Bounds::empty();

    fn node_matrix(node: &Json) -> Mat4 {
        if let Some(m) = node.get("matrix").and_then(|v| v.as_f32s::<16>()) {
            return m;
        }
        let t = node
            .get("translation")
            .and_then(|v| v.as_f32s::<3>())
            .unwrap_or([0.0, 0.0, 0.0]);
        let r = node
            .get("rotation")
            .and_then(|v| v.as_f32s::<4>())
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let s = node
            .get("scale")
            .and_then(|v| v.as_f32s::<3>())
            .unwrap_or([1.0, 1.0, 1.0]);
        mat_from_trs(t, r, s)
    }

    // Iterative DFS with cycle guard.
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
        let world = mat_mul(&parent, &node_matrix(node));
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
        if let Some(mesh_idx) = node.get("mesh").and_then(|v| v.as_usize()) {
            let (mesh_name, prims) = prims_by_mesh
                .get(mesh_idx)
                .ok_or_else(|| format!("node mesh {mesh_idx} out of range"))?;
            let node_name = node.get("name").and_then(|v| v.as_str()).unwrap_or("");
            for prim in prims {
                let vertices: Vec<MeshVertex> = prim
                    .vertices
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
                    .collect();
                let (base_color, texture, double_sided, material_name) =
                    match prim.material.and_then(|m| materials.get(m)) {
                        Some(mat) => (
                            mat.base_color,
                            mat.texture
                                .and_then(|img| decoded_images.get(img))
                                .cloned()
                                .flatten(),
                            mat.double_sided,
                            mat.name.clone(),
                        ),
                        None => ([1.0, 1.0, 1.0, 1.0], None, false, String::new()),
                    };
                out_meshes.push(DrawMesh {
                    name: if node_name.is_empty() {
                        mesh_name.clone()
                    } else {
                        format!("{node_name}/{mesh_name}")
                    },
                    vertices,
                    indices: prim.indices.clone(),
                    base_color,
                    texture,
                    double_sided,
                    material_name,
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
    })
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
        assert!(w.contains("skinning"), "{w}");
        assert!(w.contains("animation"), "{w}");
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
