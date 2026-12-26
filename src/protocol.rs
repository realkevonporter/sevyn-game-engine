//! Draw-list wire protocol (sevyn-gamed RENDER payload).
//!
//! Shape (ts/engine.ts drawListJson):
//!   {"w":W,"h":H,"quads":[[x,y,w,h,"#rrggbb",radius,z,
//!                          material,phase],...]}
//! Slice 2 sent 7 fields per quad (no material/phase); slice 3
//! appends material id + phase. The parser accepts both — an old
//! app against a new daemon renders flat, never errors — and
//! rejects anything malformed with a reason, never a panic.
//! Colour strings are interned by the caller (the daemon leaks
//! one copy per distinct colour, bounded by the palette).

use std::collections::HashMap;

use crate::render::{Material, Quad};

pub const MAX_QUADS: usize = 4096;
pub const MAX_W: u32 = 1920;
pub const MAX_H: u32 = 1080;

fn number_after(json: &str, key: &str) -> Option<f64> {
    let at = json.find(key)? + key.len();
    let rest = json[at..].trim_start_matches([':', ' ', '\t']);
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '-' | '.' | 'e' | 'E' | '+')))
        .unwrap_or(rest.len());
    rest[..end].parse().ok()
}

/// Parse one RENDER payload into (width, height, quads) in
/// painter order, exactly as sent.
pub fn parse_draw_list(
    json: &str,
    intern: &mut HashMap<String, &'static str>,
) -> Result<(u32, u32, Vec<Quad>), String> {
    let width = number_after(json, "\"w\"").ok_or("missing w")? as u32;
    let height = number_after(json, "\"h\"").ok_or("missing h")? as u32;
    if width == 0 || height == 0 || width > MAX_W || height > MAX_H {
        return Err(format!("bad frame size {width}x{height}"));
    }
    let quads_at = json.find("\"quads\"").ok_or("missing quads")?;
    let bytes = json.as_bytes();
    let mut i = quads_at;
    while i < bytes.len() && bytes[i] != b'[' {
        i += 1;
    }
    if i >= bytes.len() {
        return Err("quads is not an array".into());
    }
    i += 1; // past the outer '['
    let mut quads: Vec<Quad> = Vec::new();
    loop {
        // Skip separators/whitespace between quad arrays.
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
            i += 1;
        }
        if i >= bytes.len() {
            return Err("unterminated quads array".into());
        }
        if bytes[i] == b']' {
            break;
        }
        if bytes[i] != b'[' {
            return Err(format!("expected quad array at byte {i}"));
        }
        i += 1;
        // Tokenize one quad: numbers and one "#hex" string.
        let mut nums: Vec<f64> = Vec::new();
        let mut color: Option<&'static str> = None;
        let mut color_at = usize::MAX; // nums.len() when colour seen
        loop {
            while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | b',') {
                i += 1;
            }
            if i >= bytes.len() {
                return Err("unterminated quad".into());
            }
            match bytes[i] {
                b']' => {
                    i += 1;
                    break;
                }
                b'"' => {
                    let start = i + 1;
                    let mut end = start;
                    while end < bytes.len() && bytes[end] != b'"' {
                        end += 1;
                    }
                    if end >= bytes.len() {
                        return Err("unterminated colour string".into());
                    }
                    let s = &json[start..end];
                    if !s.starts_with('#') {
                        return Err(format!("bad quad colour {s:?}"));
                    }
                    color = Some(match intern.get(s) {
                        Some(c) => c,
                        None => {
                            let leaked: &'static str = Box::leak(s.to_string().into_boxed_str());
                            intern.insert(s.to_string(), leaked);
                            leaked
                        }
                    });
                    color_at = nums.len();
                    i = end + 1;
                }
                b'-' | b'0'..=b'9' => {
                    let start = i;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_digit()
                            || matches!(bytes[i], b'-' | b'.' | b'e' | b'E' | b'+'))
                    {
                        i += 1;
                    }
                    let v: f64 = json[start..i]
                        .parse()
                        .map_err(|_| "bad number in quad".to_string())?;
                    nums.push(v);
                }
                _ => return Err(format!("unexpected byte in quad at {i}")),
            }
        }
        // [x,y,w,h, colour, radius,z] (slice 2) or
        // [x,y,w,h, colour, radius,z,material,phase] (slice 3).
        let color = color.ok_or("quad without colour")?;
        if color_at != 4 || (nums.len() != 6 && nums.len() != 8) {
            return Err(format!(
                "quad shape: {} numbers, colour at {color_at}",
                nums.len()
            ));
        }
        let material = if nums.len() == 8 {
            Material::from_id(nums[6] as i64)
        } else {
            Material::Flat
        };
        quads.push(Quad {
            x: nums[0] as f32,
            y: nums[1] as f32,
            w: nums[2] as f32,
            h: nums[3] as f32,
            color,
            radius: nums[4] as f32,
            z: nums[5] as f32,
            material,
            phase: if nums.len() == 8 { nums[7] as f32 } else { 0.0 },
        });
        if quads.len() > MAX_QUADS {
            return Err("too many quads".into());
        }
    }
    Ok((width, height, quads))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_slice3_materials_and_phase() {
        let mut intern = HashMap::new();
        let (w, h, quads) = parse_draw_list(
            "{\"w\":800,\"h\":600,\"quads\":[[10,20,30,40,\"#3a3f4a\",0,-12.5,1,44.2],[1,2,3,4,\"#fbbf24\",2,0,5,1.5]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!((w, h), (800, 600));
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[0].material, Material::Asphalt);
        assert!((quads[0].phase - 44.2).abs() < 0.01);
        assert_eq!(quads[1].material, Material::Coin);
        assert_eq!(quads[1].color, "#fbbf24");
    }

    #[test]
    fn parses_legacy_slice2_quads_as_flat() {
        let mut intern = HashMap::new();
        let (_, _, quads) = parse_draw_list(
            "{\"w\":320,\"h\":240,\"quads\":[[0,0,10,10,\"#2563eb\",4,0]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!(quads[0].material, Material::Flat);
        assert_eq!(quads[0].phase, 0.0);
    }

    #[test]
    fn malformed_payloads_error_never_panic() {
        let mut intern = HashMap::new();
        for bad in [
            "",
            "{}",
            "{\"w\":0,\"h\":10,\"quads\":[]}",
            "{\"w\":9999,\"h\":10,\"quads\":[]}",
            "{\"w\":10,\"h\":10}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3]]}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"red\",0,0]]}",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"#fff\",0,0]",
            "{\"w\":10,\"h\":10,\"quads\":[[1,2,3,4,\"#ffffff\",0,0,1]]}",
        ] {
            assert!(
                parse_draw_list(bad, &mut intern).is_err(),
                "accepted: {bad}"
            );
        }
        // Empty quad list is a valid (sky-only) frame.
        let (_, _, quads) =
            parse_draw_list("{\"w\":10,\"h\":10,\"quads\":[]}", &mut intern).unwrap();
        assert!(quads.is_empty());
        // Unknown material ids degrade to Flat, not an error.
        let (_, _, quads) = parse_draw_list(
            "{\"w\":10,\"h\":10,\"quads\":[[0,0,5,5,\"#ffffff\",0,0,99,0]]}",
            &mut intern,
        )
        .unwrap();
        assert_eq!(quads[0].material, Material::Flat);
    }
}

// ---------------------------------------------------------------------
// Slice 4: mesh instances in the frame payload
// ---------------------------------------------------------------------
//
// Extended shape (all additions optional, slice-2/3 payloads
// parse unchanged):
//   {"w":W,"h":H,"quads":[...],
//    "camera3d":{"eye":[x,y,z],"target":[x,y,z],"fov":62},
//    "meshes":[{"model":"/var/lib/sevyn/apps/runner/assets/models/coin.glb",
//               "pos":[x,y,z],"rotY":radians,"rotX":radians,
//               "scale":1,"wireframe":false,"tint":[r,g,b,a]}, ...]}
// The daemon loads+caches the glTF model at `model` (path
// allowlist in sevyn-gamed) and draws it with depth + lighting
// over the quad pass. Caps keep a broken client from asking
// for unbounded work.

use crate::mesh::Camera3d;

pub const MAX_MESH_INSTANCES: usize = 512;

#[derive(Clone, Debug, PartialEq)]
pub struct MeshInstanceReq {
    pub model: String,
    pub pos: [f32; 3],
    pub rot_y: f32,
    pub rot_x: f32,
    /// Local roll (suspension attitude); 0 for legacy payloads.
    pub rot_z: f32,
    /// Instance paint/neon colours for material slots.
    pub paint: Option<[f32; 3]>,
    pub neon: Option<[f32; 3]>,
    pub scale: f32,
    /// Non-uniform scale override ([sx, sy, sz]); None = uniform.
    pub scale3: Option<[f32; 3]>,
    pub wireframe: bool,
    pub tint: [f32; 4],
    pub anim: Option<AnimReq>,
    pub morph: Vec<f32>,
    pub cast_shadow: bool,
}

#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub quads: Vec<Quad>,
    pub meshes: Vec<MeshInstanceReq>,
    pub camera: Option<Camera3d>,
    pub lights: Option<crate::light::SceneLights>,
    /// Static-scene upload: (id, instances) the daemon caches;
    /// later frames reference it with `use_static` instead of
    /// resending a whole city every frame (streaming updates
    /// replace the cached set under the same id).
    pub static_scene: Option<(String, Vec<MeshInstanceReq>)>,
    pub use_static: Option<String>,
}

/// Cap on static + dynamic instances merged in one frame.
pub const MAX_FRAME_INSTANCES: usize = 900;

/// Parse a full RENDER payload (quads + optional meshes/camera).
pub fn parse_frame(
    json: &str,
    intern: &mut HashMap<String, &'static str>,
) -> Result<Frame, String> {
    let (width, height, quads) = parse_draw_list(json, intern)?;
    let mut frame = Frame {
        width,
        height,
        quads,
        meshes: Vec::new(),
        camera: None,
        lights: None,
        static_scene: None,
        use_static: None,
    };
    if !json.contains("\"meshes\"")
        && !json.contains("\"camera3d\"")
        && !json.contains("\"lights\"")
        && !json.contains("\"staticScene\"")
        && !json.contains("\"useStatic\"")
    {
        return Ok(frame);
    }
    let root = crate::json::parse(json).map_err(|e| format!("frame payload: {e}"))?;
    frame.lights = parse_lights(&root)?;
    if let Some(cam) = root.get("camera3d") {
        let eye = cam
            .get("eye")
            .and_then(|v| v.as_f32s::<3>())
            .ok_or("camera3d.eye must be [x,y,z]")?;
        let target = cam
            .get("target")
            .and_then(|v| v.as_f32s::<3>())
            .ok_or("camera3d.target must be [x,y,z]")?;
        let fov = cam.get("fov").and_then(|v| v.as_f64()).unwrap_or(62.0) as f32;
        if !(10.0..=140.0).contains(&fov) {
            return Err(format!("camera3d.fov {fov} out of range"));
        }
        frame.camera = Some(Camera3d {
            eye,
            target,
            fov_degrees: fov,
            near: 0.1,
            far: 400.0,
        });
    }
    if let Some(meshes) = root.get("meshes") {
        frame.meshes = parse_mesh_array(meshes)?;
    }
    if let Some(scene) = root.get("staticScene") {
        let id = scene
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|id| !id.is_empty() && id.len() <= 64)
            .ok_or("staticScene.id must be a short string")?
            .to_string();
        let meshes = scene.get("meshes").ok_or("staticScene.meshes missing")?;
        frame.static_scene = Some((id, parse_mesh_array(meshes)?));
    }
    if let Some(id) = root.get("useStatic") {
        frame.use_static = Some(
            id.as_str()
                .filter(|id| !id.is_empty() && id.len() <= 64)
                .ok_or("useStatic must be a short string")?
                .to_string(),
        );
    }
    let total = frame.meshes.len()
        + frame
            .static_scene
            .as_ref()
            .map(|(_, m)| m.len())
            .unwrap_or(0);
    if total > MAX_FRAME_INSTANCES {
        return Err(format!("too many instances ({total})"));
    }
    if (!frame.meshes.is_empty() || frame.static_scene.is_some() || frame.use_static.is_some())
        && frame.camera.is_none()
    {
        return Err("meshes require camera3d".into());
    }
    Ok(frame)
}

fn parse_mesh_array(meshes: &crate::json::Json) -> Result<Vec<MeshInstanceReq>, String> {
    let arr = meshes.as_arr().ok_or("meshes must be an array")?;
    if arr.len() > MAX_MESH_INSTANCES {
        return Err(format!("too many mesh instances ({})", arr.len()));
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let model = m
            .get("model")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("meshes[{i}] missing model path"))?
            .to_string();
        if model.is_empty() || model.len() > 512 {
            return Err(format!("meshes[{i}] bad model path"));
        }
        let pos = m
            .get("pos")
            .and_then(|v| v.as_f32s::<3>())
            .ok_or_else(|| format!("meshes[{i}].pos must be [x,y,z]"))?;
        let scale = m.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        if !(0.001..=1000.0).contains(&scale) {
            return Err(format!("meshes[{i}].scale {scale} out of range"));
        }
        out.push(MeshInstanceReq {
            model,
            pos,
            rot_y: m.get("rotY").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            rot_x: m.get("rotX").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            rot_z: m.get("rotZ").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            paint: m.get("paint").and_then(|v| v.as_f32s::<3>()),
            neon: m.get("neon").and_then(|v| v.as_f32s::<3>()),
            scale,
            scale3: m
                .get("scale3")
                .and_then(|v| v.as_f32s::<3>())
                .filter(|s| s.iter().all(|c| (0.001..=1000.0).contains(c))),
            wireframe: m
                .get("wireframe")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            tint: m
                .get("tint")
                .and_then(|v| v.as_f32s::<4>())
                .unwrap_or([1.0, 1.0, 1.0, 1.0]),
            anim: m.get("anim").and_then(|a| {
                a.get("clip").and_then(|c| c.as_str()).map(|clip| AnimReq {
                    clip: clip.to_string(),
                    time: a.get("time").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                    looping: a.get("loop").and_then(|v| v.as_bool()).unwrap_or(true),
                })
            }),
            morph: m
                .get("morph")
                .and_then(|v| v.as_arr())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_f64().map(|f| f as f32))
                        .collect()
                })
                .unwrap_or_default(),
            cast_shadow: m
                .get("castShadow")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        });
    }
    Ok(out)
}

#[cfg(test)]
mod frame_tests {
    use super::*;

    #[test]
    fn parses_mesh_instances_and_camera() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[[0,0,10,10,"#87ceeb",0,-100,4,0]],
                "camera3d":{"eye":[0,5.4,8.6],"target":[0,0.9,-12],"fov":62},
                "meshes":[{"model":"/var/lib/sevyn/apps/runner/assets/models/coin.glb",
                           "pos":[0,0.9,-8],"rotY":1.5,"scale":1},
                          {"model":"/data/Projects/game/assets/rock.glb",
                           "pos":[2,0,-20],"wireframe":true,"tint":[1,0.5,0.5,1]}]}"##,
            &mut intern,
        )
        .unwrap();
        assert_eq!(frame.quads.len(), 1);
        assert_eq!(frame.meshes.len(), 2);
        assert_eq!(frame.meshes[0].pos, [0.0, 0.9, -8.0]);
        assert!((frame.meshes[0].rot_y - 1.5).abs() < 1e-6);
        assert!(frame.meshes[1].wireframe);
        assert_eq!(frame.camera.unwrap().fov_degrees, 62.0);
    }

    #[test]
    fn legacy_payload_has_no_meshes() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":320,"h":240,"quads":[[0,0,10,10,"#2563eb",4,0]]}"##,
            &mut intern,
        )
        .unwrap();
        assert!(frame.meshes.is_empty());
        assert!(frame.camera.is_none());
    }

    #[test]
    fn bad_mesh_payloads_error() {
        let mut intern = HashMap::new();
        for bad in [
            // meshes without camera
            r##"{"w":10,"h":10,"quads":[],"meshes":[{"model":"/x.glb","pos":[0,0,0]}]}"##,
            // missing pos
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0]},"meshes":[{"model":"/x.glb"}]}"##,
            // bad scale
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0]},"meshes":[{"model":"/x.glb","pos":[0,0,0],"scale":0}]}"##,
            // bad fov
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0],"fov":999}}"##,
        ] {
            assert!(parse_frame(bad, &mut intern).is_err(), "accepted: {bad}");
        }
    }
}

// ---------------------------------------------------------------------
// Engine completion: lights + animation in the frame payload
// ---------------------------------------------------------------------
//
// Extended shape (all additions optional):
//   "lights":{"sun":{"dir":[x,y,z],"color":[r,g,b],"intensity":2.6,
//                    "shadow":true},
//             "ambient":{"sky":[r,g,b],"ground":[r,g,b],"intensity":0.55},
//             "points":[{"pos":[x,y,z],"color":[r,g,b],"intensity":6,"range":0}],
//             "spots":[{"pos":[...],"dir":[...],"color":[...],
//                       "intensity":14,"range":0,"inner":18,"outer":32}],
//             "shadowCenter":[x,y,z],"shadowRadius":26,"exposure":1,
//             "fog":{"color":[r,g,b],"density":0.006},"wetness":0.9,
//             "bloom":0.55,"time":12.3}
//   meshes[i] may add "anim":{"clip":"run","time":1.25,"loop":true},
//   "morph":[0.5], "castShadow":false.
// No "lights" = the default Runner daytime rig (sun+shadows).

use crate::light::{DirectionalLight, PointLight, SceneLights, SpotLight};

#[derive(Clone, Debug, PartialEq)]
pub struct AnimReq {
    pub clip: String,
    pub time: f32,
    pub looping: bool,
}

pub fn parse_lights(root: &crate::json::Json) -> Result<Option<SceneLights>, String> {
    let Some(l) = root.get("lights") else {
        return Ok(None);
    };
    let mut lights = SceneLights::default();
    if let Some(sun) = l.get("sun") {
        if sun.get("off").and_then(|v| v.as_bool()).unwrap_or(false) {
            lights.directional = None;
        } else {
            lights.directional = Some(DirectionalLight {
                direction: sun
                    .get("dir")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([0.45, 0.85, 0.55]),
                color: sun
                    .get("color")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([1.0, 0.95, 0.85]),
                intensity: sun.get("intensity").and_then(|v| v.as_f64()).unwrap_or(2.6) as f32,
                cast_shadow: sun.get("shadow").and_then(|v| v.as_bool()).unwrap_or(true),
            });
        }
    }
    if let Some(ambient) = l.get("ambient") {
        if let Some(sky) = ambient.get("sky").and_then(|v| v.as_f32s::<3>()) {
            lights.ambient_sky = sky;
        }
        if let Some(ground) = ambient.get("ground").and_then(|v| v.as_f32s::<3>()) {
            lights.ambient_ground = ground;
        }
        if let Some(i) = ambient.get("intensity").and_then(|v| v.as_f64()) {
            lights.ambient_intensity = i as f32;
        }
    }
    if let Some(points) = l.get("points").and_then(|v| v.as_arr()) {
        if points.len() > crate::light::MAX_POINT_SPOT {
            return Err(format!("too many point lights ({})", points.len()));
        }
        lights.points = points
            .iter()
            .map(|p| PointLight {
                position: p
                    .get("pos")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([0.0; 3]),
                color: p
                    .get("color")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([1.0; 3]),
                intensity: p.get("intensity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                range: p.get("range").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
            })
            .collect();
    }
    if let Some(spots) = l.get("spots").and_then(|v| v.as_arr()) {
        if spots.len() > crate::light::MAX_POINT_SPOT {
            return Err(format!("too many spot lights ({})", spots.len()));
        }
        lights.spots = spots
            .iter()
            .map(|p| SpotLight {
                position: p
                    .get("pos")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([0.0; 3]),
                direction: p
                    .get("dir")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([0.0, -1.0, 0.0]),
                color: p
                    .get("color")
                    .and_then(|v| v.as_f32s::<3>())
                    .unwrap_or([1.0; 3]),
                intensity: p.get("intensity").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                range: p.get("range").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                inner_cone_degrees: p.get("inner").and_then(|v| v.as_f64()).unwrap_or(15.0) as f32,
                outer_cone_degrees: p.get("outer").and_then(|v| v.as_f64()).unwrap_or(30.0) as f32,
            })
            .collect();
    }
    if let Some(center) = l.get("shadowCenter").and_then(|v| v.as_f32s::<3>()) {
        lights.shadow_center = center;
    }
    if let Some(radius) = l.get("shadowRadius").and_then(|v| v.as_f64()) {
        lights.shadow_radius = (radius as f32).clamp(1.0, 200.0);
    }
    if let Some(exposure) = l.get("exposure").and_then(|v| v.as_f64()) {
        lights.exposure = (exposure as f32).clamp(0.05, 8.0);
    }
    // Realism pass atmosphere (all optional, clamped).
    if let Some(fog) = l.get("fog") {
        if let Some(color) = fog.get("color").and_then(|v| v.as_f32s::<3>()) {
            lights.fog_color = color;
        }
        if let Some(d) = fog.get("density").and_then(|v| v.as_f64()) {
            lights.fog_density = (d as f32).clamp(0.0, 0.05);
        }
    }
    if let Some(w) = l.get("wetness").and_then(|v| v.as_f64()) {
        lights.wetness = (w as f32).clamp(0.0, 1.0);
    }
    if let Some(b) = l.get("bloom").and_then(|v| v.as_f64()) {
        lights.bloom = (b as f32).clamp(0.0, 1.0);
    }
    if let Some(t) = l.get("time").and_then(|v| v.as_f64()) {
        lights.time = t as f32;
    }
    Ok(Some(lights))
}

#[cfg(test)]
mod lights_tests {
    use super::*;

    #[test]
    fn parses_lights_anim_morph() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,-12],"fov":62},
                "lights":{"sun":{"dir":[0.3,1,0.2],"intensity":3,"shadow":true},
                          "points":[{"pos":[1,2,3],"color":[1,0,0],"intensity":6}],
                          "spots":[{"pos":[0,4,0],"dir":[0,-1,0],"inner":10,"outer":25}],
                          "shadowCenter":[0,0,-6],"shadowRadius":18},
                "meshes":[{"model":"/var/lib/sevyn/apps/runner/assets/models/runner.glb",
                           "pos":[0,0,0],"anim":{"clip":"run","time":1.25},
                           "morph":[0.5],"castShadow":true}]}"##,
            &mut intern,
        )
        .unwrap();
        let lights = frame.lights.expect("lights parsed");
        assert_eq!(lights.points.len(), 1);
        assert_eq!(lights.spots[0].outer_cone_degrees, 25.0);
        assert_eq!(lights.shadow_radius, 18.0);
        assert_eq!(lights.fog_density, 0.0, "fog off unless asked");
        assert_eq!(lights.wetness, 0.0);
        assert_eq!(lights.bloom, 0.0);
        assert!(lights.shadows_enabled());
        let anim = frame.meshes[0].anim.as_ref().expect("anim parsed");
        assert_eq!(anim.clip, "run");
        assert!((anim.time - 1.25).abs() < 1e-6);
        assert_eq!(frame.meshes[0].morph, vec![0.5]);
        // Legacy payload: no lights -> None (daemon defaults).
        let legacy = parse_frame(r##"{"w":10,"h":10,"quads":[]}"##, &mut intern).unwrap();
        assert!(legacy.lights.is_none());
    }
}

#[cfg(test)]
mod underground_tests {
    use super::*;

    #[test]
    fn parses_paint_neon_rotz_scale3_and_static_scene() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,0],"fov":62},
                "staticScene":{"id":"city-3-3","meshes":[
                  {"model":"/var/lib/sevyn/apps/underground/assets/models/building-0-2.glb",
                   "pos":[10,0,-20],"scale3":[1,1.8,1],"castShadow":false}]},
                "useStatic":"city-3-3",
                "meshes":[{"model":"/var/lib/sevyn/apps/underground/assets/models/car-coupe.glb",
                           "pos":[0,0.42,0],"rotY":1.2,"rotX":-0.03,"rotZ":0.05,
                           "paint":[0.9,0.1,0.2],"neon":[0.1,0.9,1]}]}"##,
            &mut intern,
        )
        .unwrap();
        let (id, statics) = frame.static_scene.expect("static scene parsed");
        assert_eq!(id, "city-3-3");
        assert_eq!(statics[0].scale3, Some([1.0, 1.8, 1.0]));
        assert!(!statics[0].cast_shadow);
        assert_eq!(frame.use_static.as_deref(), Some("city-3-3"));
        let car = &frame.meshes[0];
        assert!((car.rot_z - 0.05).abs() < 1e-6);
        assert_eq!(car.paint, Some([0.9, 0.1, 0.2]));
        assert_eq!(car.neon, Some([0.1, 0.9, 1.0]));
        // Legacy payload: defaults stay inert.
        let legacy = parse_frame(
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0]},
                 "meshes":[{"model":"/x.glb","pos":[0,0,0]}]}"##,
            &mut intern,
        )
        .unwrap();
        assert_eq!(legacy.meshes[0].rot_z, 0.0);
        assert!(legacy.meshes[0].paint.is_none());
        assert!(legacy.static_scene.is_none());
        // Bad static id rejected.
        assert!(parse_frame(
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0]},
                 "staticScene":{"id":"","meshes":[]}}"##,
            &mut intern,
        )
        .is_err());
    }
}
