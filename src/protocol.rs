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
//! v0.15.0: optional top-level "world" object (world.rs) —
//! daemon-rendered terrain/water/sky/vegetation/crowd/actors
//! with streaming/virtualized knobs; requires camera3d. Old
//! daemons ignore the key; the reply's "world" stats block is
//! the proof it rendered (absent = knob-mirror fallback).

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
    /// Previous-frame instance transform (velocity buffer,
    /// slice B): prevPos + optional prevRotY/X/Z (missing
    /// rotations default to current in the daemon). None =
    /// static instance (camera-motion velocity only).
    pub prev_pos: Option<[f32; 3]>,
    pub prev_rot_y: Option<f32>,
    pub prev_rot_x: Option<f32>,
    pub prev_rot_z: Option<f32>,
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
    /// v0.15.0 world protocol request (world.rs).
    pub world: Option<crate::world::WorldRequest>,
    /// v0.21.2: per-model stats in the RENDER reply are
    /// opt-in (editor inspector). Games never read them and
    /// Hartford's 29+ cell models made the reply tens of KB
    /// of JSON parsed into JS objects every frame.
    pub model_stats: bool,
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
        world: None,
        model_stats: false,
    };
    if !json.contains("\"meshes\"")
        && !json.contains("\"camera3d\"")
        && !json.contains("\"lights\"")
        && !json.contains("\"staticScene\"")
        && !json.contains("\"useStatic\"")
        && !json.contains("\"world\"")
    {
        return Ok(frame);
    }
    let root = crate::json::parse(json).map_err(|e| format!("frame payload: {e}"))?;
    frame.model_stats = root
        .get("modelStats")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    frame.lights = parse_lights(&root)?;
    frame.world = crate::world::parse_world(&root)?;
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
        // Previous-frame camera (velocity buffer, slice B):
        // prevEye and prevTarget come as a pair; one without
        // the other is a sender bug, rejected loudly.
        let prev_eye = match cam.get("prevEye") {
            Some(v) => Some(v.as_f32s::<3>().ok_or("camera3d.prevEye must be [x,y,z]")?),
            None => None,
        };
        let prev_target = match cam.get("prevTarget") {
            Some(v) => Some(
                v.as_f32s::<3>()
                    .ok_or("camera3d.prevTarget must be [x,y,z]")?,
            ),
            None => None,
        };
        if prev_eye.is_some() != prev_target.is_some() {
            return Err("camera3d.prevEye/prevTarget must be sent as a pair".into());
        }
        frame.camera = Some(Camera3d {
            eye,
            target,
            fov_degrees: fov,
            near: 0.1,
            far: 400.0,
            prev_eye,
            prev_target,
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
    if frame.world.is_some() && frame.camera.is_none() {
        return Err("world requires camera3d".into());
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
            prev_pos: match m.get("prevPos") {
                Some(v) => Some(
                    v.as_f32s::<3>()
                        .ok_or_else(|| format!("meshes[{i}].prevPos must be [x,y,z]"))?,
                ),
                None => None,
            },
            prev_rot_y: m.get("prevRotY").and_then(|v| v.as_f64()).map(|f| f as f32),
            prev_rot_x: m.get("prevRotX").and_then(|v| v.as_f64()).map(|f| f as f32),
            prev_rot_z: m.get("prevRotZ").and_then(|v| v.as_f64()).map(|f| f as f32),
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
// HDR pipeline (v0.10.0 slice A, all optional):
//   lights.quality{"tier":1,"ssaoScale":0.5,"motionBlurSamples":12,
//     "planarScale":0.5,"volumetricSteps":24,"volumetricScale":0.5,
//     "shadowMapSize":2048,"spotShadowCount":2,"spotShadowSize":1024}
//     (tier picks the preset, explicit fields override it)
//   lights.groundY, lights.fog.heightFalloff,
//   lights.clearcoat{"amount":1,"roughness":0.07},
//   lights.frameIndex, spots[].shadow / points[].shadow bool.
//   lights.adaptive{"enabled":true,"targetMs":33.3} +
//   lights.quality.renderScale 0.5..1 (adaptive quality:
//   sender quality is the ceiling, renderer seeds from the
//   adapter and walks effective quality vs frame-time EMA;
//   enabled by default, disable for deterministic frames),
//   lights.motionBlurShutter (slice B, default 0.5),
//   lights.planar{"enabled":true,"budgetMs":33.3} and
//   lights.volumetric{"strength":1} (slice C).
//   camera3d.prevEye/prevTarget pair + meshes[].prevPos /
//   prevRotY/prevRotX/prevRotZ (slice B velocity buffer).
//   Quality explicit-off: ssaoScale 0 / motionBlurSamples 0 /
//   planarScale 0 / volumetricSteps 0 disable that pass.
//   meshes[i] may add "anim":{"clip":"run","time":1.25,"loop":true},
//   "morph":[0.5], "castShadow":false.
// No "lights" = the default Runner daytime rig (sun+shadows).

use crate::light::{DirectionalLight, PointLight, RenderQuality, SceneLights, SpotLight};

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
        // Clustered forward (increment 2): up to
        // MAX_CLUSTER_LIGHTS point+spot combined.
        if points.len() > crate::light::MAX_CLUSTER_LIGHTS {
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
                cast_shadow: p.get("shadow").and_then(|v| v.as_bool()).unwrap_or(false),
            })
            .collect();
    }
    if let Some(spots) = l.get("spots").and_then(|v| v.as_arr()) {
        if spots.len() + lights.points.len() > crate::light::MAX_CLUSTER_LIGHTS {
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
                cast_shadow: p.get("shadow").and_then(|v| v.as_bool()).unwrap_or(false),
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
        if let Some(h) = fog.get("heightFalloff").and_then(|v| v.as_f64()) {
            lights.fog_height_falloff = (h as f32).clamp(0.0, 2.0);
        }
    }
    // HDR pipeline (v0.10.0 slice A, all optional, clamped).
    if let Some(q) = l.get("quality") {
        let tier = q.get("tier").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let mut quality = RenderQuality::for_tier(tier.clamp(0.0, 3.0) as u8);
        if let Some(v) = q.get("ssaoScale").and_then(|v| v.as_f64()) {
            quality.ssao_scale = v as f32;
        }
        if let Some(v) = q.get("motionBlurSamples").and_then(|v| v.as_f64()) {
            quality.motion_blur_samples = v.clamp(0.0, 64.0) as u32;
        }
        if let Some(v) = q.get("planarScale").and_then(|v| v.as_f64()) {
            quality.planar_scale = v as f32;
        }
        if let Some(v) = q.get("volumetricSteps").and_then(|v| v.as_f64()) {
            quality.volumetric_steps = v.clamp(0.0, 128.0) as u32;
        }
        if let Some(v) = q.get("volumetricScale").and_then(|v| v.as_f64()) {
            quality.volumetric_scale = v as f32;
        }
        if let Some(v) = q.get("shadowMapSize").and_then(|v| v.as_f64()) {
            quality.shadow_map_size = v.clamp(0.0, 8192.0) as u32;
        }
        if let Some(v) = q.get("spotShadowCount").and_then(|v| v.as_f64()) {
            quality.spot_shadow_count = v.clamp(0.0, 16.0) as u32;
        }
        if let Some(v) = q.get("spotShadowSize").and_then(|v| v.as_f64()) {
            quality.spot_shadow_size = v.clamp(0.0, 4096.0) as u32;
        }
        if let Some(v) = q.get("renderScale").and_then(|v| v.as_f64()) {
            quality.render_scale = v as f32;
        }
        if let Some(v) = q.get("taa").and_then(|v| v.as_bool()) {
            quality.taa_enabled = v;
        }
        if let Some(v) = q.get("taaHistoryWeight").and_then(|v| v.as_f64()) {
            quality.taa_history_weight = v as f32;
        }
        // Increment 2 knobs.
        if let Some(v) = q.get("clustered").and_then(|v| v.as_bool()) {
            quality.clustered_enabled = v;
        }
        if let Some(v) = q.get("maxClusterLights").and_then(|v| v.as_f64()) {
            quality.max_cluster_lights = v.clamp(0.0, 256.0) as u32;
        }
        if let Some(v) = q.get("shadowAtlasSize").and_then(|v| v.as_f64()) {
            quality.shadow_atlas_size = v.clamp(0.0, 8192.0) as u32;
        }
        if let Some(v) = q.get("probeGi").and_then(|v| v.as_bool()) {
            quality.probe_gi_enabled = v;
        }
        if let Some(v) = q.get("ssrScale").and_then(|v| v.as_f64()) {
            quality.ssr_scale = v as f32;
        }
        if let Some(v) = q.get("ssrSteps").and_then(|v| v.as_f64()) {
            quality.ssr_steps = v.clamp(0.0, 256.0) as u32;
        }
        lights.quality = quality.clamped();
    }
    if let Some(y) = l.get("groundY").and_then(|v| v.as_f64()) {
        lights.ground_y = (y as f32).clamp(-100.0, 100.0);
    }
    if let Some(cc) = l.get("clearcoat") {
        if let Some(a) = cc.get("amount").and_then(|v| v.as_f64()) {
            lights.clearcoat = (a as f32).clamp(0.0, 2.0);
        }
        if let Some(r) = cc.get("roughness").and_then(|v| v.as_f64()) {
            lights.clearcoat_roughness = (r as f32).clamp(0.01, 1.0);
        }
    }
    if let Some(fi) = l.get("frameIndex").and_then(|v| v.as_f64()) {
        lights.frame_index = fi.max(0.0) as u64;
    }
    if let Some(v) = l.get("motionBlurShutter").and_then(|v| v.as_f64()) {
        lights.motion_blur_shutter = (v as f32).clamp(0.0, 2.0);
    }
    if let Some(pl) = l.get("planar") {
        if let Some(e) = pl.get("enabled").and_then(|v| v.as_bool()) {
            lights.planar_enabled = e;
        }
        if let Some(b) = pl.get("budgetMs").and_then(|v| v.as_f64()) {
            lights.planar_budget_ms = (b as f32).clamp(4.0, 250.0);
        }
    }
    if let Some(ad) = l.get("adaptive") {
        if let Some(e) = ad.get("enabled").and_then(|v| v.as_bool()) {
            lights.adaptive.enabled = e;
        }
        if let Some(t) = ad.get("targetMs").and_then(|v| v.as_f64()) {
            lights.adaptive.target_ms = t as f32;
        }
        if let Some(d) = ad.get("drs").and_then(|v| v.as_bool()) {
            lights.adaptive.drs_enabled = d;
        }
        lights.adaptive = lights.adaptive.clamped();
    }
    if let Some(vo) = l.get("volumetric") {
        if let Some(st) = vo.get("strength").and_then(|v| v.as_f64()) {
            lights.volumetric_strength = (st as f32).clamp(0.0, 2.0);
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
    if let Some(v) = l.get("probeGiStrength").and_then(|v| v.as_f64()) {
        lights.probe_gi_strength = (v as f32).clamp(0.0, 2.0);
    }
    if let Some(v) = l.get("ssrStrength").and_then(|v| v.as_f64()) {
        lights.ssr_strength = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(id) = l.get("sceneId").and_then(|v| v.as_str()) {
        // Bounded: scene ids key DRS memory, not content.
        lights.scene_id = id.chars().take(64).collect();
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

    #[test]
    fn parses_hdr_quality_clearcoat_shadow_flags() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,-12],"fov":62},
                "lights":{"quality":{"tier":2,"spotShadowCount":3,
                                     "volumetricSteps":999,"ssaoScale":7},
                          "groundY":0.5,
                          "fog":{"density":0.006,"heightFalloff":0.22},
                          "clearcoat":{"amount":0.8,"roughness":0.12},
                          "frameIndex":1234,
                          "points":[{"pos":[1,2,3],"shadow":true}],
                          "spots":[{"pos":[0,6,0],"dir":[0,-1,0],"shadow":true},
                                   {"pos":[4,6,0],"dir":[0,-1,0]}]},
                "meshes":[]}"##,
            &mut intern,
        )
        .unwrap();
        let lights = frame.lights.expect("lights parsed");
        // Tier 2 preset, explicit fields override, wild values clamp.
        assert_eq!(lights.quality.tier, 2);
        assert_eq!(lights.quality.shadow_map_size, 2048);
        assert_eq!(lights.quality.spot_shadow_count, 3);
        assert_eq!(lights.quality.volumetric_steps, 64, "clamped");
        assert_eq!(lights.quality.ssao_scale, 1.0, "clamped");
        assert_eq!(lights.ground_y, 0.5);
        assert!((lights.fog_height_falloff - 0.22).abs() < 1e-6);
        assert!((lights.clearcoat - 0.8).abs() < 1e-6);
        assert!((lights.clearcoat_roughness - 0.12).abs() < 1e-6);
        assert_eq!(lights.frame_index, 1234);
        assert!(lights.points[0].cast_shadow);
        assert!(lights.spots[0].cast_shadow);
        assert!(!lights.spots[1].cast_shadow, "shadow defaults off");
        // Tier-only quality = the preset; absent quality = tier 1.
        let tier0 = parse_frame(
            r##"{"w":10,"h":10,"quads":[],"lights":{"quality":{"tier":0}}}"##,
            &mut intern,
        )
        .unwrap()
        .lights
        .unwrap();
        assert_eq!(tier0.quality, crate::light::RenderQuality::for_tier(0));
        // Tier 3 Ultra preset over the wire (v0.24.0).
        let tier3 = parse_frame(
            r##"{"w":10,"h":10,"quads":[],"lights":{"quality":{"tier":3}}}"##,
            &mut intern,
        )
            .unwrap()
            .lights
            .unwrap();
        assert_eq!(tier3.quality, crate::light::RenderQuality::for_tier(3));
        let plain = parse_frame(
            r##"{"w":10,"h":10,"quads":[],"lights":{"wetness":0.5}}"##,
            &mut intern,
        )
        .unwrap()
        .lights
        .unwrap();
        assert_eq!(plain.quality.tier, 1);
        assert_eq!(plain.clearcoat, 1.0, "paint lobe default preserved");
        assert_eq!(plain.fog_height_falloff, 0.0, "flat fog default");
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

#[cfg(test)]
mod prev_tests {
    use super::*;

    #[test]
    fn parses_prev_transform_camera_and_quality() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,0],"fov":62,
                            "prevEye":[0,5,10],"prevTarget":[0,1,1]},
                "lights":{"quality":{"tier":0},"motionBlurShutter":0.75},
                "meshes":[{"model":"/x/car.glb","pos":[1,0,-4],"rotY":1.2,
                           "prevPos":[0.8,0,-3.4],"prevRotY":1.1},
                          {"model":"/x/building.glb","pos":[5,0,-20]}]}"##,
            &mut intern,
        )
        .unwrap();
        let cam = frame.camera.unwrap();
        assert_eq!(cam.prev_eye, Some([0.0, 5.0, 10.0]));
        assert_eq!(cam.prev_target, Some([0.0, 1.0, 1.0]));
        assert!(cam.has_prev());
        let car = &frame.meshes[0];
        assert_eq!(car.prev_pos, Some([0.8, 0.0, -3.4]));
        assert_eq!(car.prev_rot_y, Some(1.1));
        assert_eq!(car.prev_rot_x, None);
        // Static instance: no prev fields at all.
        assert_eq!(frame.meshes[1].prev_pos, None);
        assert_eq!(frame.meshes[1].prev_rot_y, None);
        let lights = frame.lights.unwrap();
        assert_eq!(lights.quality.tier, 0);
        assert_eq!(lights.quality.ssao_scale, 0.25);
        assert_eq!(lights.quality.motion_blur_samples, 8);
        assert_eq!(lights.motion_blur_shutter, 0.75);
    }

    #[test]
    fn quality_overrides_and_explicit_off() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":10,"h":10,"quads":[],
                "lights":{"quality":{"tier":2,"ssaoScale":0,"motionBlurSamples":0,
                                     "planarScale":0.5,"volumetricSteps":24,
                                     "shadowMapSize":2048,"spotShadowCount":2}}}"##,
            &mut intern,
        )
        .unwrap();
        let q = frame.lights.unwrap().quality;
        assert_eq!(q.tier, 2);
        assert!(!q.ssao_enabled(), "explicit ssaoScale 0 disables");
        assert!(!q.motion_blur_enabled(), "explicit samples 0 disables");
        assert_eq!(q.planar_scale, 0.5);
        assert_eq!(q.volumetric_steps, 24);
        assert_eq!(q.shadow_map_size, 2048);
        assert_eq!(q.spot_shadow_count, 2);
        // No quality object: default tier 1, effects on.
        let frame =
            parse_frame(r##"{"w":10,"h":10,"quads":[],"lights":{}}"##, &mut intern).unwrap();
        let lights = frame.lights.unwrap();
        assert_eq!(lights.quality.tier, 1);
        assert!(lights.quality.ssao_enabled());
        assert_eq!(lights.motion_blur_shutter, 0.5);
    }

    #[test]
    fn prev_pair_and_shape_rejected() {
        let mut intern = HashMap::new();
        // prevEye without prevTarget.
        assert!(parse_frame(
            r##"{"w":10,"h":10,"quads":[],
                 "camera3d":{"eye":[0,0,5],"target":[0,0,0],"prevEye":[0,0,6]}}"##,
            &mut intern,
        )
        .is_err());
        // Malformed prevPos.
        assert!(parse_frame(
            r##"{"w":10,"h":10,"quads":[],
                 "camera3d":{"eye":[0,0,5],"target":[0,0,0]},
                 "meshes":[{"model":"/x.glb","pos":[0,0,0],"prevPos":[0,0]}]}"##,
            &mut intern,
        )
        .is_err());
        // Legacy payload: prev fields inert.
        let legacy = parse_frame(
            r##"{"w":10,"h":10,"quads":[],
                 "camera3d":{"eye":[0,0,5],"target":[0,0,0]},
                 "meshes":[{"model":"/x.glb","pos":[0,0,0]}]}"##,
            &mut intern,
        )
        .unwrap();
        assert_eq!(legacy.camera.unwrap().prev_eye, None);
        assert_eq!(legacy.meshes[0].prev_pos, None);
    }
}

#[cfg(test)]
mod realism12_tests {
    use super::*;

    #[test]
    fn parses_quality_planar_volumetric_fields() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,0],"fov":62},
                "lights":{"quality":{"tier":2,"volumetricSteps":32},
                          "groundY":0.25,"frameIndex":77,
                          "fog":{"density":0.008,"heightFalloff":0.2},
                          "clearcoat":{"amount":0.7,"roughness":0.05},
                          "planar":{"enabled":false,"budgetMs":20},
                          "volumetric":{"strength":1.4},
                          "spots":[{"pos":[0,6,0],"dir":[0,-1,0],"shadow":true}],
                          "points":[{"pos":[1,2,3],"shadow":true}]}}"##,
            &mut intern,
        )
        .unwrap();
        let lights = frame.lights.expect("lights parsed");
        assert_eq!(lights.quality.tier, 2);
        assert_eq!(lights.quality.planar_scale, 1.0, "tier preset");
        assert_eq!(lights.quality.volumetric_steps, 32, "override wins");
        assert_eq!(lights.ground_y, 0.25);
        assert_eq!(lights.frame_index, 77);
        assert!((lights.fog_height_falloff - 0.2).abs() < 1e-6);
        assert!((lights.clearcoat - 0.7).abs() < 1e-6);
        assert!(!lights.planar_enabled);
        assert_eq!(lights.planar_budget_ms, 20.0);
        assert!((lights.volumetric_strength - 1.4).abs() < 1e-6);
        assert!(lights.spots[0].cast_shadow);
        assert!(lights.points[0].cast_shadow);
        // Adaptive defaults on; render scale native.
        assert!(lights.adaptive.enabled);
        assert_eq!(lights.adaptive.target_ms, 33.3);
        assert_eq!(lights.quality.render_scale, 1.0);
        // Absent fields: tier-1 defaults, planar on.
        let legacy = parse_frame(
            r##"{"w":10,"h":10,"quads":[],"camera3d":{"eye":[0,0,5],"target":[0,0,0]},
                 "lights":{"wetness":0.9}}"##,
            &mut intern,
        )
        .unwrap();
        let lights = legacy.lights.unwrap();
        assert_eq!(lights.quality.tier, 1);
        assert!(lights.planar_enabled);
        assert_eq!(lights.volumetric_strength, 1.0);
    }

    #[test]
    fn parses_adaptive_and_render_scale() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,9],"target":[0,1,0],"fov":62},
                "lights":{"quality":{"tier":2,"renderScale":0.7,"taa":false,"taaHistoryWeight":0.8},
                          "adaptive":{"enabled":true,"targetMs":16.7,"drs":false},
                          "sceneId":"neon-district"}}"##,
            &mut intern,
        )
        .unwrap();
        let lights = frame.lights.expect("lights parsed");
        assert_eq!(lights.quality.render_scale, 0.7);
        assert!(lights.adaptive.enabled);
        assert!((lights.adaptive.target_ms - 16.7).abs() < 1e-6);
        assert!(!lights.quality.taa_enabled);
        assert!((lights.quality.taa_history_weight - 0.8).abs() < 1e-6);
        assert!(!lights.adaptive.drs_enabled);
        assert_eq!(lights.scene_id, "neon-district");
        // Wild values clamp; explicit disable parses.
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "lights":{"quality":{"tier":1,"renderScale":0.05},
                          "adaptive":{"enabled":false,"targetMs":9999}}}"##,
            &mut intern,
        )
        .unwrap();
        let lights = frame.lights.expect("lights parsed");
        assert_eq!(lights.quality.render_scale, 0.5, "floor clamp");
        assert!(!lights.adaptive.enabled);
        assert_eq!(lights.adaptive.target_ms, 250.0, "target clamp");
    }

    #[test]
    fn parses_world_frame_and_requires_camera() {
        let mut intern = HashMap::new();
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,18,42],"target":[0,4,-40],"fov":62},
                "world":{"v":1,"tier":1,"terrain":{"seed":7},
                         "actors":[{"kind":"ragdoll","pos":[3,2,-22]}]}}"##,
            &mut intern,
        )
        .unwrap();
        let world = frame.world.expect("world parsed");
        assert_eq!(world.tier, 1);
        assert_eq!(world.actors.len(), 1);
        // World without camera is a sender bug, rejected loudly.
        let err = parse_frame(
            r##"{"w":800,"h":600,"quads":[],"world":{"v":1,"tier":1}}"##,
            &mut intern,
        )
        .unwrap_err();
        assert!(err.contains("world requires camera3d"), "{err}");
        // v0.18.0 vehicle actor kind over the wire.
        let frame = parse_frame(
            r##"{"w":800,"h":600,"quads":[],
                "camera3d":{"eye":[0,5,20],"target":[0,1,0],"fov":62},
                "world":{"v":1,"tier":1,"actors":[
                  {"id":"player","seq":7,"kind":"vehicle","pos":[0,0,0],
                   "heading":0.5,"vel":[1,0,9],"throttle":0.8,"steer":-0.2,
                   "handbrake":false,"nitro":true,"simSeconds":0}]}}"##,
            &mut intern,
        )
        .unwrap();
        let world = frame.world.expect("vehicle world parsed");
        assert_eq!(world.actors.len(), 1);
        assert_eq!(world.actors[0].kind, crate::world::ActorKind::Vehicle);
        assert_eq!(world.actors[0].id.as_deref(), Some("player"));
        assert!((world.actors[0].heading - 0.5).abs() < 1e-6);
        assert!(world.actors[0].nitro);
        // Legacy payload: world stays None.
        let legacy = parse_frame(r##"{"w":800,"h":600,"quads":[]}"##, &mut intern).unwrap();
        assert!(legacy.world.is_none());
    }
}
