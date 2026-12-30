//! Wave 8 shader proof without RT hardware: the ray-query WGSL
//! must parse, validate (with the RAY_QUERY capability), and
//! generate SPIR-V containing the ray-query capability/opcodes.
//! This proves the shader is real and compilable by the pinned
//! naga 24; it does NOT prove execution on RTX hardware.

use sevyn_game_engine::raytrace::RT_WGSL;

#[test]
fn rt_wgsl_parses_validates_and_generates_spirv() {
    let module = naga::front::wgsl::parse_str(RT_WGSL).expect("WGSL parses");
    // Without the capability, validation must refuse: this is the
    // same gate that keeps the shader off fallback devices.
    let mut strict = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    );
    assert!(
        strict.validate(&module).is_err(),
        "ray-query shader must not validate without RAY_QUERY capability"
    );
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default() | naga::valid::Capabilities::RAY_QUERY,
    );
    let info = validator
        .validate(&module)
        .expect("WGSL validates with RAY_QUERY");
    let options = naga::back::spv::Options {
        lang_version: (1, 4),
        ..Default::default()
    };
    let pipeline = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: "cs_main".into(),
    };
    let words = naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline))
        .expect("SPIR-V generation");
    assert!(words.len() > 100, "SPIR-V words: {}", words.len());
    assert_eq!(words[0], 0x0723_0203, "SPIR-V magic");
    // OpCapability (opcode 17) with RayQueryKHR (4472) must appear.
    let has_ray_query_capability = words
        .windows(2)
        .any(|w| (w[0] & 0xffff) == 17 && w[1] == 4472);
    assert!(
        has_ray_query_capability,
        "SPIR-V declares RayQueryKHR capability"
    );
    // OpRayQueryInitializeKHR = 4473, OpRayQueryProceedKHR = 4477.
    let has_op = |op: u32| words.iter().any(|w| (w & 0xffff) == op);
    assert!(has_op(4473), "OpRayQueryInitializeKHR present");
    assert!(has_op(4477), "OpRayQueryProceedKHR present");
    eprintln!(
        "rt WGSL -> SPIR-V: {} words, RayQueryKHR declared",
        words.len()
    );
}
