//! Virtualized-geometry showcase + benchmarks (v0.14.0):
//! cluster DAG over bumpy terrain, CPU LOD/streaming/HLOD/
//! Hi-Z policy, GPU cluster cull + indirect compaction and
//! VT resolve dispatch when an adapter exists (llvmpipe in
//! CI/sandbox — labeled software, not a GF65 perf claim),
//! CPU software raster of the selected cut to PNG, and a
//! benchmark table (QEM vs vertex-clustering error/time,
//! plan_frame cost, GPU cull/VT dispatch when available).
//! Usage: cargo run --features wgpu --example render_virtualized -- <out.png>

use std::collections::HashSet;
use std::time::Instant;

use sevyn_game_engine::gpu_virtual::{FrameInput, PagePayload};
use sevyn_game_engine::math3::Vec3;
use sevyn_game_engine::mesh::{mat_clip_point, mat_look_at, mat_mul, mat_perspective};
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::streaming_maturity::{
    cluster_into_cells, CellObjectStats, ClusterObject, DepthPyramid,
};
use sevyn_game_engine::virtual_geometry::{
    build_cluster_dag, simplify_edge_collapse, simplify_vertex_clustering, VirtualGeometryConfig,
};
use sevyn_game_engine::virtual_texture::VirtualTextureDesc;
use sevyn_game_engine::wgpu_backend::WgpuRenderer;

fn terrain(n: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
    let mut positions = Vec::new();
    for z in 0..=n {
        for x in 0..=n {
            let (fx, fz) = (x as f32, z as f32);
            let y = (fx * 0.35).sin() * (fz * 0.3).cos() * 1.6 + (fx * 0.08).sin() * 2.0;
            positions.push([fx, y, fz]);
        }
    }
    let mut indices = Vec::new();
    let w = n + 1;
    for z in 0..n {
        for x in 0..n {
            let a = (z * w + x) as u32;
            indices.extend_from_slice(&[
                a,
                a + w as u32,
                a + 1,
                a + 1,
                a + w as u32,
                a + w as u32 + 1,
            ]);
        }
    }
    (positions, indices)
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "virtualized.png".to_string());
    let (pos, idx) = terrain(48);
    let tris: Vec<[u32; 3]> = idx.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    println!("terrain: {} verts, {} tris", pos.len(), tris.len());

    // --- Simplifier benchmark: QEM edge collapse vs clustering.
    let pinned: HashSet<u32> = HashSet::new();
    let original: Vec<u32> = (0..pos.len() as u32).collect();
    for target in [1024usize, 256] {
        let t = Instant::now();
        let qem = simplify_edge_collapse(&pos, &tris, &pinned, target, &original);
        let qem_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let clu = simplify_vertex_clustering(&pos, &tris, &pinned, target, &original);
        let clu_ms = t.elapsed().as_secs_f64() * 1e3;
        match (qem, clu) {
            (Some((qt, qe)), Some((ct, ce))) => println!(
                "simplify target {target}: QEM {} tris err {qe:.4} {qem_ms:.1}ms | clustering {} tris err {ce:.4} {clu_ms:.1}ms",
                qt.len(),
                ct.len()
            ),
            _ => println!("simplify target {target}: one simplifier returned None"),
        }
    }

    let t = Instant::now();
    let dag = build_cluster_dag(&pos, &idx, VirtualGeometryConfig::for_tier(1)).expect("dag build");
    println!(
        "dag: {} clusters, {} roots, {} pages, forest={} built in {:.1}ms",
        dag.clusters.len(),
        dag.roots.len(),
        dag.pages.len(),
        dag.forest,
        t.elapsed().as_secs_f64() * 1e3
    );

    let cells = cluster_into_cells(
        &[
            ClusterObject {
                position: Vec3::new(24.0, 0.0, 24.0),
                stats: CellObjectStats {
                    triangles: 4608,
                    material_id: 0,
                    radius_m: 24.0,
                },
            },
            ClusterObject {
                position: Vec3::new(800.0, 0.0, 800.0),
                stats: CellObjectStats {
                    triangles: 4608,
                    material_id: 0,
                    radius_m: 24.0,
                },
            },
        ],
        64.0,
    );
    let camera = Vec3::new(24.0, 18.0, -34.0);
    let view = mat_look_at(camera.to_array(), [24.0, 0.0, 24.0], [0.0, 1.0, 0.0]);
    let proj = mat_perspective(1.047, 16.0 / 9.0, 0.1, 2000.0);
    let view_proj = mat_mul(&proj, &view);
    let pyramid = DepthPyramid::build(64, 36, &vec![1.0; 64 * 36]);

    // --- Frame graph: GPU dispatch if an adapter exists.
    let mut selected: Vec<u32> = Vec::new();
    match WgpuRenderer::new() {
        Ok(renderer) => {
            println!(
                "adapter: {:?} {} software={}",
                renderer.info.backend, renderer.info.name, renderer.info.software
            );
            let tex = renderer.with_virtualized_graph(1, |graph| {
                let tex = graph
                    .register_texture(VirtualTextureDesc {
                        width: 4096,
                        height: 4096,
                        bytes_per_texel: 4,
                    })
                    .expect("register vt");
                let page = graph.vt_system.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
                let inner = graph.knobs.vt_config.inner_page_size();
                graph.provide_page(
                    page,
                    PagePayload::RawRgba(
                        vec![200u8, 120, 40, 255].repeat((inner * inner) as usize),
                    ),
                );
                let queued = graph.process_feedback(&[page.pack()]);
                println!("vt feedback queued {} page(s)", queued.len());
                tex
            });
            let input = FrameInput {
                dag: &dag,
                camera_pos: camera,
                view_proj,
                screen_size: [1920.0, 1080.0],
                fov_y_rad: 1.047,
                frustum_planes: None,
                hlod_cells: &cells,
                cull_distance_m: 500.0,
                depth_pyramid: Some(&pyramid),
                gpu_depth: None,
                vt_samples: &[(tex, [0.001, 0.001], 0), (tex, [0.5, 0.5], 0)],
            };
            // Warm-up plan (streaming residency), then timed encodes.
            renderer.with_virtualized_graph(1, |graph| {
                let warm = graph.plan_frame(&input);
                println!(
                    "warm-up plan: cut {} clusters, {} page requests",
                    warm.cut.selected.len(),
                    warm.streaming.requests.len()
                );
                let uploaded = graph.service_uploads(renderer.queue());
                println!("vt pages uploaded: {}", uploaded.len());
            });
            let mut encoder = renderer
                .device()
                .create_command_encoder(&Default::default());
            let t = Instant::now();
            let (plan, _cull, resolves) = renderer.encode_virtualized_frame(&mut encoder, &input);
            renderer.queue().submit([encoder.finish()]);
            println!(
                "encode_frame: cut {} draw {} culled {} hlod {:?} resolves {} in {:.2}ms (CPU encode; GPU async)",
                plan.cut.selected.len(),
                plan.streaming.draw.len(),
                plan.cut.culled,
                plan.hlod,
                resolves.len(),
                t.elapsed().as_secs_f64() * 1e3
            );
            let stats = renderer.frame_stats();
            println!(
                "frame stats: virtualized_frames={} clusters_in_cut={} pages_requested={} pages_uploaded={}",
                stats.virtualized_frames,
                stats.virtualized_clusters_in_cut,
                stats.virtualized_pages_requested,
                stats.virtualized_pages_uploaded
            );
            selected = plan.streaming.draw.clone();
        }
        Err(e) => {
            println!("no GPU adapter ({e}); CPU policy only, labeled as such");
        }
    }
    if selected.is_empty() {
        // CPU fallback: leaf clusters (honest label above).
        selected = dag
            .clusters
            .iter()
            .filter(|c| c.is_leaf())
            .map(|c| c.id)
            .collect();
        println!("cpu fallback: rasterizing {} leaf clusters", selected.len());
    }

    // --- CPU software raster of the selected cut, colored by
    // cluster id so LOD/cluster structure is visible.
    let (w, h) = (960usize, 540usize);
    let mut rgba = vec![0u8; w * h * 4];
    for px in rgba.chunks_exact_mut(4) {
        px.copy_from_slice(&[16, 20, 32, 255]);
    }
    let mut depth = vec![f32::INFINITY; w * h];
    let mut drawn_tris = 0usize;
    for &id in &selected {
        let Some(cluster) = dag.get(id) else { continue };
        let hue = (id.wrapping_mul(2654435761) >> 24) as u8;
        let shade = 0.45 + 0.55 * ((cluster.level as f32) / 4.0).min(1.0);
        let color = [
            (hue as f32 * shade) as u8,
            ((255 - hue) as f32 * 0.7 * shade) as u8,
            (180.0 * shade) as u8,
            255,
        ];
        for tri in &cluster.triangles {
            let mut pts = [[0.0f32; 3]; 3];
            let mut ok = true;
            for (i, &vi) in tri.iter().enumerate() {
                let clip = mat_clip_point(&view_proj, pos[vi as usize]);
                if clip[3] <= 0.0 {
                    ok = false;
                    break;
                }
                pts[i] = [
                    (clip[0] / clip[3] * 0.5 + 0.5) * w as f32,
                    (0.5 - clip[1] / clip[3] * 0.5) * h as f32,
                    clip[2] / clip[3],
                ];
            }
            if !ok {
                continue;
            }
            drawn_tris += 1;
            let min_x = pts
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min)
                .max(0.0) as usize;
            let max_x = pts
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max)
                .min(w as f32 - 1.0) as usize;
            let min_y = pts
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                .max(0.0) as usize;
            let max_y = pts
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max)
                .min(h as f32 - 1.0) as usize;
            let area = (pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                - (pts[2][0] - pts[0][0]) * (pts[1][1] - pts[0][1]);
            if area.abs() < 1e-6 {
                continue;
            }
            for y in min_y..=max_y {
                for x in min_x..=max_x {
                    let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((pts[1][0] - fx) * (pts[2][1] - fy)
                        - (pts[2][0] - fx) * (pts[1][1] - fy))
                        / area;
                    let w1 = ((pts[2][0] - fx) * (pts[0][1] - fy)
                        - (pts[0][0] - fx) * (pts[2][1] - fy))
                        / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = w0 * pts[0][2] + w1 * pts[1][2] + w2 * pts[2][2];
                    let i = y * w + x;
                    if z < depth[i] {
                        depth[i] = z;
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&color);
                    }
                }
            }
        }
    }
    println!(
        "rasterized {drawn_tris} triangles from {} clusters",
        selected.len()
    );
    let png = encode_png_rgba(w as u32, h as u32, &rgba).expect("png encode");
    std::fs::write(&out, png).expect("write png");
    println!("wrote {out}");
}
