//! GPU depth-pyramid + BC/ASTC atlas showcase (v0.17.0):
//! generates a Hi-Z pyramid on GPU from a synthetic depth
//! buffer (near wall + far background), transcodes a
//! gradient page to BC3 and uploads it into the adaptive
//! VT atlas, prints benchmarks (BC encode PSNR/time per
//! effort, pyramid dispatch counters, atlas format label),
//! and writes a PNG: depth | pyramid mips | BC3-decoded
//! page. Adapter is llvmpipe in CI/sandbox — labeled
//! software, not a GF65 perf claim.
//! Usage: cargo run --features wgpu --example
//! render_depth_atlas -- <out.png>

use std::time::Instant;

use sevyn_game_engine::block_compression::{
    decode_bc3_image, encode_bc3_image, psnr_rgba, AtlasFormat, AtlasKnobs, EncodeEffort,
};
use sevyn_game_engine::depth_pyramid_gpu::{DepthPyramidKnobs, GpuDepthPyramid};
use sevyn_game_engine::gpu_virtual::{PagePayload, VirtualTextureGpu};
use sevyn_game_engine::png::encode_png_rgba;
use sevyn_game_engine::virtual_texture::VirtualTextureConfig;
use sevyn_game_engine::wgpu_backend::WgpuRenderer;

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "depth_atlas.png".to_string());
    let (w, h) = (256u32, 144u32);
    // Synthetic depth: far background, near wall block,
    // mid ramp. 0 near, 1 far.
    let mut depth = vec![0.95f32; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            if (64..160).contains(&x) && (36..108).contains(&y) {
                depth[i] = 0.2;
            } else if x >= 192 {
                depth[i] = 0.2 + 0.7 * (x - 192) as f32 / 64.0;
            }
        }
    }
    // Gradient+alpha page for BC3.
    let page = 128u32;
    let mut rgba = vec![0u8; (page * page * 4) as usize];
    for y in 0..page {
        for x in 0..page {
            let i = ((y * page + x) * 4) as usize;
            rgba[i] = (x * 255 / page) as u8;
            rgba[i + 1] = (y * 255 / page) as u8;
            rgba[i + 2] = ((x + y) * 255 / (2 * page)) as u8;
            rgba[i + 3] = 255;
        }
    }
    for effort in [
        EncodeEffort::Fast,
        EncodeEffort::Balanced,
        EncodeEffort::Quality,
    ] {
        let t = Instant::now();
        let encoded = encode_bc3_image(&rgba, page, page, effort).expect("bc3 encode");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let decoded = decode_bc3_image(&encoded, page, page).expect("bc3 decode");
        println!(
            "bc3 {:?}: {} bytes (rgba {}), psnr {:.2} dB, encode {:.2} ms",
            effort,
            encoded.len(),
            rgba.len(),
            psnr_rgba(&rgba, &decoded),
            ms
        );
    }
    let bc3 = encode_bc3_image(&rgba, page, page, EncodeEffort::Balanced).unwrap();
    let bc3_decoded = decode_bc3_image(&bc3, page, page).unwrap();

    let mut mip_panels: Vec<(u32, u32, Vec<f32>)> = Vec::new();
    match WgpuRenderer::new() {
        Ok(renderer) => {
            println!(
                "adapter: {:?} {} software={}",
                renderer.info.backend, renderer.info.name, renderer.info.software
            );
            let device = renderer.device();
            let queue = renderer.queue();
            // Upload depth as R32Float and generate pyramid.
            let src = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("example-depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(depth.as_ptr() as *const u8, depth.len() * 4) };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &src,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            let src_view = src.create_view(&Default::default());
            let mut pyramid = GpuDepthPyramid::new(device, w, h, DepthPyramidKnobs::for_tier(1));
            let t = Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            pyramid.encode_from_float(device, &mut encoder, &src_view, w, h);
            queue.submit([encoder.finish()]);
            let _ = device.poll(wgpu::Maintain::Wait);
            println!(
                "gpu pyramid: {}x{} {} levels, {} dispatches, {} texels, source={}, encode+wait {:.2} ms",
                pyramid.width,
                pyramid.height,
                pyramid.levels,
                pyramid.dispatches,
                pyramid.texels_processed,
                pyramid.last_source_label,
                t.elapsed().as_secs_f64() * 1e3
            );
            for level in [1u32, 2, 3, 4] {
                if level < pyramid.levels {
                    mip_panels.push(pyramid.readback_level(device, queue, level).unwrap());
                }
            }
            // Adaptive atlas upload (BC3 transcode if supported).
            let config = VirtualTextureConfig {
                page_size: 128,
                border: 4,
                atlas_slots: 64,
                requests_per_frame: 32,
                mip_bias: 0.0,
            };
            let mut atlas =
                VirtualTextureGpu::new_adaptive(device, config, AtlasKnobs::for_tier(1), false);
            println!(
                "atlas format: {} ({})",
                atlas.atlas_format.label(),
                atlas.format_reason
            );
            let inner = config.inner_page_size();
            let inner_rgba = vec![200u8, 120, 40, 255].repeat((inner * inner) as usize);
            atlas
                .upload_page(queue, 0, &PagePayload::RawRgba(inner_rgba))
                .expect("atlas upload");
            println!(
                "atlas uploads={} transcoded={} bytes={} saved_vs_rgba={}",
                atlas.uploads,
                atlas.transcoded_uploads,
                atlas.upload_bytes,
                atlas.compression_saved_bytes
            );
            let _ = AtlasFormat::Bc3;
        }
        Err(e) => println!("no GPU adapter ({e}); CPU panels only, labeled as such"),
    }

    // Compose PNG: depth (256x144) | mips stacked | bc3 page.
    let (cw, ch) = (640usize, 288usize);
    let mut canvas = vec![16u8; cw * ch * 4];
    for px in canvas.chunks_exact_mut(4) {
        px[3] = 255;
    }
    let mut blit_depth = |ox: usize, oy: usize, dw: usize, dh: usize, data: &[f32]| {
        for y in 0..dh {
            for x in 0..dw {
                let d = data[y * dw + x].clamp(0.0, 1.0);
                let v = (255.0 * (1.0 - d)) as u8;
                let i = ((oy + y) * cw + ox + x) * 4;
                canvas[i] = v;
                canvas[i + 1] = (v as u16 * 3 / 4) as u8;
                canvas[i + 2] = 255 - v;
                canvas[i + 3] = 255;
            }
        }
    };
    blit_depth(0, 0, w as usize, h as usize, &depth);
    let mut oy = 0usize;
    for (mw, mh, data) in &mip_panels {
        blit_depth(264, oy, *mw as usize, *mh as usize, data);
        oy += *mh as usize + 4;
    }
    for y in 0..page as usize {
        for x in 0..page as usize {
            let src = (y * page as usize + x) * 4;
            let dst = (y * cw + 512 + x) * 4;
            canvas[dst..dst + 4].copy_from_slice(&bc3_decoded[src..src + 4]);
        }
    }
    let png = encode_png_rgba(cw as u32, ch as u32, &canvas).expect("png encode");
    std::fs::write(&out, png).expect("write png");
    println!("wrote {out}");
}
