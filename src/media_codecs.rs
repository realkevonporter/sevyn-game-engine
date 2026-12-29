//! Wave B production integration (2026-12-29): ported from
//! realkevonporter/sevyn-codecs 9f7147c803 (AV1/Opus container layer; encode/decode via open libraries, no patent-pool path). Standalone crate remains the
//! reference; this is the engine call path.
//
//! Sevyn Codecs — first real increment: the AV1 + Opus path tooling.
//!
//! What this is:
//! - Encoder/decoder capability probing of the system media stack (ffmpeg
//!   with libaom / SVT-AV1 / rav1e / dav1d / libopus where present) — the
//!   decode-cost/capability table the adaptive runtime needs, measured on
//!   the actual machine instead of assumed.
//! - Game-cutscene encode presets (fast seek, short GOP) as typed config
//!   that renders to encoder arguments — the Bink replacement path.
//! - Pure-Rust parsers for the container layers we must own: Ogg pages +
//!   OpusHead/OpusTags, and IVF (AV1 raw stream) headers/frames. These
//!   verify what the encoders actually produced.
//! - Round-trip verification: encode a known signal, decode it, measure
//!   error. Honest numbers, on this machine, in CI.
//!
//! What this is NOT: a from-scratch AV1 or Opus codec. Writing a competitive
//! AV1 encoder is person-decades; the open libraries (libaom BSD, SVT-AV1
//! BSD+patent grant, rav1e BSD, dav1d BSD, libopus BSD) are genuinely open
//! and adopting them satisfies the principle (docs/SPEC.md rule 3). This
//! crate is the Sevyn-owned layer around them: presets, probing, parsing,
//! verification. No H.264/HEVC/AAC patent-pool path is load-bearing here;
//! residual AV1 patent-claim risk is stated in the README, not hidden.

pub mod streaming {
    // Round 2: streaming/container layer — incremental demuxing, seek
    // indexes, Opus packet inspection, and adaptive-bitrate ladder/manifest
    // generation for cutscene streaming.
    //
    // Round 1 parsed whole files. Streaming playback (and network delivery)
    // needs the opposite shape: feed arbitrary byte chunks, get complete
    // packets out, never require the whole file. Both demuxers here are
    // push-based state machines with bounded buffering (one incomplete
    // page/frame), verified by feeding them one byte at a time in tests.

    use super::{parse_ogg_pages, OggPage};

    // ------------------------------------------------------------ Ogg writer
    fn ogg_crc(data: &[u8]) -> u32 {
        let mut crc: u32 = 0;
        for &byte in data {
            crc ^= (byte as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }

    /// Serialize one Ogg page (payload <= 255*255 bytes, single packet segment
    /// run). Round-trips through round-1 `parse_ogg_pages` including CRC.
    pub fn write_ogg_page(
        serial: u32,
        sequence: u32,
        granule_position: u64,
        header_type: u8,
        payload: &[u8],
    ) -> Result<Vec<u8>, String> {
        if payload.len() > 255 * 255 {
            return Err("ogg: payload too large for one page".into());
        }
        let mut segments = Vec::new();
        let mut remaining = payload.len();
        loop {
            let take = remaining.min(255);
            segments.push(take as u8);
            remaining -= take;
            if take < 255 {
                break;
            }
        }
        let mut page = Vec::with_capacity(27 + segments.len() + payload.len());
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(header_type);
        page.extend_from_slice(&granule_position.to_le_bytes());
        page.extend_from_slice(&serial.to_le_bytes());
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        page.push(segments.len() as u8);
        page.extend_from_slice(&segments);
        page.extend_from_slice(payload);
        let crc = ogg_crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        Ok(page)
    }

    // ------------------------------------------------------------ incremental demux
    /// Push-based Ogg demuxer: feed chunks, receive complete pages.
    #[derive(Default)]
    pub struct OggDemuxer {
        buffer: Vec<u8>,
        pub pages_emitted: usize,
        pub bytes_fed: usize,
    }

    impl OggDemuxer {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn buffered_bytes(&self) -> usize {
            self.buffer.len()
        }
        pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<OggPage>, String> {
            self.bytes_fed += chunk.len();
            self.buffer.extend_from_slice(chunk);
            let mut out = Vec::new();
            loop {
                if self.buffer.len() < 27 {
                    break;
                }
                if &self.buffer[0..4] != b"OggS" {
                    return Err("ogg demux: lost sync (bad capture pattern)".into());
                }
                let segment_count = self.buffer[26] as usize;
                if self.buffer.len() < 27 + segment_count {
                    break;
                }
                let payload_len: usize = self.buffer[27..27 + segment_count]
                    .iter()
                    .map(|&s| s as usize)
                    .sum();
                let page_len = 27 + segment_count + payload_len;
                if self.buffer.len() < page_len {
                    break;
                }
                let page_bytes: Vec<u8> = self.buffer.drain(..page_len).collect();
                let mut pages = parse_ogg_pages(&page_bytes)?;
                out.append(&mut pages);
                self.pages_emitted += 1;
            }
            Ok(out)
        }
        /// End of stream: anything buffered is a truncated page.
        pub fn finish(&self) -> Result<(), String> {
            if self.buffer.is_empty() {
                Ok(())
            } else {
                Err(format!(
                    "ogg demux: {} truncated bytes at end of stream",
                    self.buffer.len()
                ))
            }
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct IvfFrame {
        pub timestamp: u64,
        pub data: Vec<u8>,
    }

    /// Push-based IVF demuxer (32-byte header, then size+timestamp frames).
    #[derive(Default)]
    pub struct IvfDemuxer {
        buffer: Vec<u8>,
        header_consumed: bool,
        pub frames_emitted: usize,
    }

    impl IvfDemuxer {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn feed(&mut self, chunk: &[u8]) -> Result<Vec<IvfFrame>, String> {
            self.buffer.extend_from_slice(chunk);
            if !self.header_consumed {
                if self.buffer.len() < 32 {
                    return Ok(Vec::new());
                }
                if &self.buffer[0..4] != b"DKIF" {
                    return Err("ivf demux: bad DKIF signature".into());
                }
                self.buffer.drain(..32);
                self.header_consumed = true;
            }
            let mut out = Vec::new();
            loop {
                if self.buffer.len() < 12 {
                    break;
                }
                let size = u32::from_le_bytes(self.buffer[0..4].try_into().unwrap()) as usize;
                if size > 64 * 1024 * 1024 {
                    return Err(format!("ivf demux: implausible frame size {size}"));
                }
                if self.buffer.len() < 12 + size {
                    break;
                }
                let timestamp = u64::from_le_bytes(self.buffer[4..12].try_into().unwrap());
                let data = self.buffer[12..12 + size].to_vec();
                self.buffer.drain(..12 + size);
                self.frames_emitted += 1;
                out.push(IvfFrame { timestamp, data });
            }
            Ok(out)
        }
        pub fn finish(&self) -> Result<(), String> {
            if self.buffer.is_empty() && self.header_consumed {
                Ok(())
            } else {
                Err("ivf demux: truncated stream".into())
            }
        }
    }

    /// Serialize an IVF stream (header + frames); used for cutscene packaging
    /// and as the demuxer test fixture.
    pub fn write_ivf(width: u16, height: u16, frame_rate: u32, frames: &[IvfFrame]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes()); // version
        out.extend_from_slice(&32u16.to_le_bytes()); // header length
        out.extend_from_slice(b"AV01");
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&frame_rate.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // time scale
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // unused
        for frame in frames {
            out.extend_from_slice(&(frame.data.len() as u32).to_le_bytes());
            out.extend_from_slice(&frame.timestamp.to_le_bytes());
            out.extend_from_slice(&frame.data);
        }
        out
    }

    /// Seek index over an IVF byte stream: (timestamp, byte offset, size) per
    /// frame, built in one pass; seek = binary search for nearest frame at or
    /// before a timestamp.
    #[derive(Clone, Debug, Default)]
    pub struct IvfIndex {
        pub entries: Vec<(u64, usize, usize)>,
    }

    impl IvfIndex {
        pub fn build(data: &[u8]) -> Result<Self, String> {
            if data.len() < 32 || &data[0..4] != b"DKIF" {
                return Err("ivf index: bad header".into());
            }
            let mut entries = Vec::new();
            let mut pos = 32usize;
            while pos + 12 <= data.len() {
                let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                let timestamp = u64::from_le_bytes(data[pos + 4..pos + 12].try_into().unwrap());
                if pos + 12 + size > data.len() {
                    return Err("ivf index: truncated frame".into());
                }
                entries.push((timestamp, pos, size));
                pos += 12 + size;
            }
            Ok(IvfIndex { entries })
        }
        pub fn seek(&self, timestamp: u64) -> Option<(u64, usize, usize)> {
            let idx = self.entries.partition_point(|e| e.0 <= timestamp);
            if idx == 0 {
                self.entries.first().copied()
            } else {
                Some(self.entries[idx - 1])
            }
        }
        pub fn duration_frames(&self) -> u64 {
            self.entries.last().map(|e| e.0 + 1).unwrap_or(0)
        }
    }

    // ------------------------------------------------------------ Opus packets
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum OpusMode {
        Silk,
        Hybrid,
        Celt,
    }

    #[derive(Clone, Copy, Debug)]
    pub struct OpusToc {
        pub mode: OpusMode,
        pub bandwidth_khz: u32,
        pub stereo: bool,
        pub frame_duration_ms: f32,
        pub frame_count_code: u8,
    }

    /// Parse the Opus TOC byte (RFC 6716 §3.1): config selects mode/bandwidth/
    /// frame duration. This is what a streaming layer needs to schedule audio
    /// without decoding it.
    pub fn parse_opus_toc(packet: &[u8]) -> Result<OpusToc, String> {
        let toc = *packet.first().ok_or("opus: empty packet")?;
        let config = toc >> 3;
        let stereo = toc & 0x04 != 0;
        let frame_count_code = toc & 0x03;
        // (mode, bandwidth kHz, frame ms) per config 0..31.
        let (mode, bandwidth_khz, frame_duration_ms) = match config {
            0..=3 => (OpusMode::Silk, 8, [10.0, 20.0, 40.0, 60.0][config as usize]),
            4..=7 => (
                OpusMode::Silk,
                12,
                [10.0, 20.0, 40.0, 60.0][(config - 4) as usize],
            ),
            8..=11 => (
                OpusMode::Silk,
                16,
                [10.0, 20.0, 40.0, 60.0][(config - 8) as usize],
            ),
            12..=13 => (OpusMode::Hybrid, 24, [10.0, 20.0][(config - 12) as usize]),
            14..=15 => (OpusMode::Hybrid, 48, [10.0, 20.0][(config - 14) as usize]),
            16..=19 => (
                OpusMode::Celt,
                8,
                [2.5, 5.0, 10.0, 20.0][(config - 16) as usize],
            ),
            20..=23 => (
                OpusMode::Celt,
                16,
                [2.5, 5.0, 10.0, 20.0][(config - 20) as usize],
            ),
            24..=27 => (
                OpusMode::Celt,
                24,
                [2.5, 5.0, 10.0, 20.0][(config - 24) as usize],
            ),
            _ => (
                OpusMode::Celt,
                48,
                [2.5, 5.0, 10.0, 20.0][(config - 28) as usize],
            ),
        };
        Ok(OpusToc {
            mode,
            bandwidth_khz,
            stereo,
            frame_duration_ms,
            frame_count_code,
        })
    }

    // ------------------------------------------------------------ ABR ladder
    #[derive(Clone, Debug, PartialEq)]
    pub struct LadderRung {
        pub width: u32,
        pub height: u32,
        pub video_kbps: u32,
        pub audio_kbps: u32,
    }

    /// Adaptive ladder for a source resolution: rungs at 100/66/50/33% scale
    /// with bitrate from a bits-per-pixel model (AV1 ~0.08 bpp at 30fps for
    /// cutscene content), floored so low rungs stay watchable.
    pub fn abr_ladder(source_w: u32, source_h: u32, fps: u32) -> Vec<LadderRung> {
        let mut rungs = Vec::new();
        for &(scale_num, scale_den) in &[(1u32, 1u32), (2, 3), (1, 2), (1, 3)] {
            let w = (source_w * scale_num / scale_den).max(160) & !1;
            let h = (source_h * scale_num / scale_den).max(90) & !1;
            if rungs.last().is_some_and(|r: &LadderRung| r.width == w) {
                continue;
            }
            let kbps = ((w as f64 * h as f64 * fps as f64 * 0.08) / 1000.0).round() as u32;
            rungs.push(LadderRung {
                width: w,
                height: h,
                video_kbps: kbps.max(200),
                audio_kbps: if scale_num == scale_den { 128 } else { 64 },
            });
        }
        rungs
    }

    /// Pick the highest rung a measured throughput sustains with 25% headroom.
    pub fn pick_rung(ladder: &[LadderRung], throughput_kbps: u32) -> Option<usize> {
        let budget = throughput_kbps as f64 * 0.75;
        ladder
            .iter()
            .position(|r| (r.video_kbps + r.audio_kbps) as f64 <= budget)
            .or(if ladder.is_empty() {
                None
            } else {
                Some(ladder.len() - 1)
            })
    }

    /// HLS-style master manifest text for the ladder (segment files are
    /// `<name>_<height>p_<segment>.ivf` / `.opus` in our container layout).
    pub fn master_manifest(
        name: &str,
        ladder: &[LadderRung],
        segment_seconds: u32,
        segments: u32,
    ) -> String {
        let mut s = String::from("#EXTM3U\n#EXT-X-VERSION:6\n");
        for rung in ladder {
            s.push_str(&format!(
            "#EXT-X-STREAM-INF:BANDWIDTH={},RESOLUTION={}x{},CODECS=\"av01.0.08M.08,opus\"\n{}_{}p.m3u8\n",
            (rung.video_kbps + rung.audio_kbps) * 1000,
            rung.width,
            rung.height,
            name,
            rung.height
        ));
        }
        s.push_str(&format!("#EXT-X-TARGETDURATION:{segment_seconds}\n"));
        for i in 0..segments {
            s.push_str(&format!(
                "#EXTINF:{segment_seconds}.0,\n{name}_seg{i:04}.ivf\n"
            ));
        }
        s.push_str("#EXT-X-ENDLIST\n");
        s
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn ogg_writer_roundtrips_and_demuxes_byte_by_byte() {
            let mut stream = Vec::new();
            for seq in 0..5u32 {
                let payload = vec![seq as u8; 100 + seq as usize * 60]; // crosses 255 segment
                stream.extend(
                    write_ogg_page(
                        42,
                        seq,
                        seq as u64 * 960,
                        if seq == 0 { 2 } else { 0 },
                        &payload,
                    )
                    .unwrap(),
                );
            }
            let whole = parse_ogg_pages(&stream).unwrap();
            assert_eq!(whole.len(), 5);
            let mut demux = OggDemuxer::new();
            let mut pages = Vec::new();
            for byte in &stream {
                pages.extend(demux.feed(&[*byte]).unwrap());
                assert!(demux.buffered_bytes() < 600, "buffer must stay bounded");
            }
            demux.finish().unwrap();
            assert_eq!(pages, whole);
            // Truncation is an error, not silent loss.
            let mut demux2 = OggDemuxer::new();
            demux2.feed(&stream[..stream.len() - 3]).unwrap();
            assert!(demux2.finish().is_err());
        }

        #[test]
        fn ivf_demux_index_and_seek() {
            let frames: Vec<IvfFrame> = (0..30u64)
                .map(|i| IvfFrame {
                    timestamp: i,
                    data: vec![i as u8; 50 + i as usize],
                })
                .collect();
            let stream = write_ivf(1920, 1080, 30, &frames);
            let mut demux = IvfDemuxer::new();
            let mut out = Vec::new();
            for chunk in stream.chunks(7) {
                out.extend(demux.feed(chunk).unwrap());
            }
            demux.finish().unwrap();
            assert_eq!(out, frames);
            let index = IvfIndex::build(&stream).unwrap();
            assert_eq!(index.entries.len(), 30);
            assert_eq!(index.duration_frames(), 30);
            let (ts, offset, _) = index.seek(17).unwrap();
            assert_eq!(ts, 17);
            assert_eq!(&stream[offset + 12], &17u8);
            assert_eq!(index.seek(10_000).unwrap().0, 29);
        }

        #[test]
        fn opus_toc_parsing() {
            // Config 31 (CELT fullband 20ms), stereo, code 0: toc = 31<<3|4 = 252.
            let toc = parse_opus_toc(&[252, 0, 0]).unwrap();
            assert_eq!(toc.mode, OpusMode::Celt);
            assert_eq!(toc.bandwidth_khz, 48);
            assert_eq!(toc.frame_duration_ms, 20.0);
            assert!(toc.stereo);
            // Config 1 (SILK narrowband 20ms) mono: toc = 8.
            let toc = parse_opus_toc(&[8]).unwrap();
            assert_eq!(toc.mode, OpusMode::Silk);
            assert_eq!(toc.bandwidth_khz, 8);
            assert!(!toc.stereo);
            assert!(parse_opus_toc(&[]).is_err());
        }

        #[test]
        fn abr_ladder_and_manifest() {
            let ladder = abr_ladder(1920, 1080, 30);
            eprintln!("ladder: {ladder:?}");
            assert_eq!(ladder.len(), 4);
            assert_eq!((ladder[0].width, ladder[0].height), (1920, 1080));
            // 1920*1080*30*0.08/1000 = 4977 kbps.
            assert!((ladder[0].video_kbps as i32 - 4977).abs() < 5);
            assert!(ladder.windows(2).all(|w| w[0].video_kbps > w[1].video_kbps));
            assert_eq!(pick_rung(&ladder, 20_000), Some(0));
            assert_eq!(pick_rung(&ladder, 1_000), Some(3));
            let manifest = master_manifest("intro", &ladder, 4, 3);
            assert!(manifest.contains("av01"));
            assert!(manifest.contains("intro_seg0002.ivf"));
            assert!(manifest.contains("intro_1080p.m3u8"));
            assert!(manifest.ends_with("#EXT-X-ENDLIST\n"));
        }
    }
}

use std::path::{Path, PathBuf};
use std::process::Command;

// ------------------------------------------------------------- Ogg / Opus

#[derive(Clone, Debug, PartialEq)]
pub struct OggPage {
    pub version: u8,
    pub header_type: u8,
    pub granule_position: u64,
    pub serial: u32,
    pub sequence: u32,
    pub payload: Vec<u8>,
}

/// Parse all Ogg pages in a byte stream. Verifies the capture pattern;
/// CRC verification is included (Ogg CRC-32, poly 0x04c11db7, no reflection).
pub fn parse_ogg_pages(data: &[u8]) -> Result<Vec<OggPage>, String> {
    fn ogg_crc(data: &[u8]) -> u32 {
        let mut crc: u32 = 0;
        for &byte in data {
            crc ^= (byte as u32) << 24;
            for _ in 0..8 {
                crc = if crc & 0x8000_0000 != 0 {
                    (crc << 1) ^ 0x04c1_1db7
                } else {
                    crc << 1
                };
            }
        }
        crc
    }
    let mut pages = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if data.len() - pos < 27 {
            return Err(format!("ogg: truncated page header at {pos}"));
        }
        if &data[pos..pos + 4] != b"OggS" {
            return Err(format!("ogg: bad capture pattern at {pos}"));
        }
        let version = data[pos + 4];
        let header_type = data[pos + 5];
        let granule = u64::from_le_bytes(data[pos + 6..pos + 14].try_into().unwrap());
        let serial = u32::from_le_bytes(data[pos + 14..pos + 18].try_into().unwrap());
        let sequence = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().unwrap());
        let stored_crc = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().unwrap());
        let segment_count = data[pos + 26] as usize;
        if data.len() - pos < 27 + segment_count {
            return Err("ogg: truncated segment table".into());
        }
        let segments = &data[pos + 27..pos + 27 + segment_count];
        let payload_len: usize = segments.iter().map(|&s| s as usize).sum();
        let page_len = 27 + segment_count + payload_len;
        if pos + page_len > data.len() {
            return Err("ogg: truncated page payload".into());
        }
        // Verify CRC with the CRC field zeroed.
        let mut page_bytes = data[pos..pos + page_len].to_vec();
        page_bytes[22..26].copy_from_slice(&[0, 0, 0, 0]);
        if ogg_crc(&page_bytes) != stored_crc {
            return Err(format!("ogg: CRC mismatch on page {sequence}"));
        }
        pages.push(OggPage {
            version,
            header_type,
            granule_position: granule,
            serial,
            sequence,
            payload: data[pos + 27 + segment_count..pos + page_len].to_vec(),
        });
        pos += page_len;
    }
    Ok(pages)
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpusHead {
    pub version: u8,
    pub channels: u8,
    pub pre_skip: u16,
    pub input_sample_rate: u32,
    pub output_gain_db: f32,
}

pub fn parse_opus_head(payload: &[u8]) -> Result<OpusHead, String> {
    if payload.len() < 19 || &payload[..8] != b"OpusHead" {
        return Err("opus: missing OpusHead".into());
    }
    Ok(OpusHead {
        version: payload[8],
        channels: payload[9],
        pre_skip: u16::from_le_bytes(payload[10..12].try_into().unwrap()),
        input_sample_rate: u32::from_le_bytes(payload[12..16].try_into().unwrap()),
        output_gain_db: i16::from_le_bytes(payload[16..18].try_into().unwrap()) as f32 / 256.0,
    })
}

pub fn parse_opus_tags(payload: &[u8]) -> Result<(String, Vec<String>), String> {
    if payload.len() < 16 || &payload[..8] != b"OpusTags" {
        return Err("opus: missing OpusTags".into());
    }
    let mut pos = 8usize;
    let read_str = |pos: &mut usize| -> Result<String, String> {
        if *pos + 4 > payload.len() {
            return Err("opus-tags: truncated".into());
        }
        let len = u32::from_le_bytes(payload[*pos..*pos + 4].try_into().unwrap()) as usize;
        *pos += 4;
        if *pos + len > payload.len() {
            return Err("opus-tags: truncated string".into());
        }
        let s = String::from_utf8_lossy(&payload[*pos..*pos + len]).to_string();
        *pos += len;
        Ok(s)
    };
    let vendor = read_str(&mut pos)?;
    if pos + 4 > payload.len() {
        return Err("opus-tags: truncated comment count".into());
    }
    let count = u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;
    let mut comments = Vec::new();
    for _ in 0..count {
        comments.push(read_str(&mut pos)?);
    }
    Ok((vendor, comments))
}

/// Duration of an Ogg Opus stream in seconds, from the final granule
/// position (48 kHz units) minus pre-skip.
pub fn opus_duration_seconds(data: &[u8]) -> Result<f64, String> {
    let pages = parse_ogg_pages(data)?;
    let head = parse_opus_head(&pages.first().ok_or("ogg: no pages")?.payload)?;
    let last_granule = pages
        .iter()
        .rev()
        .find(|p| p.granule_position != u64::MAX)
        .map(|p| p.granule_position)
        .ok_or("ogg: no granule position")?;
    Ok((last_granule.saturating_sub(head.pre_skip as u64)) as f64 / 48_000.0)
}

// --------------------------------------------------------------------- IVF

#[derive(Clone, Debug, PartialEq)]
pub struct IvfHeader {
    pub fourcc: String,
    pub width: u16,
    pub height: u16,
    pub frame_rate: u32,
    pub time_scale: u32,
    pub frame_count: u32,
}

/// Parse an IVF header (AV1 streams use fourcc "AV01").
pub fn parse_ivf_header(data: &[u8]) -> Result<IvfHeader, String> {
    if data.len() < 32 || &data[..4] != b"DKIF" {
        return Err("ivf: bad signature".into());
    }
    let header_len = u16::from_le_bytes(data[6..8].try_into().unwrap()) as usize;
    if header_len < 32 {
        return Err("ivf: header too short".into());
    }
    Ok(IvfHeader {
        fourcc: String::from_utf8_lossy(&data[8..12]).to_string(),
        width: u16::from_le_bytes(data[12..14].try_into().unwrap()),
        height: u16::from_le_bytes(data[14..16].try_into().unwrap()),
        frame_rate: u32::from_le_bytes(data[16..20].try_into().unwrap()),
        time_scale: u32::from_le_bytes(data[20..24].try_into().unwrap()),
        frame_count: u32::from_le_bytes(data[24..28].try_into().unwrap()),
    })
}

/// Count IVF frames by walking frame records (validates lengths).
pub fn count_ivf_frames(data: &[u8]) -> Result<usize, String> {
    let _ = parse_ivf_header(data)?;
    let mut pos = 32usize;
    let mut frames = 0;
    while pos < data.len() {
        if pos + 12 > data.len() {
            return Err("ivf: truncated frame header".into());
        }
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 12;
        if pos + size > data.len() {
            return Err("ivf: truncated frame data".into());
        }
        pos += size;
        frames += 1;
    }
    Ok(frames)
}

// ------------------------------------------------------------------ presets

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Av1Encoder {
    LibAom,
    SvtAv1,
    Rav1e,
}

impl Av1Encoder {
    pub fn ffmpeg_name(self) -> &'static str {
        match self {
            Av1Encoder::LibAom => "libaom-av1",
            Av1Encoder::SvtAv1 => "libsvtav1",
            Av1Encoder::Rav1e => "librav1e",
        }
    }
}

/// Game-cutscene preset: the Bink replacement. Short GOP for fast seek,
/// quality-targeted rate control, tile threading for encode speed.
#[derive(Clone, Debug)]
pub struct CutscenePreset {
    pub encoder: Av1Encoder,
    pub crf: u8,         // 0..63, lower = better
    pub gop_frames: u32, // keyframe interval; short = fast seek
    pub cpu_used: u8,    // encoder speed/quality tradeoff
    pub audio_bitrate_kbps: u32,
}

impl Default for CutscenePreset {
    fn default() -> Self {
        CutscenePreset {
            encoder: Av1Encoder::SvtAv1,
            crf: 30,
            gop_frames: 48, // 2s at 24fps — seek lands fast
            cpu_used: 6,
            audio_bitrate_kbps: 128,
        }
    }
}

impl CutscenePreset {
    /// ffmpeg arguments for the video stream.
    pub fn video_args(&self) -> Vec<String> {
        let mut args = vec![
            "-c:v".into(),
            self.encoder.ffmpeg_name().into(),
            "-crf".into(),
            self.crf.to_string(),
            "-g".into(),
            self.gop_frames.to_string(),
        ];
        match self.encoder {
            Av1Encoder::LibAom => {
                args.push("-b:v".into());
                args.push("0".into()); // constant-quality mode
                args.push("-cpu-used".into());
                args.push(self.cpu_used.to_string());
            }
            Av1Encoder::SvtAv1 => {
                args.push("-preset".into());
                args.push(self.cpu_used.to_string());
            }
            Av1Encoder::Rav1e => {
                args.push("-speed".into());
                args.push(self.cpu_used.to_string());
            }
        }
        args
    }

    pub fn audio_args(&self) -> Vec<String> {
        vec![
            "-c:a".into(),
            "libopus".into(),
            "-b:a".into(),
            format!("{}k", self.audio_bitrate_kbps),
        ]
    }
}

// ------------------------------------------------------------------ probing

#[derive(Clone, Debug, Default)]
pub struct CodecCapabilities {
    pub ffmpeg_present: bool,
    pub av1_encoders: Vec<String>,
    pub av1_decoders: Vec<String>,
    pub opus_encoder: bool,
    pub opus_decoder: bool,
}

/// Probe the system ffmpeg for the royalty-free codec paths. Honest by
/// construction: reports only what the installed stack actually offers.
pub fn probe_capabilities() -> CodecCapabilities {
    let mut caps = CodecCapabilities::default();
    let Ok(out) = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()
    else {
        return caps;
    };
    caps.ffmpeg_present = out.status.success();
    if !caps.ffmpeg_present {
        return caps;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for name in ["libaom-av1", "libsvtav1", "librav1e"] {
        if text.contains(name) {
            caps.av1_encoders.push(name.to_string());
        }
    }
    caps.opus_encoder = text.contains("libopus");
    if let Ok(out) = Command::new("ffmpeg")
        .args(["-hide_banner", "-decoders"])
        .output()
    {
        let text = String::from_utf8_lossy(&out.stdout);
        for name in ["libdav1d", "libaom-av1"] {
            if text.contains(name) {
                caps.av1_decoders.push(name.to_string());
            }
        }
        caps.opus_decoder = text.contains("opus");
    }
    caps
}

fn run_ffmpeg(args: &[String]) -> Result<(), String> {
    let out = Command::new("ffmpeg")
        .args(args)
        .output()
        .map_err(|e| format!("ffmpeg spawn failed: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!(
            "ffmpeg failed: {}",
            String::from_utf8_lossy(&out.stderr)
                .lines()
                .last()
                .unwrap_or("unknown error")
        ))
    }
}

/// Encode a WAV file to Ogg Opus at the given bitrate.
pub fn encode_opus(wav: &Path, out_ogg: &Path, bitrate_kbps: u32) -> Result<(), String> {
    run_ffmpeg(&[
        "-y".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        wav.to_string_lossy().into(),
        "-c:a".into(),
        "libopus".into(),
        "-b:a".into(),
        format!("{bitrate_kbps}k"),
        out_ogg.to_string_lossy().into(),
    ])
}

/// Encode rawvideo (yuv420p) frames to an AV1 IVF stream with a preset.
pub fn encode_av1_ivf(
    raw_yuv: &Path,
    out_ivf: &Path,
    width: u32,
    height: u32,
    fps: u32,
    preset: &CutscenePreset,
) -> Result<(), String> {
    let mut args: Vec<String> = vec![
        "-y".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-f".into(),
        "rawvideo".into(),
        "-pix_fmt".into(),
        "yuv420p".into(),
        "-s".into(),
        format!("{width}x{height}"),
        "-r".into(),
        fps.to_string(),
        "-i".into(),
        raw_yuv.to_string_lossy().into(),
    ];
    args.extend(preset.video_args());
    args.push(out_ivf.to_string_lossy().into());
    run_ffmpeg(&args)
}

/// Decode any media file to raw f32 mono samples at 48 kHz (for error
/// measurement).
pub fn decode_to_f32_mono(input: &Path) -> Result<Vec<f32>, String> {
    let tmp: PathBuf =
        std::env::temp_dir().join(format!("sevyn-codecs-decode-{}.raw", std::process::id()));
    run_ffmpeg(&[
        "-y".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
        "-i".into(),
        input.to_string_lossy().into(),
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        "48000".into(),
        "-f".into(),
        "f32le".into(),
        tmp.to_string_lossy().into(),
    ])?;
    let bytes = std::fs::read(&tmp).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&tmp);
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// Write a 16-bit PCM WAV (test signal generation).
pub fn write_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<(), String> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, out).map_err(|e| e.to_string())
}

/// Signal-to-noise ratio in dB between reference and decoded signal,
/// aligned by best integer lag within ±2000 samples (codec delay).
pub fn snr_db(reference: &[f32], decoded: &[f32]) -> f64 {
    let mut best = f64::MIN;
    for lag in -2000isize..=2000 {
        let mut sig = 0.0f64;
        let mut noise = 0.0f64;
        let mut count = 0usize;
        for (i, &r) in reference.iter().enumerate() {
            let j = i as isize + lag;
            if j < 0 || j as usize >= decoded.len() {
                continue;
            }
            let d = decoded[j as usize] as f64;
            sig += (r as f64) * (r as f64);
            noise += (r as f64 - d) * (r as f64 - d);
            count += 1;
        }
        if count > reference.len() / 2 && noise > 0.0 {
            let snr = 10.0 * (sig / noise).log10();
            if snr > best {
                best = snr;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ogg_page(payload: &[u8], sequence: u32, granule: u64) -> Vec<u8> {
        // Build a valid Ogg page (single segment for small payloads).
        assert!(payload.len() < 255);
        let mut page = Vec::new();
        page.extend_from_slice(b"OggS");
        page.push(0); // version
        page.push(if sequence == 0 { 2 } else { 0 }); // BOS on first
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&0x1234u32.to_le_bytes()); // serial
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0, 0, 0, 0]); // CRC placeholder
        page.push(1); // one segment
        page.push(payload.len() as u8);
        page.extend_from_slice(payload);
        // Fill CRC using the same algorithm the parser verifies.
        let crc = {
            let mut crc: u32 = 0;
            for &byte in &page {
                crc ^= (byte as u32) << 24;
                for _ in 0..8 {
                    crc = if crc & 0x8000_0000 != 0 {
                        (crc << 1) ^ 0x04c1_1db7
                    } else {
                        crc << 1
                    };
                }
            }
            crc
        };
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }

    #[test]
    fn ogg_opus_parsers_on_synthetic_stream() {
        let mut head = b"OpusHead".to_vec();
        head.push(1); // version
        head.push(2); // channels
        head.extend_from_slice(&312u16.to_le_bytes()); // pre-skip
        head.extend_from_slice(&48_000u32.to_le_bytes());
        head.extend_from_slice(&0i16.to_le_bytes()); // gain
        head.push(0); // mapping family
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&6u32.to_le_bytes());
        tags.extend_from_slice(b"sevyn!");
        tags.extend_from_slice(&1u32.to_le_bytes());
        let comment = "ENCODER=sevyn-codecs";
        tags.extend_from_slice(&(comment.len() as u32).to_le_bytes());
        tags.extend_from_slice(comment.as_bytes());

        let mut stream = ogg_page(&head, 0, 0);
        stream.extend(ogg_page(&tags, 1, 0));
        stream.extend(ogg_page(&[0xfc, 0x01, 0x02], 2, 48_312)); // 1s audio

        let pages = parse_ogg_pages(&stream).unwrap();
        assert_eq!(pages.len(), 3);
        let h = parse_opus_head(&pages[0].payload).unwrap();
        assert_eq!(h.channels, 2);
        assert_eq!(h.pre_skip, 312);
        let (vendor, comments) = parse_opus_tags(&pages[1].payload).unwrap();
        assert_eq!(vendor, "sevyn!");
        assert_eq!(comments, vec![comment.to_string()]);
        let dur = opus_duration_seconds(&stream).unwrap();
        assert!((dur - 1.0).abs() < 0.01, "duration {dur}");

        // Corruption is caught by CRC.
        let mut bad = stream.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        assert!(parse_ogg_pages(&bad).is_err());
    }

    #[test]
    fn ivf_parser() {
        let mut data = Vec::new();
        data.extend_from_slice(b"DKIF");
        data.extend_from_slice(&0u16.to_le_bytes());
        data.extend_from_slice(&32u16.to_le_bytes());
        data.extend_from_slice(b"AV01");
        data.extend_from_slice(&320u16.to_le_bytes());
        data.extend_from_slice(&240u16.to_le_bytes());
        data.extend_from_slice(&30u32.to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&2u32.to_le_bytes());
        data.extend_from_slice(&[0; 4]);
        for frame in [&[1u8, 2, 3][..], &[4u8, 5][..]] {
            data.extend_from_slice(&(frame.len() as u32).to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(frame);
        }
        let h = parse_ivf_header(&data).unwrap();
        assert_eq!(h.fourcc, "AV01");
        assert_eq!((h.width, h.height), (320, 240));
        assert_eq!(count_ivf_frames(&data).unwrap(), 2);
        assert!(parse_ivf_header(b"NOPE").is_err());
    }

    #[test]
    fn preset_args_are_what_we_claim() {
        let p = CutscenePreset::default();
        let v = p.video_args().join(" ");
        assert!(v.contains("libsvtav1") && v.contains("-g 48"), "{v}");
        let a = p.audio_args().join(" ");
        assert!(a.contains("libopus"), "{a}");
    }

    /// Real round-trips through the system stack. Skipped (loudly) when
    /// ffmpeg or the encoders are absent — CI installs ffmpeg, so there
    /// these run for real.
    #[test]
    fn opus_round_trip_real_encoder() {
        let caps = probe_capabilities();
        if !caps.ffmpeg_present || !caps.opus_encoder {
            eprintln!("SKIP: ffmpeg/libopus not present: {caps:?}");
            return;
        }
        let dir = std::env::temp_dir().join(format!("sevyn-codecs-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("tone.wav");
        let ogg = dir.join("tone.opus");
        let samples: Vec<f32> = (0..48_000)
            .map(|i| {
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1320.0 * i as f32 / 48_000.0).sin()
            })
            .collect();
        write_wav(&wav, &samples, 48_000).unwrap();
        encode_opus(&wav, &ogg, 64).unwrap();
        let bytes = std::fs::read(&ogg).unwrap();
        let dur = opus_duration_seconds(&bytes).unwrap();
        assert!((dur - 1.0).abs() < 0.05, "opus duration {dur}");
        let decoded = decode_to_f32_mono(&ogg).unwrap();
        let snr = snr_db(&samples, &decoded);
        eprintln!(
            "Opus 64kbps round-trip SNR: {snr:.1} dB, {} bytes",
            bytes.len()
        );
        assert!(snr > 15.0, "SNR {snr} dB too low for 64kbps Opus");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn av1_round_trip_real_encoder() {
        let caps = probe_capabilities();
        if caps.av1_encoders.is_empty() {
            eprintln!("SKIP: no AV1 encoder present: {caps:?}");
            return;
        }
        let encoder = if caps.av1_encoders.iter().any(|e| e == "libsvtav1") {
            Av1Encoder::SvtAv1
        } else if caps.av1_encoders.iter().any(|e| e == "libaom-av1") {
            Av1Encoder::LibAom
        } else {
            Av1Encoder::Rav1e
        };
        let dir = std::env::temp_dir().join(format!("sevyn-codecs-av1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let raw = dir.join("frames.yuv");
        let ivf = dir.join("frames.ivf");
        // 12 frames of 64x64 yuv420p, moving gradient.
        let (w, h, frames) = (64usize, 64usize, 12usize);
        let mut data = Vec::new();
        for f in 0..frames {
            for y in 0..h {
                for x in 0..w {
                    data.push(((x + y + f * 4) % 256) as u8);
                }
            }
            data.extend(std::iter::repeat(128u8).take(w * h / 2));
        }
        std::fs::write(&raw, &data).unwrap();
        let preset = CutscenePreset {
            encoder,
            crf: 35,
            cpu_used: 10, // fastest for CI
            ..Default::default()
        };
        encode_av1_ivf(&raw, &ivf, w as u32, h as u32, 24, &preset).unwrap();
        let bytes = std::fs::read(&ivf).unwrap();
        let header = parse_ivf_header(&bytes).unwrap();
        assert_eq!(header.fourcc, "AV01");
        assert_eq!((header.width, header.height), (64, 64));
        let counted = count_ivf_frames(&bytes).unwrap();
        eprintln!(
            "AV1 via {}: {} frames, {} bytes for {} raw bytes",
            encoder.ffmpeg_name(),
            counted,
            bytes.len(),
            data.len()
        );
        assert_eq!(counted, frames);
        assert!(bytes.len() < data.len() / 4, "AV1 barely compressed");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ------------------------------------------------- engine integration
/// What the cook step records for a media asset. Validation is
/// real parsing (Ogg CRC, OpusHead, IVF frame walk) — a corrupt
/// cutscene/sound fails the cook, not the player's device.
/// Better axis vs Bink/patent-pool codecs: $0/unit, AV1 ~30%
/// smaller than HEVC at equal quality, one codec for cutscenes +
/// streaming + recording. Trailing axis: software AV1 decode cost
/// on weak hardware; no in-engine AV1/Opus decoder yet (dav1d/
/// libopus adoption is the next layer, container layer is owned).
#[derive(Clone, Debug, PartialEq)]
pub struct MediaInfo {
    pub kind: &'static str, // "opus" | "av1-ivf"
    pub duration_s: Option<f64>,
    pub width: Option<u16>,
    pub height: Option<u16>,
    pub frames: Option<usize>,
    pub channels: Option<u8>,
}

pub fn validate_media(path: &str, bytes: &[u8]) -> Result<Option<MediaInfo>, String> {
    let lower = path.to_ascii_lowercase();
    if lower.ends_with(".opus") || lower.ends_with(".ogg") {
        let pages = parse_ogg_pages(bytes)?;
        let head = parse_opus_head(&pages.first().ok_or("ogg: no pages")?.payload)?;
        Ok(Some(MediaInfo {
            kind: "opus",
            duration_s: Some(opus_duration_seconds(bytes)?),
            width: None,
            height: None,
            frames: None,
            channels: Some(head.channels),
        }))
    } else if lower.ends_with(".ivf") || lower.ends_with(".av1") {
        let header = parse_ivf_header(bytes)?;
        if header.fourcc != "AV01" {
            return Err(format!("ivf: fourcc {} is not AV01 (AV1)", header.fourcc));
        }
        let frames = count_ivf_frames(bytes)?;
        let duration = if header.frame_rate > 0 && header.time_scale > 0 {
            Some(frames as f64 * header.time_scale as f64 / header.frame_rate as f64)
        } else {
            None
        };
        Ok(Some(MediaInfo {
            kind: "av1-ivf",
            duration_s: duration,
            width: Some(header.width),
            height: Some(header.height),
            frames: Some(frames),
            channels: None,
        }))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn validate_media_rejects_garbage_and_ignores_other_assets() {
        assert!(validate_media("cutscene.ivf", b"not ivf").is_err());
        assert!(validate_media("voice.opus", b"not ogg").is_err());
        assert_eq!(validate_media("model.glb", b"glTF").unwrap(), None);
    }
}
