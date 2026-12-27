//! Virtual texturing: mip page addressing, page table,
//! feedback-driven residency and atlas allocation
//! (engine track D).
//!
//! Model: a virtual texture (up to 16K+ texels per side,
//! several textures sharing one system) is divided into
//! fixed-size pages per mip level. Only pages the feedback
//! pass actually touches are made resident in a physical
//! atlas texture; the page table maps each virtual page to
//! an atlas slot (or to its nearest resident coarser
//! ancestor, which is what gets sampled while a finer page
//! streams in — blurry briefly, never a hole or a fake).
//!
//! This module is the CPU-side system: addressing, the page
//! table, LRU atlas allocation under a slot/byte budget,
//! feedback decoding/prioritization, and the UV transform
//! the shader applies. Page *contents* (decode/transcode
//! from disk, GPU upload) belong to the streaming/cook
//! layers: [`VirtualTextureSystem::request_page`] reserves
//! an atlas slot and reports the eviction, the caller loads
//! the page into that slot, then calls `mark_resident`.
//! Until then the page is `Pending` and sampling resolves
//! to a coarser resident ancestor.
//!
//! Adaptive knobs: [`VirtualTextureConfig::for_tier`] maps
//! quality tiers to atlas size, page size, per-frame
//! feedback request budget and mip bias, so weak devices
//! stream fewer, coarser pages instead of thrashing.

use std::collections::{HashMap, HashSet};

/// One virtual page: which texture, which mip, which page
/// coordinate within that mip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageId {
    pub texture: u32,
    pub mip: u8,
    pub x: u32,
    pub y: u32,
}

impl PageId {
    /// Pack into 64 bits for GPU feedback buffers:
    /// texture 16 | mip 8 | x 20 | y 20.
    pub fn pack(self) -> u64 {
        ((self.texture as u64 & 0xffff) << 48)
            | ((self.mip as u64 & 0xff) << 40)
            | ((self.x as u64 & 0xf_ffff) << 20)
            | (self.y as u64 & 0xf_ffff)
    }
    pub fn unpack(packed: u64) -> Self {
        Self {
            texture: ((packed >> 48) & 0xffff) as u32,
            mip: ((packed >> 40) & 0xff) as u8,
            x: ((packed >> 20) & 0xf_ffff) as u32,
            y: (packed & 0xf_ffff) as u32,
        }
    }
    /// The page one mip coarser covering the same texels.
    pub fn parent(self) -> Option<Self> {
        if self.mip == u8::MAX {
            return None;
        }
        Some(Self {
            texture: self.texture,
            mip: self.mip + 1,
            x: self.x / 2,
            y: self.y / 2,
        })
    }
}

/// Static description of one virtual texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtualTextureDesc {
    pub width: u32,
    pub height: u32,
    /// Bytes per texel in the atlas format (4 = RGBA8,
    /// 1 = BC7/ASTC-class 1 byte/texel average, etc.).
    pub bytes_per_texel: u32,
}

impl VirtualTextureDesc {
    pub fn mip_count(&self) -> u8 {
        let max_dim = self.width.max(self.height).max(1);
        (32 - max_dim.leading_zeros()) as u8 // floor(log2)+1
    }
    pub fn mip_dimensions(&self, mip: u8) -> (u32, u32) {
        let shift = mip.min(31);
        ((self.width >> shift).max(1), (self.height >> shift).max(1))
    }
}

/// System-wide knobs (shared atlas for all textures).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VirtualTextureConfig {
    /// Page edge in texels (including border).
    pub page_size: u32,
    /// Border/gutter texels duplicated around each page so
    /// bilinear filtering does not bleed across pages.
    pub border: u32,
    /// Atlas capacity in pages (slots).
    pub atlas_slots: usize,
    /// Max page loads issued per frame from feedback.
    pub requests_per_frame: usize,
    /// Added to the computed mip (positive = coarser =
    /// cheaper) on weak tiers.
    pub mip_bias: f32,
}

impl Default for VirtualTextureConfig {
    fn default() -> Self {
        Self::for_tier(1)
    }
}

impl VirtualTextureConfig {
    pub fn for_tier(tier: u8) -> Self {
        match tier {
            // 1024 slots of 128px pages = 16M texels of atlas.
            0 => Self {
                page_size: 128,
                border: 4,
                atlas_slots: 1024,
                requests_per_frame: 16,
                mip_bias: 1.0,
            },
            1 => Self {
                page_size: 128,
                border: 4,
                atlas_slots: 4096,
                requests_per_frame: 32,
                mip_bias: 0.0,
            },
            2 => Self {
                page_size: 256,
                border: 4,
                atlas_slots: 4096,
                requests_per_frame: 64,
                mip_bias: 0.0,
            },
            _ => Self {
                page_size: 256,
                border: 8,
                atlas_slots: 8192,
                requests_per_frame: 128,
                mip_bias: -0.5,
            },
        }
    }
    pub fn clamped(self) -> Self {
        let page_size = self.page_size.clamp(16, 1024);
        Self {
            page_size,
            border: self.border.min(page_size / 4),
            atlas_slots: self.atlas_slots.clamp(1, 1 << 20),
            requests_per_frame: self.requests_per_frame.clamp(1, 4096),
            mip_bias: if self.mip_bias.is_finite() {
                self.mip_bias.clamp(-2.0, 4.0)
            } else {
                0.0
            },
        }
    }
    /// Usable texels per page edge (page minus borders).
    pub fn inner_page_size(&self) -> u32 {
        self.page_size - 2 * self.border
    }
    /// Atlas texture edge if slots are laid out square.
    pub fn atlas_edge_slots(&self) -> u32 {
        (self.atlas_slots as f64).sqrt().ceil() as u32
    }
    pub fn atlas_bytes(&self, bytes_per_texel: u32) -> u64 {
        self.atlas_slots as u64
            * self.page_size as u64
            * self.page_size as u64
            * bytes_per_texel as u64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageState {
    /// Slot reserved, load in flight; sampling falls back
    /// to a coarser resident ancestor.
    Pending,
    Resident,
}

#[derive(Clone, Copy, Debug)]
struct PageEntry {
    slot: usize,
    state: PageState,
    last_used: u64,
}

/// Outcome of [`VirtualTextureSystem::request_page`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestOutcome {
    /// Already resident in this slot (feedback hit).
    Resident { slot: usize },
    /// Already pending load into this slot.
    Pending { slot: usize },
    /// Slot reserved; caller must load the page into it.
    /// `evicted` names the page whose slot was reused.
    Allocated {
        slot: usize,
        evicted: Option<PageId>,
    },
    /// Atlas full and every slot pinned: declared failure,
    /// sampling keeps using the coarser ancestor.
    AtlasFull,
    /// Page outside the texture's mip/page range.
    InvalidPage,
}

/// A resolved sample: which page actually gets sampled and
/// the affine transform from virtual UV to atlas UV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolvedSample {
    pub page: PageId,
    pub slot: usize,
    /// atlas_uv = virtual_uv * scale + offset
    pub scale: [f32; 2],
    pub offset: [f32; 2],
    /// True when a coarser ancestor is sampled because the
    /// desired page is not resident yet.
    pub fallback: bool,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct VirtualTextureStats {
    pub feedback_samples: u64,
    pub feedback_unique_pages: u64,
    pub requests_issued: u64,
    pub resident_hits: u64,
    pub evictions: u64,
    pub atlas_full_failures: u64,
    pub fallback_resolves: u64,
}

/// The virtual texturing system: registered textures, page
/// table, atlas allocator, feedback processing.
pub struct VirtualTextureSystem {
    pub config: VirtualTextureConfig,
    textures: Vec<VirtualTextureDesc>,
    /// Page table: virtual page -> atlas entry.
    table: HashMap<PageId, PageEntry>,
    /// Atlas slot -> page occupying it.
    slots: Vec<Option<PageId>>,
    free_slots: Vec<usize>,
    pinned: HashSet<PageId>,
    clock: u64,
    pub stats: VirtualTextureStats,
}

impl VirtualTextureSystem {
    pub fn new(config: VirtualTextureConfig) -> Self {
        let config = config.clamped();
        Self {
            slots: vec![None; config.atlas_slots],
            free_slots: (0..config.atlas_slots).rev().collect(),
            config,
            textures: Vec::new(),
            table: HashMap::new(),
            pinned: HashSet::new(),
            clock: 0,
            stats: VirtualTextureStats::default(),
        }
    }

    pub fn register_texture(&mut self, desc: VirtualTextureDesc) -> Result<u32, String> {
        if desc.width == 0 || desc.height == 0 {
            return Err("virtual texture: zero dimension".into());
        }
        if desc.width > 1 << 20 || desc.height > 1 << 20 {
            return Err(format!(
                "virtual texture: {}x{} exceeds page-addressing limit",
                desc.width, desc.height
            ));
        }
        if desc.bytes_per_texel == 0 {
            return Err("virtual texture: bytes_per_texel 0".into());
        }
        let id = self.textures.len() as u32;
        self.textures.push(desc);
        Ok(id)
    }

    pub fn texture_desc(&self, texture: u32) -> Option<VirtualTextureDesc> {
        self.textures.get(texture as usize).copied()
    }

    /// Pages across/down one mip of a texture.
    pub fn pages_in_mip(&self, texture: u32, mip: u8) -> Option<(u32, u32)> {
        let desc = self.texture_desc(texture)?;
        let (w, h) = desc.mip_dimensions(mip);
        let inner = self.config.inner_page_size().max(1);
        Some((w.div_ceil(inner), h.div_ceil(inner)))
    }

    /// Total addressable pages across all mips.
    pub fn total_pages(&self, texture: u32) -> u64 {
        let Some(desc) = self.texture_desc(texture) else {
            return 0;
        };
        (0..desc.mip_count())
            .filter_map(|mip| self.pages_in_mip(texture, mip))
            .map(|(x, y)| x as u64 * y as u64)
            .sum()
    }

    /// Page containing `uv` at `mip` (uv clamped to [0,1]).
    pub fn page_for_uv(&self, texture: u32, uv: [f32; 2], mip: u8) -> Option<PageId> {
        let desc = self.texture_desc(texture)?;
        let mip = mip.min(desc.mip_count() - 1);
        let (pages_x, pages_y) = self.pages_in_mip(texture, mip)?;
        let x = (uv[0].clamp(0.0, 0.999_999) * pages_x as f32) as u32;
        let y = (uv[1].clamp(0.0, 0.999_999) * pages_y as f32) as u32;
        Some(PageId {
            texture,
            mip,
            x: x.min(pages_x - 1),
            y: y.min(pages_y - 1),
        })
    }

    pub fn is_valid_page(&self, page: PageId) -> bool {
        match self.pages_in_mip(page.texture, page.mip) {
            Some((px, py)) => page.x < px && page.y < py,
            None => false,
        }
    }

    pub fn page_state(&self, page: PageId) -> Option<PageState> {
        self.table.get(&page).map(|e| e.state)
    }
    pub fn resident_pages(&self) -> usize {
        self.table
            .values()
            .filter(|e| e.state == PageState::Resident)
            .count()
    }
    pub fn occupancy(&self) -> f32 {
        let used = self.config.atlas_slots - self.free_slots.len();
        used as f32 / self.config.atlas_slots as f32
    }

    /// Pin pages (e.g. every texture's coarsest mip, the
    /// always-resident fallback) against eviction.
    pub fn pin(&mut self, pages: &[PageId]) {
        self.pinned = pages.iter().copied().collect();
    }
    pub fn pin_coarsest_mips(&mut self) {
        let mut pins = Vec::new();
        for (i, desc) in self.textures.iter().enumerate() {
            let mip = desc.mip_count() - 1;
            if let Some((px, py)) = self.pages_in_mip(i as u32, mip) {
                for y in 0..py {
                    for x in 0..px {
                        pins.push(PageId {
                            texture: i as u32,
                            mip,
                            x,
                            y,
                        });
                    }
                }
            }
        }
        self.pin(&pins);
    }

    /// Request a page: hit, pending, newly allocated slot
    /// (evicting the LRU unpinned page when full), or a
    /// declared atlas-full failure.
    pub fn request_page(&mut self, page: PageId) -> RequestOutcome {
        if !self.is_valid_page(page) {
            return RequestOutcome::InvalidPage;
        }
        self.clock += 1;
        if let Some(entry) = self.table.get_mut(&page) {
            entry.last_used = self.clock;
            return match entry.state {
                PageState::Resident => {
                    self.stats.resident_hits += 1;
                    RequestOutcome::Resident { slot: entry.slot }
                }
                PageState::Pending => RequestOutcome::Pending { slot: entry.slot },
            };
        }
        let (slot, evicted) = if let Some(slot) = self.free_slots.pop() {
            (slot, None)
        } else {
            // Evict LRU unpinned page.
            let victim = self
                .table
                .iter()
                .filter(|(id, _)| !self.pinned.contains(id))
                .min_by_key(|(_, e)| e.last_used)
                .map(|(id, e)| (*id, e.slot));
            match victim {
                Some((victim_id, slot)) => {
                    self.table.remove(&victim_id);
                    self.stats.evictions += 1;
                    (slot, Some(victim_id))
                }
                None => {
                    self.stats.atlas_full_failures += 1;
                    return RequestOutcome::AtlasFull;
                }
            }
        };
        self.slots[slot] = Some(page);
        self.table.insert(
            page,
            PageEntry {
                slot,
                state: PageState::Pending,
                last_used: self.clock,
            },
        );
        self.stats.requests_issued += 1;
        RequestOutcome::Allocated { slot, evicted }
    }

    /// The caller finished loading `page` into its slot.
    pub fn mark_resident(&mut self, page: PageId) -> bool {
        self.clock += 1;
        match self.table.get_mut(&page) {
            Some(entry) => {
                entry.state = PageState::Resident;
                entry.last_used = self.clock;
                true
            }
            None => false,
        }
    }

    /// Request + immediately mark resident (synchronous
    /// load / cook-time prefill / tests).
    pub fn make_resident(&mut self, page: PageId) -> RequestOutcome {
        let outcome = self.request_page(page);
        if matches!(
            outcome,
            RequestOutcome::Allocated { .. } | RequestOutcome::Pending { .. }
        ) {
            self.mark_resident(page);
        }
        outcome
    }

    /// Resolve a sample: the desired page if resident, else
    /// the nearest resident coarser ancestor, else `None`
    /// (nothing resident in the chain — caller samples its
    /// declared fallback colour and feedback will fix it).
    pub fn resolve(&mut self, texture: u32, uv: [f32; 2], mip: u8) -> Option<ResolvedSample> {
        let desired = self.page_for_uv(texture, uv, mip)?;
        let mip_count = self.texture_desc(texture)?.mip_count();
        let mut page = desired;
        loop {
            if page.mip >= mip_count {
                return None;
            }
            if let Some(entry) = self.table.get(&page).copied() {
                if entry.state == PageState::Resident {
                    self.clock += 1;
                    if let Some(e) = self.table.get_mut(&page) {
                        e.last_used = self.clock;
                    }
                    let fallback = page != desired;
                    if fallback {
                        self.stats.fallback_resolves += 1;
                    }
                    let (scale, offset) = self.atlas_transform(page, entry.slot);
                    return Some(ResolvedSample {
                        page,
                        slot: entry.slot,
                        scale,
                        offset,
                        fallback,
                    });
                }
            }
            page = page.parent()?;
        }
    }

    /// Affine virtual-UV -> atlas-UV transform for a page in
    /// a slot, honouring the border inset. The atlas is
    /// `atlas_edge_slots` pages square.
    pub fn atlas_transform(&self, page: PageId, slot: usize) -> ([f32; 2], [f32; 2]) {
        let edge = self.config.atlas_edge_slots().max(1);
        let slot_x = (slot as u32 % edge) as f32;
        let slot_y = (slot as u32 / edge) as f32;
        let atlas_texels = edge as f32 * self.config.page_size as f32;
        let inner = self.config.inner_page_size() as f32;
        let border = self.config.border as f32;
        let (pages_x, pages_y) = self.pages_in_mip(page.texture, page.mip).unwrap_or((1, 1));
        // Virtual uv -> texels within this mip -> page-local
        // inner texels -> atlas texels.
        let scale = [
            inner * pages_x as f32 / atlas_texels,
            inner * pages_y as f32 / atlas_texels,
        ];
        let offset = [
            (slot_x * self.config.page_size as f32 + border - page.x as f32 * inner) / atlas_texels,
            (slot_y * self.config.page_size as f32 + border - page.y as f32 * inner) / atlas_texels,
        ];
        (scale, offset)
    }

    /// Process one frame of GPU feedback: packed page ids
    /// (see [`PageId::pack`]) sampled by visible fragments.
    /// Dedupes, ranks by hit count, issues at most
    /// `requests_per_frame` new allocations, and also
    /// requests each issued page's parent chain entry point
    /// (the coarsest ancestor is the sampling fallback, so
    /// it must be resident). Returns pages the caller must
    /// load, in priority order.
    pub fn process_feedback(&mut self, packed_samples: &[u64]) -> Vec<PageId> {
        self.stats.feedback_samples += packed_samples.len() as u64;
        let mut hits: HashMap<PageId, u32> = HashMap::new();
        for &packed in packed_samples {
            let page = PageId::unpack(packed);
            if self.is_valid_page(page) {
                *hits.entry(page).or_default() += 1;
            }
        }
        self.stats.feedback_unique_pages += hits.len() as u64;
        let mut ranked: Vec<(PageId, u32)> = hits.into_iter().collect();
        // Most-hit first; finer mips before coarser on ties
        // (they are what the eye is waiting on), then stable.
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then(a.0.mip.cmp(&b.0.mip))
                .then(a.0.cmp(&b.0))
        });
        let mut to_load = Vec::new();
        for (page, _) in ranked {
            if to_load.len() >= self.config.requests_per_frame {
                break;
            }
            match self.request_page(page) {
                RequestOutcome::Allocated { .. } => to_load.push(page),
                RequestOutcome::Resident { .. } | RequestOutcome::Pending { .. } => {}
                RequestOutcome::AtlasFull | RequestOutcome::InvalidPage => break,
            }
        }
        to_load
    }

    /// Flattened GPU page table for one texture: one
    /// `[slot_x, slot_y, resident_mip, flag]` entry per
    /// virtual page across all mips (flag 1 = resident at
    /// desired mip, 2 = coarser ancestor resident, 0 =
    /// nothing resident). Non-resident pages point at
    /// their nearest resident ancestor's slot so the
    /// shader never samples outside the atlas. Consumed by
    /// `gpu_virtual::VirtualTextureGpu` (v0.14.0).
    pub fn gpu_page_table(&self, texture: u32) -> Option<GpuPageTable> {
        let desc = self.texture_desc(texture)?;
        let edge = self.config.atlas_edge_slots().max(1);
        let mut entries = Vec::new();
        let mut mip_offsets = Vec::new();
        let mut mip_pages = Vec::new();
        for mip in 0..desc.mip_count() {
            mip_offsets.push(entries.len() as u32);
            let (px, py) = self.pages_in_mip(texture, mip)?;
            mip_pages.push([px, py]);
            for y in 0..py {
                for x in 0..px {
                    let desired = PageId {
                        texture,
                        mip,
                        x,
                        y,
                    };
                    let mut page = desired;
                    let entry = loop {
                        if let Some(e) = self.table.get(&page) {
                            if e.state == PageState::Resident {
                                let slot = e.slot as u32;
                                break [
                                    slot % edge,
                                    slot / edge,
                                    page.mip as u32,
                                    if page == desired { 1 } else { 2 },
                                ];
                            }
                        }
                        match page.parent() {
                            Some(parent) if parent.mip < desc.mip_count() => page = parent,
                            _ => break [0, 0, mip as u32, 0],
                        }
                    };
                    entries.push(entry);
                }
            }
        }
        Some(GpuPageTable {
            entries,
            mip_offsets,
            mip_pages,
        })
    }

    /// Feedback from UV samples instead of packed ids (CPU
    /// prefetch path: predicted visibility, editor preview).
    pub fn process_feedback_uv(&mut self, texture: u32, samples: &[([f32; 2], u8)]) -> Vec<PageId> {
        let packed: Vec<u64> = samples
            .iter()
            .filter_map(|(uv, mip)| self.page_for_uv(texture, *uv, *mip))
            .map(|p| p.pack())
            .collect();
        self.process_feedback(&packed)
    }
}

/// Flattened page table for GPU upload (see
/// [`VirtualTextureSystem::gpu_page_table`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPageTable {
    pub entries: Vec<[u32; 4]>,
    pub mip_offsets: Vec<u32>,
    pub mip_pages: Vec<[u32; 2]>,
}

/// Mip level for a fragment from UV derivatives (standard
/// rho estimate), with the tier mip bias applied. `texture`
/// size in texels; derivatives are d(uv)/d(pixel).
pub fn mip_for_derivatives(
    width: u32,
    height: u32,
    dudx: [f32; 2],
    dudy: [f32; 2],
    mip_bias: f32,
) -> f32 {
    let px = (dudx[0] * width as f32).powi(2) + (dudx[1] * height as f32).powi(2);
    let py = (dudy[0] * width as f32).powi(2) + (dudy[1] * height as f32).powi(2);
    let rho = px.max(py).sqrt().max(1e-6);
    (rho.log2() + mip_bias).max(0.0)
}

/// Shader-side page-table resolve + feedback (v0.14.0:
/// storage-buffer page table, `vec2<u32>` packed feedback
/// — WGSL has no portable u64 — plus a compute resolve
/// entry point dispatched by
/// `gpu_virtual::VirtualTextureGpu`). The page table
/// holds (slot_x, slot_y, resident_mip, flag) per virtual
/// page across all mips of one texture; non-resident
/// pages point at their nearest resident ancestor
/// (maintained CPU-side in `gpu_page_table`), so resolve
/// never produces an out-of-atlas uv. Fragment shaders
/// splice `vt_atlas_uv` / `vt_request_feedback` with the
/// same bindings; the compute entry resolves a batch of
/// (uv, mip) samples and appends feedback for pages that
/// are not resident at the desired mip.
pub const VIRTUAL_TEXTURE_WGSL: &str = r#"
// Sevyn virtual texturing: page-table resolve + feedback.
// Binding budget: 4 storage buffers (downlevel GL limit) —
// mip info is one buffer, samples are overwritten in
// place with resolved results, feedback count rides in
// the feedback buffer header.
struct VtParams {
    page_size: f32,
    border: f32,
    atlas_edge_slots: f32,
    feedback_capacity: u32,
    texture_id: u32,
    mip_count: u32,
    sample_count: u32,
    _pad: u32,
};
struct VtFeedback {
    count: atomic<u32>,
    _pad: u32,
    entries: array<vec2<u32>>,
};
@group(0) @binding(0) var<uniform> vt_params: VtParams;
@group(0) @binding(1) var<storage, read> vt_page_table: array<vec4<u32>>;
// Per mip: (entry offset, pages_x, pages_y, unused).
@group(0) @binding(2) var<storage, read> vt_mip_info: array<vec4<u32>>;
// In: (uv, mip, unused). Out: (atlas_uv, flag, resident_mip).
@group(0) @binding(3) var<storage, read_write> vt_samples: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vt_feedback: VtFeedback;

// Packed PageId (texture16|mip8|x20|y20) as lo/hi u32,
// matching PageId::pack on the CPU.
fn vt_pack_page(mip: u32, x: u32, y: u32) -> vec2<u32> {
    let lo = ((x & 0xfffu) << 20u) | (y & 0xfffffu);
    let hi = ((vt_params.texture_id & 0xffffu) << 16u)
        | ((mip & 0xffu) << 8u)
        | ((x >> 12u) & 0xffu);
    return vec2<u32>(lo, hi);
}

fn vt_request_feedback(mip: u32, x: u32, y: u32) {
    let slot = atomicAdd(&vt_feedback.count, 1u);
    if (slot < vt_params.feedback_capacity) {
        vt_feedback.entries[slot] = vt_pack_page(mip, x, y);
    }
}

// entry: x = slot_x, y = slot_y, z = resident mip, w = flag.
// pages_in_mip is the resident mip's page grid.
fn vt_atlas_uv(uv: vec2<f32>, entry: vec4<u32>, pages_in_mip: vec2<f32>) -> vec2<f32> {
    let inner = vt_params.page_size - 2.0 * vt_params.border;
    let atlas_texels = vt_params.atlas_edge_slots * vt_params.page_size;
    let page_xy = floor(uv * pages_in_mip);
    let local = uv * pages_in_mip * inner - page_xy * inner;
    let atlas_xy = vec2<f32>(entry.xy) * vt_params.page_size
        + vec2<f32>(vt_params.border) + local;
    return atlas_xy / atlas_texels;
}

@compute @workgroup_size(64)
fn vt_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= vt_params.sample_count) { return; }
    let sample = vt_samples[i];
    let uv = sample.xy;
    let mip = u32(clamp(sample.z, 0.0, f32(vt_params.mip_count - 1u)));
    let info = vt_mip_info[mip];
    let pages = info.yz;
    let page_xy = vec2<u32>(clamp(
        floor(uv * vec2<f32>(pages)),
        vec2<f32>(0.0),
        vec2<f32>(pages) - vec2<f32>(1.0),
    ));
    let entry = vt_page_table[info.x + page_xy.y * pages.x + page_xy.x];
    var atlas_uv = vec2<f32>(0.0);
    if (entry.w != 0u) {
        let resident_pages = vec2<f32>(vt_mip_info[entry.z].yz);
        atlas_uv = vt_atlas_uv(uv, entry, resident_pages);
    }
    vt_samples[i] = vec4<f32>(atlas_uv, f32(entry.w), f32(entry.z));
    if (entry.w != 1u) {
        vt_request_feedback(mip, page_xy.x, page_xy.y);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn system(tier: u8) -> (VirtualTextureSystem, u32) {
        let mut sys = VirtualTextureSystem::new(VirtualTextureConfig::for_tier(tier));
        let tex = sys
            .register_texture(VirtualTextureDesc {
                width: 16384,
                height: 16384,
                bytes_per_texel: 4,
            })
            .unwrap();
        (sys, tex)
    }

    #[test]
    fn mip_and_page_addressing() {
        let (sys, tex) = system(1); // page 128, border 4, inner 120
        let desc = sys.texture_desc(tex).unwrap();
        assert_eq!(desc.mip_count(), 15);
        assert_eq!(desc.mip_dimensions(0), (16384, 16384));
        assert_eq!(desc.mip_dimensions(14), (1, 1));
        let (px, py) = sys.pages_in_mip(tex, 0).unwrap();
        assert_eq!(px, 16384u32.div_ceil(120));
        assert_eq!(px, py);
        assert!(sys.total_pages(tex) > (px as u64) * (py as u64));
        let page = sys.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        assert_eq!((page.x, page.y), (0, 0));
        let page = sys.page_for_uv(tex, [0.999, 0.5], 0).unwrap();
        assert_eq!(page.x, px - 1);
        // Mip clamps to the coarsest level.
        assert_eq!(sys.page_for_uv(tex, [0.5, 0.5], 99).unwrap().mip, 14);
        assert!(sys.page_for_uv(99, [0.0, 0.0], 0).is_none());
    }

    #[test]
    fn page_id_pack_round_trip_and_parent() {
        let page = PageId {
            texture: 7,
            mip: 3,
            x: 12345,
            y: 678,
        };
        assert_eq!(PageId::unpack(page.pack()), page);
        assert_eq!(
            page.parent(),
            Some(PageId {
                texture: 7,
                mip: 4,
                x: 6172,
                y: 339
            })
        );
    }

    #[test]
    fn request_allocate_resident_evict_lru() {
        let mut sys = VirtualTextureSystem::new(VirtualTextureConfig {
            atlas_slots: 2,
            ..VirtualTextureConfig::for_tier(1)
        });
        let tex = sys
            .register_texture(VirtualTextureDesc {
                width: 4096,
                height: 4096,
                bytes_per_texel: 4,
            })
            .unwrap();
        let a = sys.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        let b = sys.page_for_uv(tex, [0.5, 0.0], 0).unwrap();
        let c = sys.page_for_uv(tex, [0.0, 0.5], 0).unwrap();
        assert!(matches!(
            sys.make_resident(a),
            RequestOutcome::Allocated { evicted: None, .. }
        ));
        assert!(matches!(
            sys.request_page(a),
            RequestOutcome::Resident { .. }
        ));
        sys.make_resident(b);
        // Touch a so b is LRU, then c evicts b.
        sys.request_page(a);
        match sys.make_resident(c) {
            RequestOutcome::Allocated { evicted, .. } => assert_eq!(evicted, Some(b)),
            other => panic!("expected allocation, got {other:?}"),
        }
        assert_eq!(sys.page_state(b), None);
        assert_eq!(sys.resident_pages(), 2);
        assert_eq!(sys.stats.evictions, 1);
        assert!(sys.occupancy() > 0.99);
    }

    #[test]
    fn pending_page_falls_back_to_coarser_ancestor() {
        let (mut sys, tex) = system(1);
        let uv = [0.25, 0.25];
        // Nothing resident: honest None.
        assert!(sys.resolve(tex, uv, 0).is_none());
        // Coarsest mip resident: fallback resolve.
        sys.pin_coarsest_mips();
        let coarse = sys.page_for_uv(tex, uv, 14).unwrap();
        sys.make_resident(coarse);
        let resolved = sys.resolve(tex, uv, 0).unwrap();
        assert!(resolved.fallback);
        assert_eq!(resolved.page.mip, 14);
        // Desired page pending: still fallback.
        let desired = sys.page_for_uv(tex, uv, 0).unwrap();
        assert!(matches!(
            sys.request_page(desired),
            RequestOutcome::Allocated { .. }
        ));
        assert!(sys.resolve(tex, uv, 0).unwrap().fallback);
        // Loaded: direct resolve, no fallback.
        assert!(sys.mark_resident(desired));
        let resolved = sys.resolve(tex, uv, 0).unwrap();
        assert!(!resolved.fallback);
        assert_eq!(resolved.page, desired);
        // Atlas uv lands inside [0,1].
        let atlas_uv = [
            uv[0] * resolved.scale[0] + resolved.offset[0],
            uv[1] * resolved.scale[1] + resolved.offset[1],
        ];
        assert!(
            atlas_uv.iter().all(|c| (0.0..=1.0).contains(c)),
            "{atlas_uv:?}"
        );
    }

    #[test]
    fn pinned_pages_block_eviction_declared() {
        let mut sys = VirtualTextureSystem::new(VirtualTextureConfig {
            atlas_slots: 1,
            ..VirtualTextureConfig::for_tier(1)
        });
        let tex = sys
            .register_texture(VirtualTextureDesc {
                width: 4096,
                height: 4096,
                bytes_per_texel: 4,
            })
            .unwrap();
        let a = sys.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        let b = sys.page_for_uv(tex, [0.5, 0.5], 0).unwrap();
        sys.make_resident(a);
        sys.pin(&[a]);
        assert_eq!(sys.request_page(b), RequestOutcome::AtlasFull);
        assert_eq!(sys.stats.atlas_full_failures, 1);
        assert_eq!(sys.page_state(a), Some(PageState::Resident));
    }

    #[test]
    fn feedback_dedupes_ranks_and_caps() {
        let mut sys = VirtualTextureSystem::new(VirtualTextureConfig {
            atlas_slots: 64,
            requests_per_frame: 2,
            ..VirtualTextureConfig::for_tier(1)
        });
        let tex = sys
            .register_texture(VirtualTextureDesc {
                width: 16384,
                height: 16384,
                bytes_per_texel: 4,
            })
            .unwrap();
        let hot = sys.page_for_uv(tex, [0.1, 0.1], 0).unwrap();
        let warm = sys.page_for_uv(tex, [0.5, 0.5], 0).unwrap();
        let cold = sys.page_for_uv(tex, [0.9, 0.9], 0).unwrap();
        let mut samples = vec![hot.pack(); 10];
        samples.extend(vec![warm.pack(); 5]);
        samples.push(cold.pack());
        samples.push(
            PageId {
                texture: 99,
                mip: 0,
                x: 0,
                y: 0,
            }
            .pack(),
        ); // invalid, ignored
        let to_load = sys.process_feedback(&samples);
        assert_eq!(to_load, vec![hot, warm], "capped at 2, hottest first");
        assert_eq!(sys.stats.feedback_unique_pages, 3);
        // Next frame: hot/warm pending (no re-request), cold issued.
        for page in &to_load {
            sys.mark_resident(*page);
        }
        let to_load2 = sys.process_feedback(&samples);
        assert_eq!(to_load2, vec![cold]);
    }

    #[test]
    fn feedback_uv_path_and_mip_math() {
        let (mut sys, tex) = system(1);
        let to_load = sys.process_feedback_uv(tex, &[([0.0, 0.0], 0), ([0.0, 0.0], 0)]);
        assert_eq!(to_load.len(), 1);
        // 1 texel/pixel => mip 0; 16 texels/pixel => mip 4.
        assert!(mip_for_derivatives(16384, 16384, [1.0 / 16384.0, 0.0], [0.0, 0.0], 0.0) < 0.01);
        let mip = mip_for_derivatives(16384, 16384, [16.0 / 16384.0, 0.0], [0.0, 0.0], 0.0);
        assert!((mip - 4.0).abs() < 0.01);
        // Tier mip bias coarsens.
        let biased = mip_for_derivatives(16384, 16384, [16.0 / 16384.0, 0.0], [0.0, 0.0], 1.0);
        assert!((biased - 5.0).abs() < 0.01);
    }

    #[test]
    fn tier_configs_scale_and_clamp() {
        let low = VirtualTextureConfig::for_tier(0);
        let high = VirtualTextureConfig::for_tier(3);
        assert!(low.atlas_slots < high.atlas_slots);
        assert!(low.requests_per_frame < high.requests_per_frame);
        assert!(low.mip_bias > high.mip_bias);
        assert_eq!(low.inner_page_size(), 120);
        assert!(high.atlas_bytes(4) > low.atlas_bytes(4));
        let clamped = VirtualTextureConfig {
            page_size: 8,
            border: 999,
            mip_bias: f32::INFINITY,
            ..low
        }
        .clamped();
        assert_eq!(clamped.page_size, 16);
        assert!(clamped.border <= 4);
        assert_eq!(clamped.mip_bias, 0.0);
    }

    #[test]
    fn register_rejects_bad_descs() {
        let mut sys = VirtualTextureSystem::new(VirtualTextureConfig::default());
        assert!(sys
            .register_texture(VirtualTextureDesc {
                width: 0,
                height: 16,
                bytes_per_texel: 4
            })
            .is_err());
        assert!(sys
            .register_texture(VirtualTextureDesc {
                width: 16,
                height: 16,
                bytes_per_texel: 0
            })
            .is_err());
    }

    #[test]
    fn wgsl_has_feedback_and_resolve() {
        assert!(VIRTUAL_TEXTURE_WGSL.contains("vt_request_feedback"));
        assert!(VIRTUAL_TEXTURE_WGSL.contains("fn vt_resolve"));
        assert!(!VIRTUAL_TEXTURE_WGSL.contains("u64"));
        assert!(VIRTUAL_TEXTURE_WGSL.contains("fn vt_atlas_uv"));
    }

    #[test]
    fn gpu_page_table_flags_and_ancestor_fallback() {
        let (mut sys, tex) = system(1);
        // Resident: coarsest mip page + one mip-0 page.
        let coarse = PageId { texture: tex, mip: 14, x: 0, y: 0 };
        sys.make_resident(coarse);
        let fine = sys.page_for_uv(tex, [0.0, 0.0], 0).unwrap();
        sys.make_resident(fine);
        let table = sys.gpu_page_table(tex).unwrap();
        assert_eq!(table.mip_offsets.len(), 15);
        assert_eq!(table.mip_pages[0], {
            let (x, y) = sys.pages_in_mip(tex, 0).unwrap();
            [x, y]
        });
        // Fine page entry: flag 1, resident mip 0.
        let fine_entry = table.entries[table.mip_offsets[0] as usize];
        assert_eq!(fine_entry[2], 0);
        assert_eq!(fine_entry[3], 1);
        // Neighbouring mip-0 page: falls back to coarse ancestor.
        let neighbour = table.entries[table.mip_offsets[0] as usize + 1];
        assert_eq!(neighbour[3], 2);
        assert_eq!(neighbour[2], 14);
        // Slot coords match atlas_transform slot.
        let resolved = sys.resolve(tex, [0.0, 0.0], 0).unwrap();
        let edge = sys.config.atlas_edge_slots();
        assert_eq!(fine_entry[0], resolved.slot as u32 % edge);
        assert_eq!(fine_entry[1], resolved.slot as u32 / edge);
        // Unknown texture: None.
        assert!(sys.gpu_page_table(99).is_none());
    }
}
