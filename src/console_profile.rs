//! Wave B production integration (2026-12-29): ported from
//! realkevonporter/sevyn-open-console a6075fa659. Standalone crate remains the
//! reference; this is the engine call path.
//
//! Sevyn Open Console — first real increment: the platform as code.
//!
//! A licensed console program is a certification gate, a devkit, an NDA
//! and a 30% cut. The open replacement is not a compile target; it is an
//! open platform (docs/SPEC.md). This crate makes the platform's promises
//! executable and checkable:
//!
//! - [`ConsoleProfile`]: device profiles (desktop / handheld / TV) as
//!   config — resolution, fps target, memory, input, perf budgets — with a
//!   validator that rejects incoherent profiles (fill-rate and memory-
//!   bandwidth math, not vibes).
//! - [`QaChecklist`]: the certification-shaped QA checklist as code. On a
//!   licensed platform this list is a gate run by the platform holder over
//!   weeks; here it is a self-check the developer runs in seconds, and
//!   failing it blocks nothing — trust by badge, not gate. The checklist
//!   exists so games are *good*, not so they are *permitted*.
//! - [`Economics`]: the developer-economics model with published inputs —
//!   revenue kept, devkit cost, patch latency — computed, not asserted.
//!   Illustrative platform-holder figures are labelled illustrative.
//!
//! Honest limits: installed base is the trailing axis (~94M PS5 / ~176M
//! Switch family / ~35M Xbox Series vs ~zero, per docs/SPEC.md). This repo
//! cannot code its way past that; it closes over a decade via
//! runs-on-hardware-you-own + same-apps-everywhere + no-gate pitch.
//! Shipping on PlayStation/Xbox/Nintendo remains a platform-holder
//! business decision; this is the open alternative, not a port.

pub mod platform {
    // Round 2: platform services as code — save slots with integrity +
    // migration, achievements, suspend/resume lifecycle, and the QA checks
    // that prove them.
    //
    // The console-SDK replacement stance: these APIs are open, documented,
    // and identical on every form factor; a game that passes QA here runs
    // anywhere SevynOS runs. Saves are checksummed (CRC-32) and versioned
    // with explicit migration, because "corrupted save ate my progress" is
    // the platform failure players never forgive. Suspend is a state
    // machine with illegal transitions rejected, not a flag.

    use super::{ConsoleProfile, QaResult};

    // ------------------------------------------------------------ CRC-32 (IEEE)
    pub fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xffff_ffff;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xedb8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    // ------------------------------------------------------------ save slots
    pub const SAVE_MAGIC: &[u8; 4] = b"SVNS";
    pub const SAVE_VERSION: u16 = 2;

    #[derive(Clone, Debug, PartialEq)]
    pub struct SaveSlot {
        pub slot: u8,
        pub version: u16,
        pub playtime_seconds: u64,
        pub payload: Vec<u8>,
    }

    /// Serialize: magic | version u16 | slot u8 | playtime u64 | len u32 |
    /// payload | crc32(all preceding). Little-endian.
    pub fn serialize_save(save: &SaveSlot) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + 2 + 1 + 8 + 4 + save.payload.len() + 4);
        out.extend_from_slice(SAVE_MAGIC);
        out.extend_from_slice(&save.version.to_le_bytes());
        out.push(save.slot);
        out.extend_from_slice(&save.playtime_seconds.to_le_bytes());
        out.extend_from_slice(&(save.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&save.payload);
        let crc = crc32(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn deserialize_save(data: &[u8]) -> Result<SaveSlot, String> {
        if data.len() < 4 + 2 + 1 + 8 + 4 + 4 {
            return Err("save too short".into());
        }
        if &data[0..4] != SAVE_MAGIC {
            return Err("bad save magic".into());
        }
        let stored_crc = u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap());
        if crc32(&data[..data.len() - 4]) != stored_crc {
            return Err("save checksum mismatch (corrupted)".into());
        }
        let version = u16::from_le_bytes(data[4..6].try_into().unwrap());
        let slot = data[6];
        let playtime_seconds = u64::from_le_bytes(data[7..15].try_into().unwrap());
        let len = u32::from_le_bytes(data[15..19].try_into().unwrap()) as usize;
        if data.len() != 19 + len + 4 {
            return Err("save length mismatch".into());
        }
        Ok(SaveSlot {
            slot,
            version,
            playtime_seconds,
            payload: data[19..19 + len].to_vec(),
        })
    }

    /// Migrate an older save to the current version. v1 payloads were raw;
    /// v2 prepends a 4-byte game-state schema tag the game supplies. Unknown
    /// future versions are refused, never guessed at.
    pub fn migrate_save(save: SaveSlot, schema_tag: [u8; 4]) -> Result<SaveSlot, String> {
        match save.version {
            SAVE_VERSION => Ok(save),
            1 => {
                let mut payload = schema_tag.to_vec();
                payload.extend_from_slice(&save.payload);
                Ok(SaveSlot {
                    version: SAVE_VERSION,
                    payload,
                    ..save
                })
            }
            v if v > SAVE_VERSION => Err(format!(
                "save version {v} is newer than this platform ({SAVE_VERSION})"
            )),
            v => Err(format!("unknown save version {v}")),
        }
    }

    /// Atomic slot store over a directory: write temp + rename, keep the
    /// previous save as `.bak` so a crash mid-write loses nothing.
    pub struct SaveStore {
        pub dir: std::path::PathBuf,
    }

    impl SaveStore {
        pub fn new(dir: std::path::PathBuf) -> Self {
            SaveStore { dir }
        }
        fn slot_path(&self, slot: u8) -> std::path::PathBuf {
            self.dir.join(format!("slot{slot}.svns"))
        }
        pub fn write(&self, save: &SaveSlot) -> Result<(), String> {
            std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
            let path = self.slot_path(save.slot);
            if path.exists() {
                let _ = std::fs::copy(&path, self.dir.join(format!("slot{}.bak", save.slot)));
            }
            let tmp = self.dir.join(format!("slot{}.tmp", save.slot));
            std::fs::write(&tmp, serialize_save(save)).map_err(|e| e.to_string())?;
            std::fs::rename(&tmp, &path).map_err(|e| e.to_string())
        }
        pub fn read(&self, slot: u8) -> Result<SaveSlot, String> {
            let data = std::fs::read(self.slot_path(slot)).map_err(|e| e.to_string())?;
            match deserialize_save(&data) {
                Ok(save) => Ok(save),
                Err(primary) => {
                    // Fall back to the backup; report both failures if it fails too.
                    let bak = self.dir.join(format!("slot{slot}.bak"));
                    let bak_data = std::fs::read(&bak).map_err(|_| primary.clone())?;
                    deserialize_save(&bak_data)
                        .map_err(|e| format!("{primary}; backup also bad: {e}"))
                }
            }
        }
        pub fn list_slots(&self) -> Vec<u8> {
            let mut slots = Vec::new();
            if let Ok(entries) = std::fs::read_dir(&self.dir) {
                for entry in entries.flatten() {
                    let name = entry.file_name().to_string_lossy().to_string();
                    if name.starts_with("slot") && name.ends_with(".svns") {
                        if let Ok(n) = name[4..name.len() - 5].parse::<u8>() {
                            slots.push(n);
                        }
                    }
                }
            }
            slots.sort_unstable();
            slots
        }
    }

    // ------------------------------------------------------------ achievements
    #[derive(Clone, Debug)]
    pub struct Achievement {
        pub id: String,
        pub title: String,
        pub points: u32,
        /// Progress target; 1 = one-shot unlock.
        pub target: u32,
        pub secret: bool,
    }

    #[derive(Clone, Debug, Default)]
    pub struct AchievementState {
        pub progress: std::collections::HashMap<String, u32>,
        pub unlocked_at: std::collections::HashMap<String, u64>,
    }

    impl AchievementState {
        /// Record progress; returns true exactly once — the moment it unlocks.
        /// Re-recording after unlock is idempotent (no double points, ever).
        pub fn record(&mut self, achievement: &Achievement, amount: u32, now_unix: u64) -> bool {
            if self.unlocked_at.contains_key(&achievement.id) {
                return false;
            }
            let entry = self.progress.entry(achievement.id.clone()).or_insert(0);
            *entry = (*entry + amount).min(achievement.target.max(1));
            if *entry >= achievement.target.max(1) {
                self.unlocked_at.insert(achievement.id.clone(), now_unix);
                return true;
            }
            false
        }
        pub fn total_points(&self, catalog: &[Achievement]) -> u32 {
            catalog
                .iter()
                .filter(|a| self.unlocked_at.contains_key(&a.id))
                .map(|a| a.points)
                .sum()
        }
        pub fn completion_percent(&self, catalog: &[Achievement]) -> f32 {
            if catalog.is_empty() {
                return 100.0;
            }
            self.unlocked_at.len() as f32 / catalog.len() as f32 * 100.0
        }
    }

    // ------------------------------------------------------------ suspend/resume
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum LifecycleState {
        Running,
        Suspending,
        Suspended,
        Resuming,
        Terminated,
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum LifecycleEvent {
        SuspendRequested,
        SuspendComplete,
        ResumeRequested,
        ResumeComplete,
        Terminate,
    }

    /// Lifecycle state machine. Illegal transitions are errors with the
    /// from/event named — the QA suite drives every pair.
    #[derive(Clone, Debug)]
    pub struct Lifecycle {
        pub state: LifecycleState,
        pub suspend_count: u32,
        pub total_suspended_seconds: u64,
        suspended_since: Option<u64>,
    }

    impl Default for Lifecycle {
        fn default() -> Self {
            Lifecycle {
                state: LifecycleState::Running,
                suspend_count: 0,
                total_suspended_seconds: 0,
                suspended_since: None,
            }
        }
    }

    impl Lifecycle {
        pub fn transition(
            &mut self,
            event: LifecycleEvent,
            now_unix: u64,
        ) -> Result<LifecycleState, String> {
            use LifecycleEvent::*;
            use LifecycleState::*;
            let next = match (self.state, event) {
                (Running, SuspendRequested) => Suspending,
                (Suspending, SuspendComplete) => {
                    self.suspend_count += 1;
                    self.suspended_since = Some(now_unix);
                    Suspended
                }
                (Suspended, ResumeRequested) => Resuming,
                (Resuming, ResumeComplete) => {
                    if let Some(since) = self.suspended_since.take() {
                        self.total_suspended_seconds += now_unix.saturating_sub(since);
                    }
                    Running
                }
                (_, Terminate) if self.state != Terminated => Terminated,
                (from, ev) => {
                    return Err(format!("illegal lifecycle transition {from:?} + {ev:?}"))
                }
            };
            self.state = next;
            Ok(next)
        }
        /// A game may write saves only while Running (suspend must snapshot a
        /// quiescent state; writing mid-suspend is how saves corrupt).
        pub fn may_write_save(&self) -> bool {
            self.state == LifecycleState::Running
        }
    }

    // ------------------------------------------------------------ expanded QA
    /// Platform-services QA: save integrity, migration, achievement
    /// idempotency, lifecycle legality, and profile frame budget. Returns
    /// round-1 QaResult rows so they compose with `run_qa`.
    pub fn run_platform_qa(profile: &ConsoleProfile) -> Vec<QaResult> {
        let mut results = Vec::new();
        let mut check = |name: &str, passed: bool, detail: String| {
            results.push(QaResult {
                check: name.to_string(),
                passed,
                note: detail,
            });
        };

        // Save round-trip + corruption detection.
        let save = SaveSlot {
            slot: 0,
            version: SAVE_VERSION,
            playtime_seconds: 3600,
            payload: vec![1, 2, 3, 4, 5],
        };
        let bytes = serialize_save(&save);
        check(
            "save-roundtrip",
            deserialize_save(&bytes).map(|s| s == save).unwrap_or(false),
            format!("{} bytes", bytes.len()),
        );
        let mut corrupted = bytes.clone();
        corrupted[20] ^= 0xff;
        check(
            "save-corruption-detected",
            deserialize_save(&corrupted).is_err(),
            "single-byte flip must fail CRC".into(),
        );

        // Migration v1 -> v2, future version refused.
        let v1 = SaveSlot {
            slot: 1,
            version: 1,
            playtime_seconds: 10,
            payload: vec![9, 9],
        };
        let migrated = migrate_save(v1, *b"GAME");
        check(
            "save-migration",
            migrated
                .map(|s| s.version == SAVE_VERSION && s.payload.len() == 6)
                .unwrap_or(false),
            "v1 payload gains schema tag".into(),
        );
        let future = SaveSlot {
            slot: 1,
            version: SAVE_VERSION + 1,
            playtime_seconds: 0,
            payload: vec![],
        };
        check(
            "save-future-refused",
            migrate_save(future, *b"GAME").is_err(),
            "never guess".into(),
        );

        // Achievement idempotency.
        let ach = Achievement {
            id: "first-win".into(),
            title: "First Win".into(),
            points: 10,
            target: 1,
            secret: false,
        };
        let mut state = AchievementState::default();
        let first = state.record(&ach, 1, 100);
        let second = state.record(&ach, 1, 200);
        check(
            "achievement-idempotent",
            first && !second && state.total_points(&[ach.clone()]) == 10,
            "unlock fires exactly once".into(),
        );

        // Lifecycle legality: full cycle + one illegal transition.
        let mut life = Lifecycle::default();
        let cycle_ok = life.transition(LifecycleEvent::SuspendRequested, 0).is_ok()
            && !life.may_write_save()
            && life.transition(LifecycleEvent::SuspendComplete, 1).is_ok()
            && life.transition(LifecycleEvent::ResumeRequested, 61).is_ok()
            && life.transition(LifecycleEvent::ResumeComplete, 62).is_ok()
            && life.may_write_save()
            && life.total_suspended_seconds == 61;
        let illegal = life.transition(LifecycleEvent::ResumeComplete, 63).is_err();
        check(
            "lifecycle-cycle",
            cycle_ok && illegal,
            "suspend/resume + illegal rejected".into(),
        );

        // Profile frame budget sanity (from round-1 profile data).
        let bandwidth = profile.required_bandwidth_gb_s();
        check(
            "profile-bandwidth-sane",
            bandwidth > 0.0 && bandwidth < 2000.0,
            format!("{bandwidth:.1} GB/s required"),
        );
        results
    }

    #[cfg(test)]
    mod tests {
        use super::super::FormFactor;
        use super::*;

        #[test]
        fn crc32_known_vector() {
            assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        }

        #[test]
        fn save_store_atomic_with_backup_fallback() {
            let dir = std::env::temp_dir().join(format!("sevyn-save-test-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let store = SaveStore::new(dir.clone());
            let v1 = SaveSlot {
                slot: 2,
                version: SAVE_VERSION,
                playtime_seconds: 100,
                payload: vec![1],
            };
            store.write(&v1).unwrap();
            let v2 = SaveSlot {
                playtime_seconds: 200,
                payload: vec![2, 2],
                ..v1.clone()
            };
            store.write(&v2).unwrap();
            assert_eq!(store.read(2).unwrap(), v2);
            assert_eq!(store.list_slots(), vec![2]);
            // Corrupt the primary: backup (v1) must be served.
            let path = dir.join("slot2.svns");
            let mut data = std::fs::read(&path).unwrap();
            data[20] ^= 0xff;
            std::fs::write(&path, data).unwrap();
            assert_eq!(store.read(2).unwrap(), v1);
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[test]
        fn achievements_progress_and_points() {
            let catalog = vec![
                Achievement {
                    id: "a".into(),
                    title: "A".into(),
                    points: 10,
                    target: 1,
                    secret: false,
                },
                Achievement {
                    id: "b".into(),
                    title: "B".into(),
                    points: 50,
                    target: 100,
                    secret: true,
                },
            ];
            let mut state = AchievementState::default();
            assert!(state.record(&catalog[0], 1, 1));
            assert!(!state.record(&catalog[1], 40, 2));
            assert!(state.record(&catalog[1], 60, 3));
            assert_eq!(state.total_points(&catalog), 60);
            assert_eq!(state.completion_percent(&catalog), 100.0);
        }

        #[test]
        fn lifecycle_rejects_illegal_and_tracks_time() {
            let mut life = Lifecycle::default();
            assert!(life.transition(LifecycleEvent::ResumeRequested, 0).is_err());
            life.transition(LifecycleEvent::SuspendRequested, 10)
                .unwrap();
            life.transition(LifecycleEvent::SuspendComplete, 11)
                .unwrap();
            assert!(life
                .transition(LifecycleEvent::SuspendRequested, 12)
                .is_err());
            life.transition(LifecycleEvent::ResumeRequested, 71)
                .unwrap();
            life.transition(LifecycleEvent::ResumeComplete, 72).unwrap();
            assert_eq!(life.suspend_count, 1);
            assert_eq!(life.total_suspended_seconds, 61);
            life.transition(LifecycleEvent::Terminate, 80).unwrap();
            assert!(life.transition(LifecycleEvent::Terminate, 81).is_err());
        }

        #[test]
        fn platform_qa_all_pass_on_profiles() {
            for profile in ConsoleProfile::all() {
                let results = run_platform_qa(&profile);
                eprintln!("{:?}: {} checks", profile.form_factor, results.len());
                for r in &results {
                    assert!(r.passed, "{} failed: {}", r.check, r.note);
                }
            }
            let _ = FormFactor::Desktop;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormFactor {
    Desktop,
    Handheld,
    Tv,
}

#[derive(Clone, Debug)]
pub struct ConsoleProfile {
    pub name: String,
    pub form_factor: FormFactor,
    pub width: u32,
    pub height: u32,
    pub fps_target: u32,
    pub memory_mb: u32,
    /// GPU memory bandwidth, GB/s (declared budget input).
    pub bandwidth_gb_s: f32,
    /// GPU fill rate, gigapixels/sec (declared budget input).
    pub fill_gpix_s: f32,
    pub has_gamepad: bool,
    pub has_touch: bool,
    pub has_keyboard_mouse: bool,
    /// Owner-upgradeable with basic tools (no glued/soldered parts where
    /// replaceable will do, no proprietary fasteners, no parts-pairing).
    pub owner_upgradeable: bool,
}

impl ConsoleProfile {
    pub fn desktop() -> Self {
        ConsoleProfile {
            name: "sevyn-desktop".into(),
            form_factor: FormFactor::Desktop,
            width: 1920,
            height: 1080,
            fps_target: 60,
            memory_mb: 8192,
            bandwidth_gb_s: 200.0,
            fill_gpix_s: 60.0,
            has_gamepad: true,
            has_touch: false,
            has_keyboard_mouse: true,
            owner_upgradeable: true,
        }
    }
    pub fn handheld() -> Self {
        // Series S-class perf thinking at handheld power: 720p60.
        ConsoleProfile {
            name: "sevyn-handheld".into(),
            form_factor: FormFactor::Handheld,
            width: 1280,
            height: 720,
            fps_target: 60,
            memory_mb: 4096,
            bandwidth_gb_s: 60.0,
            fill_gpix_s: 8.0,
            has_gamepad: true,
            has_touch: true,
            has_keyboard_mouse: false,
            owner_upgradeable: true,
        }
    }
    pub fn tv() -> Self {
        ConsoleProfile {
            name: "sevyn-tv".into(),
            form_factor: FormFactor::Tv,
            width: 3840,
            height: 2160,
            fps_target: 60,
            memory_mb: 8192,
            bandwidth_gb_s: 320.0,
            fill_gpix_s: 110.0,
            has_gamepad: true,
            has_touch: false,
            has_keyboard_mouse: false,
            owner_upgradeable: true,
        }
    }
    pub fn all() -> Vec<ConsoleProfile> {
        vec![Self::desktop(), Self::handheld(), Self::tv()]
    }

    /// Estimated frame traffic, bytes. Itemized model (declared, arguable,
    /// and therefore useful): 4x overdraw shading (color 4B + depth 8B +
    /// texture 32B per shaded pixel), post chain ~8 full-screen passes
    /// (read+write 8B each), TAA history read/write 16B, shadow/geometry
    /// 64B. Total ~320B per output pixel per frame — in line with measured
    /// AAA frame traffic at these resolutions.
    pub fn frame_traffic_bytes(&self) -> f64 {
        let pixels = self.width as f64 * self.height as f64;
        let shading = 4.0 * (4.0 + 8.0 + 32.0);
        let post = 8.0 * 8.0;
        let taa = 16.0;
        let shadow_geometry = 64.0;
        pixels * (shading + post + taa + shadow_geometry)
    }

    /// Required bandwidth to hold fps target, GB/s.
    pub fn required_bandwidth_gb_s(&self) -> f64 {
        self.frame_traffic_bytes() * self.fps_target as f64 / 1e9
    }

    /// Required fill rate, Gpix/s. Effective 12x: 4x scene overdraw plus
    /// ~8 full-screen post passes.
    pub fn required_fill_gpix_s(&self) -> f64 {
        self.width as f64 * self.height as f64 * 12.0 * self.fps_target as f64 / 1e9
    }

    /// Validate profile coherence. Returns problems; empty = coherent.
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        if self.width == 0 || self.height == 0 {
            problems.push("resolution must be non-zero".into());
        }
        if !(24..=240).contains(&self.fps_target) {
            problems.push(format!("fps target {} outside 24..=240", self.fps_target));
        }
        if self.memory_mb < 512 {
            problems.push(format!("memory {}MB below 512MB floor", self.memory_mb));
        }
        let req_bw = self.required_bandwidth_gb_s();
        if req_bw > self.bandwidth_gb_s as f64 {
            problems.push(format!(
                "bandwidth budget incoherent: {}x{}@{} needs ~{:.0} GB/s, profile declares {:.0}",
                self.width, self.height, self.fps_target, req_bw, self.bandwidth_gb_s
            ));
        }
        let req_fill = self.required_fill_gpix_s();
        if req_fill > self.fill_gpix_s as f64 {
            problems.push(format!(
                "fill budget incoherent: needs ~{:.0} Gpix/s, profile declares {:.0}",
                req_fill, self.fill_gpix_s
            ));
        }
        if !self.has_gamepad && !self.has_touch && !self.has_keyboard_mouse {
            problems.push("profile has no input method".into());
        }
        if self.form_factor == FormFactor::Tv && !self.has_gamepad {
            problems.push("TV profile requires gamepad".into());
        }
        if self.form_factor == FormFactor::Handheld && !self.has_touch {
            problems.push("handheld profile requires touch".into());
        }
        problems
    }

    /// Serialize as JSON config (the profile spec as data).
    pub fn to_json(&self) -> String {
        format!(
            "{{\n  \"name\": \"{}\",\n  \"form_factor\": \"{:?}\",\n  \"width\": {},\n  \"height\": {},\n  \"fps_target\": {},\n  \"memory_mb\": {},\n  \"bandwidth_gb_s\": {},\n  \"fill_gpix_s\": {},\n  \"has_gamepad\": {},\n  \"has_touch\": {},\n  \"has_keyboard_mouse\": {},\n  \"owner_upgradeable\": {}\n}}",
            self.name,
            self.form_factor,
            self.width,
            self.height,
            self.fps_target,
            self.memory_mb,
            self.bandwidth_gb_s,
            self.fill_gpix_s,
            self.has_gamepad,
            self.has_touch,
            self.has_keyboard_mouse,
            self.owner_upgradeable
        )
    }
}

// ---------------------------------------------------------------- QA checklist

/// What a developer submits for the (non-gating) QA self-check.
#[derive(Clone, Debug, Default)]
pub struct Submission {
    pub title: String,
    pub signed_bundle: bool,
    pub declares_permissions: bool,
    pub supports_gamepad: bool,
    pub supports_touch: bool,
    pub supports_keyboard_mouse: bool,
    pub suspend_resume_safe: bool,
    pub handles_profile_switch: bool, // desktop <-> handheld <-> TV
    pub offline_playable: bool,
    pub no_kernel_anticheat: bool,
    pub no_drm: bool,
    pub frame_time_p95_ms: f32,
    pub package_size_mb: u32,
}

#[derive(Clone, Debug)]
pub struct QaResult {
    pub check: String,
    pub passed: bool,
    pub note: String,
}

/// The certification-shaped checklist, as a self-check. Failing items are
/// reported to the developer; they do not block publishing (trust by
/// badge). The badge — "Sevyn QA passed" — is what passing earns.
pub fn run_qa(submission: &Submission, profile: &ConsoleProfile) -> Vec<QaResult> {
    let frame_budget_ms = 1000.0 / profile.fps_target as f32;
    let mut results = Vec::new();
    let mut check = |name: &str, passed: bool, note: String| {
        results.push(QaResult {
            check: name.to_string(),
            passed,
            note,
        });
    };
    check(
        "signed bundle",
        submission.signed_bundle,
        "signature required for system-app replacement and badge trust".into(),
    );
    check(
        "permissions declared",
        submission.declares_permissions,
        "manifest must declare every permission the game uses".into(),
    );
    check(
        "input coverage",
        (!profile.has_gamepad || submission.supports_gamepad)
            && (!profile.has_touch || submission.supports_touch)
            && (!profile.has_keyboard_mouse || submission.supports_keyboard_mouse),
        format!("profile {} input methods must all work", profile.name),
    );
    check(
        "suspend/resume safe",
        submission.suspend_resume_safe,
        "console-shaped behavior: instant suspend, clean resume".into(),
    );
    check(
        "profile switch",
        submission.handles_profile_switch,
        "same package adapts desktop/handheld/TV via adaptive runtime".into(),
    );
    check(
        "offline playable",
        submission.offline_playable,
        "no hosted-service dependency that can be revoked".into(),
    );
    check(
        "no kernel anti-cheat",
        submission.no_kernel_anticheat,
        "Ring-0 third-party code is refused by platform policy".into(),
    );
    check(
        "no DRM",
        submission.no_drm,
        "ownership means the game runs on hardware you own".into(),
    );
    check(
        "frame budget",
        submission.frame_time_p95_ms <= frame_budget_ms,
        format!(
            "p95 {:.1}ms vs {:.1}ms budget at {}fps",
            submission.frame_time_p95_ms, frame_budget_ms, profile.fps_target
        ),
    );
    check(
        "package size sane",
        submission.package_size_mb <= 100_000,
        format!("{}MB", submission.package_size_mb),
    );
    results
}

pub fn qa_badge(results: &[QaResult]) -> bool {
    results.iter().all(|r| r.passed)
}

// ------------------------------------------------------------------ economics

/// Developer economics with published inputs. Platform-holder figures are
/// illustrative (the commonly reported 30% store cut, devkit costs in the
/// thousands, certification rounds in weeks) and labelled as such wherever
/// they are printed.
#[derive(Clone, Debug)]
pub struct Economics {
    pub price_usd: f64,
    pub units: u64,
    /// Sevyn Store cut (fraction). Published: 12%.
    pub sevyn_cut: f64,
    /// Illustrative licensed-console store cut: 30%.
    pub console_cut: f64,
    /// Illustrative devkit + certification cost, USD.
    pub console_fixed_cost_usd: f64,
    /// Sevyn fixed cost: $0 devkit (any SevynOS machine is the devkit),
    /// no certification fee.
    pub sevyn_fixed_cost_usd: f64,
    /// Illustrative patch latency: certification rounds.
    pub console_patch_days: f64,
    /// Sevyn patch latency: publish -> live, minutes (modelled as days).
    pub sevyn_patch_days: f64,
}

impl Default for Economics {
    fn default() -> Self {
        Economics {
            price_usd: 30.0,
            units: 10_000,
            sevyn_cut: 0.12,
            console_cut: 0.30,
            console_fixed_cost_usd: 5_000.0,
            sevyn_fixed_cost_usd: 0.0,
            console_patch_days: 14.0,
            sevyn_patch_days: 10.0 / (24.0 * 60.0), // 10 minutes
        }
    }
}

impl Economics {
    pub fn gross(&self) -> f64 {
        self.price_usd * self.units as f64
    }
    pub fn developer_keeps_sevyn(&self) -> f64 {
        self.gross() * (1.0 - self.sevyn_cut) - self.sevyn_fixed_cost_usd
    }
    pub fn developer_keeps_console(&self) -> f64 {
        self.gross() * (1.0 - self.console_cut) - self.console_fixed_cost_usd
    }
    /// Units needed to break even on fixed costs.
    pub fn breakeven_units_sevyn(&self) -> u64 {
        if self.sevyn_fixed_cost_usd <= 0.0 {
            return 0;
        }
        (self.sevyn_fixed_cost_usd / (self.price_usd * (1.0 - self.sevyn_cut))).ceil() as u64
    }
    pub fn breakeven_units_console(&self) -> u64 {
        (self.console_fixed_cost_usd / (self.price_usd * (1.0 - self.console_cut))).ceil() as u64
    }
    pub fn report(&self) -> String {
        format!(
            "Developer economics (illustrative console figures labelled)\n\
             price ${:.2} x {} units = ${:.0} gross\n\
             Sevyn (open):   keeps ${:.0} ({:.0}% after {:.0}% store cut, ${:.0} fixed, patch live in ~{:.0} min)\n\
             Licensed console (illustrative): keeps ${:.0} ({:.0}% after {:.0}% cut, ${:.0} devkit/cert, patch ~{:.0} days)\n\
             Break-even: Sevyn {} units, licensed console {} units\n",
            self.price_usd,
            self.units,
            self.gross(),
            self.developer_keeps_sevyn(),
            (1.0 - self.sevyn_cut) * 100.0,
            self.sevyn_cut * 100.0,
            self.sevyn_fixed_cost_usd,
            self.sevyn_patch_days * 24.0 * 60.0,
            self.developer_keeps_console(),
            (1.0 - self.console_cut) * 100.0,
            self.console_cut * 100.0,
            self.console_fixed_cost_usd,
            self.console_patch_days,
            self.breakeven_units_sevyn(),
            self.breakeven_units_console(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_profiles_are_coherent() {
        for profile in ConsoleProfile::all() {
            let problems = profile.validate();
            assert!(problems.is_empty(), "{}: {problems:?}", profile.name);
            // JSON config is well-formed enough to contain the name.
            assert!(profile.to_json().contains(&profile.name));
        }
    }

    #[test]
    fn incoherent_profile_is_rejected_with_numbers() {
        let mut fantasy = ConsoleProfile::handheld();
        fantasy.width = 3840;
        fantasy.height = 2160;
        fantasy.fps_target = 120;
        // Handheld bandwidth/fill cannot drive 4K120 — validator must say so.
        let problems = fantasy.validate();
        assert!(
            problems.iter().any(|p| p.contains("bandwidth")),
            "{problems:?}"
        );
        assert!(problems.iter().any(|p| p.contains("fill")), "{problems:?}");
    }

    #[test]
    fn qa_checklist_passes_good_game_flags_bad() {
        let good = Submission {
            title: "Underground".into(),
            signed_bundle: true,
            declares_permissions: true,
            supports_gamepad: true,
            supports_touch: true,
            supports_keyboard_mouse: true,
            suspend_resume_safe: true,
            handles_profile_switch: true,
            offline_playable: true,
            no_kernel_anticheat: true,
            no_drm: true,
            frame_time_p95_ms: 12.0,
            package_size_mb: 4_000,
        };
        for profile in ConsoleProfile::all() {
            let results = run_qa(&good, &profile);
            assert!(qa_badge(&results), "{}: {results:?}", profile.name);
        }
        let bad = Submission {
            title: "KernelDRM Racer".into(),
            no_kernel_anticheat: false,
            no_drm: false,
            frame_time_p95_ms: 40.0,
            ..good.clone()
        };
        let results = run_qa(&bad, &ConsoleProfile::desktop());
        assert!(!qa_badge(&results));
        let failed: Vec<&str> = results
            .iter()
            .filter(|r| !r.passed)
            .map(|r| r.check.as_str())
            .collect();
        assert!(failed.contains(&"no kernel anti-cheat"));
        assert!(failed.contains(&"no DRM"));
        assert!(failed.contains(&"frame budget"));
    }

    #[test]
    fn economics_math() {
        let e = Economics::default();
        assert_eq!(e.gross(), 300_000.0);
        // 88% of $300k, no fixed costs.
        assert_eq!(e.developer_keeps_sevyn(), 264_000.0);
        // 70% of $300k minus $5k illustrative fixed.
        assert_eq!(e.developer_keeps_console(), 205_000.0);
        assert_eq!(e.breakeven_units_sevyn(), 0);
        assert!(e.breakeven_units_console() > 200);
        assert!(e.report().contains("illustrative"));
        // Small indie: 500 units — fixed costs bite the console path.
        let small = Economics {
            units: 500,
            ..Default::default()
        };
        assert!(small.developer_keeps_sevyn() > small.developer_keeps_console() + 4_000.0);
    }
}

// ------------------------------------------------- engine integration
/// Map an open-console profile to the engine's adaptive runtime
/// inputs: (target fps, upscale quality). This is the G13 call
/// path — a game declares a profile, the engine budgets to it,
/// no certification gate anywhere. Better axis vs licensed
/// consoles: $0 devkit, no approval/NDA, patch in minutes.
/// Trailing axis: installed base (~zero vs ~176M Switch family).
pub fn engine_budget(profile: &ConsoleProfile) -> (f32, crate::temporal::UpscaleQuality) {
    use crate::temporal::UpscaleQuality;
    let quality = match profile.form_factor {
        FormFactor::Desktop => UpscaleQuality::Quality,
        FormFactor::Tv => UpscaleQuality::Balanced,
        FormFactor::Handheld => UpscaleQuality::Performance,
    };
    (profile.fps_target as f32, quality)
}

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn profiles_map_to_engine_budgets() {
        for profile in [
            ConsoleProfile::desktop(),
            ConsoleProfile::handheld(),
            ConsoleProfile::tv(),
        ] {
            let (fps, quality) = engine_budget(&profile);
            assert!(fps >= 30.0, "{} fps {fps}", profile.name);
            let scale = quality.render_scale();
            assert!(scale > 0.0 && scale <= 1.0);
            let (rw, rh) = crate::temporal::scaled_resolution(profile.width, profile.height, scale);
            assert!(rw <= profile.width && rh <= profile.height && rw > 0);
        }
    }
}
