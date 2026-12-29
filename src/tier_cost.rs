//! Adaptive tier + frame-cost counters shared by the Wave A
//! next-gap systems (async streaming, texture cook, motion
//! matching, facial mocap, temporal upscaler reference, net
//! relay, USDC). Bridges the engine u8 tier convention.
/// Adaptive quality tier. Modules map a tier to concrete knobs
/// (search breadth, worker count, mip skip, history weight, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    Low,
    Medium,
    High,
    Ultra,
}

impl Tier {
    pub fn all() -> [Tier; 4] {
        [Tier::Low, Tier::Medium, Tier::High, Tier::Ultra]
    }
    /// 0.0 (Low) ..= 1.0 (Ultra), for interpolating knobs.
    pub fn factor(self) -> f32 {
        match self {
            Tier::Low => 0.0,
            Tier::Medium => 1.0 / 3.0,
            Tier::High => 2.0 / 3.0,
            Tier::Ultra => 1.0,
        }
    }
    /// Bridge from the engine's u8 quality tier (0=lowest ..
    /// 3=highest, the `for_tier(tier: u8)` convention used by
    /// adaptive/virtual_geometry/block_compression).
    pub fn from_engine_tier(tier: u8) -> Tier {
        match tier { 0=>Tier::Low, 1=>Tier::Medium, 2=>Tier::High, _=>Tier::Ultra }
    }
    pub fn to_engine_tier(self) -> u8 {
        match self { Tier::Low=>0, Tier::Medium=>1, Tier::High=>2, Tier::Ultra=>3 }
    }
    /// Pick a tier from a measured frame time vs. budget.
    /// Over budget -> step down; comfortably under -> step up.
    pub fn adapt(self, frame_ms: f32, budget_ms: f32) -> Tier {
        if budget_ms <= 0.0 {
            return self;
        }
        if frame_ms > budget_ms {
            match self {
                Tier::Ultra => Tier::High,
                Tier::High => Tier::Medium,
                Tier::Medium => Tier::Low,
                Tier::Low => Tier::Low,
            }
        } else if frame_ms < budget_ms * 0.6 {
            match self {
                Tier::Low => Tier::Medium,
                Tier::Medium => Tier::High,
                Tier::High => Tier::Ultra,
                Tier::Ultra => Tier::Ultra,
            }
        } else {
            self
        }
    }
}

/// Per-frame work counters a module accumulates while running.
/// The engine reads these to drive tier adaptation and debug overlays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameCost {
    /// Scalar operations / comparisons performed.
    pub operations: u64,
    /// Bytes read or written.
    pub bytes_touched: u64,
    /// Items processed (poses searched, pixels resolved, packets, ...).
    pub items_processed: u64,
}

impl FrameCost {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add_ops(&mut self, n: u64) {
        self.operations = self.operations.saturating_add(n);
    }
    pub fn add_bytes(&mut self, n: u64) {
        self.bytes_touched = self.bytes_touched.saturating_add(n);
    }
    pub fn add_items(&mut self, n: u64) {
        self.items_processed = self.items_processed.saturating_add(n);
    }
    pub fn merge(&mut self, other: FrameCost) {
        self.add_ops(other.operations);
        self.add_bytes(other.bytes_touched);
        self.add_items(other.items_processed);
    }
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    /// Heuristic estimate only (see module limits). `ops_per_micro` is a
    /// rough scalar throughput assumption supplied by the caller.
    pub fn estimated_micros(&self, ops_per_micro: f64) -> f64 {
        if ops_per_micro <= 0.0 {
            return 0.0;
        }
        self.operations as f64 / ops_per_micro
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_factor_ordered() {
        let f: Vec<f32> = Tier::all().iter().map(|t| t.factor()).collect();
        assert!(f.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(f[0], 0.0);
        assert_eq!(f[3], 1.0);
    }

    #[test]
    fn tier_adapts_down_over_budget_and_up_when_fast() {
        assert_eq!(Tier::Ultra.adapt(20.0, 16.7), Tier::High);
        assert_eq!(Tier::Low.adapt(20.0, 16.7), Tier::Low);
        assert_eq!(Tier::Low.adapt(5.0, 16.7), Tier::Medium);
        assert_eq!(Tier::High.adapt(14.0, 16.7), Tier::High);
        assert_eq!(Tier::High.adapt(14.0, 0.0), Tier::High);
    }

    #[test]
    fn frame_cost_accumulates_and_resets() {
        let mut c = FrameCost::new();
        c.add_ops(10);
        c.add_bytes(64);
        c.add_items(3);
        let mut d = FrameCost::new();
        d.merge(c);
        assert_eq!(d.operations, 10);
        assert_eq!(d.bytes_touched, 64);
        assert_eq!(d.items_processed, 3);
        assert!((d.estimated_micros(10.0) - 1.0).abs() < 1e-9);
        d.reset();
        assert_eq!(d, FrameCost::default());
    }
}
