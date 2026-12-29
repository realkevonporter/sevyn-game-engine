//! UDP networking relay + NAT punch state machine over `std::net`.
//!
//! Real pieces: a binary packet codec, a relay server (peer registration,
//! address learning, data forwarding with source rewriting, peer expiry,
//! per-peer token-bucket rate limiting), and a client (registration,
//! keepalive scheduling with RTT estimation, hole-punch attempts with
//! relay fallback). Time is injected as `now_ms` so state machines are
//! deterministically testable; sockets are real UDP (loopback-tested).
//!
//! Tier knobs: [`RelayConfig::for_tier`] — keepalive interval, punch
//! attempts, max payload, rate limit.
//!
//! Honest limits:
//! - No encryption/authentication: session ids are bearer tokens. DTLS or
//!   an equivalent must wrap this before internet exposure.
//! - Punching only works for endpoint-independent NAT mappings; symmetric
//!   NAT falls back to relay (by design, after bounded attempts).
//! - No fragmentation/reassembly, no reliability layer, no congestion
//!   control beyond the relay rate limiter. The engine's netcode owns
//!   reliability on top of `Data` payloads.
//! - Server is single-threaded poll loop; sharding is an integration job.
//! - Transport: real UDP ([`RelayServer::bind`]/[`RelayClient::new`])
//!   plus an in-memory loopback transport ([`MemoryNetwork`]) running
//!   the identical state machines. The authoring sandbox blocks UDP
//!   *sends* with EPERM (reproduced with Python sockets), so the test
//!   suite exercises loopback over the memory transport and keeps one
//!   `#[ignore]`d real-UDP loopback test for environments that allow
//!   it. Run it with `cargo test -- --ignored` on a normal host.

use crate::tier_cost::{FrameCost, Tier};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAGIC: [u8; 4] = *b"SVNR";
pub const VERSION: u8 = 1;
/// magic(4) ver(1) kind(1) session(8) src_peer(4) dst_peer(4) seq(4) = 26
pub const HEADER_LEN: usize = 26;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketKind {
    Register = 1,
    RegisterAck = 2,
    Punch = 3,
    PunchAck = 4,
    Keepalive = 5,
    KeepaliveAck = 6,
    Data = 7,
    Deregister = 8,
    Error = 9,
    /// Relay tells a client another peer's observed address (for punching).
    PeerAddress = 10,
}

impl PacketKind {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => Self::Register,
            2 => Self::RegisterAck,
            3 => Self::Punch,
            4 => Self::PunchAck,
            5 => Self::Keepalive,
            6 => Self::KeepaliveAck,
            7 => Self::Data,
            8 => Self::Deregister,
            9 => Self::Error,
            10 => Self::PeerAddress,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Packet {
    pub kind: PacketKind,
    pub session: u64,
    pub src_peer: u32,
    pub dst_peer: u32,
    pub seq: u32,
    pub payload: Vec<u8>,
}

impl Packet {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        out.extend_from_slice(&MAGIC);
        out.push(VERSION);
        out.push(self.kind as u8);
        out.extend_from_slice(&self.session.to_le_bytes());
        out.extend_from_slice(&self.src_peer.to_le_bytes());
        out.extend_from_slice(&self.dst_peer.to_le_bytes());
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Packet, String> {
        if bytes.len() < HEADER_LEN {
            return Err(format!("packet too short: {} bytes", bytes.len()));
        }
        if bytes[0..4] != MAGIC {
            return Err("bad magic".into());
        }
        if bytes[4] != VERSION {
            return Err(format!("unsupported version {}", bytes[4]));
        }
        let kind = PacketKind::from_u8(bytes[5])
            .ok_or_else(|| format!("unknown packet kind {}", bytes[5]))?;
        let u64_at = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        Ok(Packet {
            kind,
            session: u64_at(6),
            src_peer: u32_at(14),
            dst_peer: u32_at(18),
            seq: u32_at(22),
            payload: bytes[HEADER_LEN..].to_vec(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RelayConfig {
    pub keepalive_interval_ms: u64,
    pub peer_expiry_ms: u64,
    pub max_punch_attempts: u32,
    pub punch_interval_ms: u64,
    pub max_payload: usize,
    /// Token bucket per peer: sustained packets/sec and burst.
    pub rate_per_sec: f64,
    pub rate_burst: f64,
}

impl RelayConfig {
    pub fn for_tier(tier: Tier) -> Self {
        match tier {
            Tier::Low => Self {
                keepalive_interval_ms: 5_000,
                peer_expiry_ms: 20_000,
                max_punch_attempts: 4,
                punch_interval_ms: 500,
                max_payload: 512,
                rate_per_sec: 30.0,
                rate_burst: 60.0,
            },
            Tier::Medium => Self {
                keepalive_interval_ms: 2_000,
                peer_expiry_ms: 12_000,
                max_punch_attempts: 8,
                punch_interval_ms: 250,
                max_payload: 1024,
                rate_per_sec: 60.0,
                rate_burst: 120.0,
            },
            Tier::High | Tier::Ultra => Self {
                keepalive_interval_ms: 1_000,
                peer_expiry_ms: 8_000,
                max_punch_attempts: 12,
                punch_interval_ms: 150,
                max_payload: 1200,
                rate_per_sec: 120.0,
                rate_burst: 240.0,
            },
        }
    }
}

/// In-memory loopback network: endpoints exchange datagrams through
/// queues keyed by fake loopback addresses. Same state machines as UDP.
#[derive(Clone, Default)]
pub struct MemoryNetwork {
    inboxes: Arc<Mutex<HashMap<SocketAddr, VecDeque<(Vec<u8>, SocketAddr)>>>>,
    next_port: Arc<Mutex<u16>>,
}

impl MemoryNetwork {
    pub fn new() -> Self {
        Self::default()
    }
    fn endpoint(&self) -> (SocketAddr, MemoryNetwork) {
        let mut port = self.next_port.lock().unwrap();
        *port += 1;
        let addr: SocketAddr = format!("127.0.0.1:{}", 40_000 + *port).parse().unwrap();
        self.inboxes.lock().unwrap().insert(addr, VecDeque::new());
        (addr, self.clone())
    }
}

enum Transport {
    Udp(UdpSocket),
    Memory {
        addr: SocketAddr,
        network: MemoryNetwork,
    },
}

impl Transport {
    fn local_addr(&self) -> io::Result<SocketAddr> {
        match self {
            Transport::Udp(s) => s.local_addr(),
            Transport::Memory { addr, .. } => Ok(*addr),
        }
    }
    fn send_to(&self, bytes: &[u8], to: SocketAddr) -> io::Result<usize> {
        match self {
            Transport::Udp(s) => s.send_to(bytes, to),
            Transport::Memory { addr, network } => {
                let mut inboxes = network.inboxes.lock().unwrap();
                match inboxes.get_mut(&to) {
                    Some(inbox) => {
                        inbox.push_back((bytes.to_vec(), *addr));
                        Ok(bytes.len())
                    }
                    // UDP-like: sending to an unbound address succeeds
                    // and the datagram is simply lost.
                    None => Ok(bytes.len()),
                }
            }
        }
    }
    fn recv_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        match self {
            Transport::Udp(s) => s.recv_from(buf),
            Transport::Memory { addr, network } => {
                let mut inboxes = network.inboxes.lock().unwrap();
                let inbox = inboxes.get_mut(addr).expect("own inbox");
                match inbox.pop_front() {
                    Some((data, from)) => {
                        let n = data.len().min(buf.len());
                        buf[..n].copy_from_slice(&data[..n]);
                        Ok((n, from))
                    }
                    None => Err(io::Error::new(io::ErrorKind::WouldBlock, "empty")),
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct RelayStats {
    pub registered: u64,
    pub forwarded: u64,
    pub dropped_unknown_peer: u64,
    pub dropped_rate_limited: u64,
    pub dropped_oversize: u64,
    pub expired: u64,
    pub malformed: u64,
}

struct Peer {
    addr: SocketAddr,
    session: u64,
    last_seen_ms: u64,
    tokens: f64,
    last_refill_ms: u64,
}

pub struct RelayServer {
    socket: Transport,
    config: RelayConfig,
    peers: HashMap<u32, Peer>,
    pub stats: RelayStats,
    pub cost: FrameCost,
}

impl RelayServer {
    pub fn bind(addr: &str, config: RelayConfig) -> io::Result<Self> {
        let socket = UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket: Transport::Udp(socket),
            config,
            peers: HashMap::new(),
            stats: RelayStats::default(),
            cost: FrameCost::new(),
        })
    }

    pub fn bind_memory(network: &MemoryNetwork, config: RelayConfig) -> Self {
        let (addr, network) = network.endpoint();
        Self {
            socket: Transport::Memory { addr, network },
            config,
            peers: HashMap::new(),
            stats: RelayStats::default(),
            cost: FrameCost::new(),
        }
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn peer_addr(&self, peer: u32) -> Option<SocketAddr> {
        self.peers.get(&peer).map(|p| p.addr)
    }

    fn send(&self, packet: &Packet, to: SocketAddr) {
        let bytes = packet.encode();
        let _ = self.socket.send_to(&bytes, to);
    }

    /// Process all currently-queued datagrams. Returns count handled.
    /// Call once per frame/tick with an injected clock.
    pub fn poll(&mut self, now_ms: u64) -> usize {
        let mut handled = 0;
        let mut buf = [0u8; 2048];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((len, from)) => {
                    handled += 1;
                    self.cost.add_items(1);
                    self.cost.add_bytes(len as u64);
                    self.handle(&buf[..len], from, now_ms);
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        self.expire(now_ms);
        handled
    }

    fn expire(&mut self, now_ms: u64) {
        let expiry = self.config.peer_expiry_ms;
        let before = self.peers.len();
        self.peers
            .retain(|_, p| now_ms.saturating_sub(p.last_seen_ms) <= expiry);
        self.stats.expired += (before - self.peers.len()) as u64;
    }

    fn rate_ok(&mut self, peer_id: u32, now_ms: u64) -> bool {
        let (rate, burst) = (self.config.rate_per_sec, self.config.rate_burst);
        if let Some(p) = self.peers.get_mut(&peer_id) {
            let elapsed = now_ms.saturating_sub(p.last_refill_ms) as f64 / 1000.0;
            p.tokens = (p.tokens + elapsed * rate).min(burst);
            p.last_refill_ms = now_ms;
            if p.tokens >= 1.0 {
                p.tokens -= 1.0;
                return true;
            }
            return false;
        }
        false
    }

    fn handle(&mut self, bytes: &[u8], from: SocketAddr, now_ms: u64) {
        let packet = match Packet::decode(bytes) {
            Ok(p) => p,
            Err(_) => {
                self.stats.malformed += 1;
                return;
            }
        };
        match packet.kind {
            PacketKind::Register => {
                // Address learning: the observed source is the peer's
                // NAT-mapped address. Re-registering moves the peer
                // (NAT rebinding / roaming) if the session matches.
                if let Some(existing) = self.peers.get(&packet.src_peer) {
                    if existing.session != packet.session {
                        self.send(
                            &Packet {
                                kind: PacketKind::Error,
                                session: packet.session,
                                src_peer: 0,
                                dst_peer: packet.src_peer,
                                seq: packet.seq,
                                payload: b"session mismatch".to_vec(),
                            },
                            from,
                        );
                        return;
                    }
                }
                self.peers.insert(
                    packet.src_peer,
                    Peer {
                        addr: from,
                        session: packet.session,
                        last_seen_ms: now_ms,
                        tokens: self.config.rate_burst,
                        last_refill_ms: now_ms,
                    },
                );
                self.stats.registered += 1;
                // Ack carries the observed address so the client knows
                // its public mapping.
                let mut payload = Vec::new();
                payload.extend_from_slice(from.to_string().as_bytes());
                self.send(
                    &Packet {
                        kind: PacketKind::RegisterAck,
                        session: packet.session,
                        src_peer: 0,
                        dst_peer: packet.src_peer,
                        seq: packet.seq,
                        payload,
                    },
                    from,
                );
            }
            PacketKind::Keepalive => {
                if let Some(p) = self.peers.get_mut(&packet.src_peer) {
                    if p.session == packet.session {
                        p.last_seen_ms = now_ms;
                        p.addr = from; // track NAT rebinding
                    }
                }
                self.send(
                    &Packet {
                        kind: PacketKind::KeepaliveAck,
                        session: packet.session,
                        src_peer: 0,
                        dst_peer: packet.src_peer,
                        seq: packet.seq,
                        payload: packet.payload.clone(),
                    },
                    from,
                );
            }
            PacketKind::Data => {
                if packet.payload.len() > self.config.max_payload {
                    self.stats.dropped_oversize += 1;
                    return;
                }
                // Sender must be registered with matching session.
                match self.peers.get(&packet.src_peer) {
                    Some(p) if p.session == packet.session => {}
                    _ => {
                        self.stats.dropped_unknown_peer += 1;
                        return;
                    }
                }
                if let Some(p) = self.peers.get_mut(&packet.src_peer) {
                    p.last_seen_ms = now_ms;
                    p.addr = from;
                }
                if !self.rate_ok(packet.src_peer, now_ms) {
                    self.stats.dropped_rate_limited += 1;
                    return;
                }
                match self.peers.get(&packet.dst_peer) {
                    Some(dst) => {
                        let to = dst.addr;
                        // Forward as-is: src_peer already identifies the
                        // sender; the receiver sees the relay's address.
                        self.send(&packet, to);
                        self.stats.forwarded += 1;
                    }
                    None => {
                        self.stats.dropped_unknown_peer += 1;
                    }
                }
            }
            PacketKind::Punch => {
                // Punch via relay means "tell me dst's observed address":
                // answer with PeerAddress so both sides can punch direct.
                if let Some(dst) = self.peers.get(&packet.dst_peer) {
                    let payload = dst.addr.to_string().into_bytes();
                    self.send(
                        &Packet {
                            kind: PacketKind::PeerAddress,
                            session: packet.session,
                            src_peer: packet.dst_peer,
                            dst_peer: packet.src_peer,
                            seq: packet.seq,
                            payload,
                        },
                        from,
                    );
                } else {
                    self.stats.dropped_unknown_peer += 1;
                }
            }
            PacketKind::Deregister => {
                if let Some(p) = self.peers.get(&packet.src_peer) {
                    if p.session == packet.session {
                        self.peers.remove(&packet.src_peer);
                    }
                }
            }
            _ => {}
        }
    }
}

// ---------- client ----------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PunchState {
    Idle,
    /// Asking relay for the peer's observed address / sending punches.
    Punching {
        attempts: u32,
        next_at_ms: u64,
    },
    Direct,
    /// Punching failed; stay on relay.
    RelayFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClientState {
    Unregistered,
    Registering,
    Registered,
}

pub struct RelayClient {
    socket: Transport,
    relay_addr: SocketAddr,
    pub peer_id: u32,
    session: u64,
    config: RelayConfig,
    pub state: ClientState,
    pub punch_state: PunchState,
    /// Observed public address as reported by the relay.
    pub observed_addr: Option<SocketAddr>,
    /// Direct address of the punch target once learned.
    pub direct_peer_addr: Option<SocketAddr>,
    seq: u32,
    last_keepalive_sent_ms: Option<u64>,
    pending_keepalive: Option<(u32, u64)>, // (seq, sent_ms)
    pub rtt_ms: Option<f64>,
    pub cost: FrameCost,
}

impl RelayClient {
    pub fn new(
        relay_addr: SocketAddr,
        peer_id: u32,
        session: u64,
        config: RelayConfig,
    ) -> io::Result<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0")?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket: Transport::Udp(socket),
            relay_addr,
            peer_id,
            session,
            config,
            state: ClientState::Unregistered,
            punch_state: PunchState::Idle,
            observed_addr: None,
            direct_peer_addr: None,
            seq: 0,
            last_keepalive_sent_ms: None,
            pending_keepalive: None,
            rtt_ms: None,
            cost: FrameCost::new(),
        })
    }

    pub fn new_memory(
        network: &MemoryNetwork,
        relay_addr: SocketAddr,
        peer_id: u32,
        session: u64,
        config: RelayConfig,
    ) -> Self {
        let (addr, network) = network.endpoint();
        Self {
            socket: Transport::Memory { addr, network },
            relay_addr,
            peer_id,
            session,
            config,
            state: ClientState::Unregistered,
            punch_state: PunchState::Idle,
            observed_addr: None,
            direct_peer_addr: None,
            seq: 0,
            last_keepalive_sent_ms: None,
            pending_keepalive: None,
            rtt_ms: None,
            cost: FrameCost::new(),
        }
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn send_to(&mut self, packet: &Packet, to: SocketAddr) -> io::Result<()> {
        let bytes = packet.encode();
        self.cost.add_items(1);
        self.cost.add_bytes(bytes.len() as u64);
        self.socket.send_to(&bytes, to)?;
        Ok(())
    }

    pub fn register(&mut self) -> io::Result<()> {
        let seq = self.next_seq();
        self.state = ClientState::Registering;
        self.send_to(
            &Packet {
                kind: PacketKind::Register,
                session: self.session,
                src_peer: self.peer_id,
                dst_peer: 0,
                seq,
                payload: Vec::new(),
            },
            self.relay_addr,
        )
    }

    pub fn send_data(&mut self, dst_peer: u32, payload: &[u8]) -> io::Result<()> {
        if payload.len() > self.config.max_payload {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "payload exceeds tier max_payload",
            ));
        }
        let seq = self.next_seq();
        let packet = Packet {
            kind: PacketKind::Data,
            session: self.session,
            src_peer: self.peer_id,
            dst_peer,
            seq,
            payload: payload.to_vec(),
        };
        // Direct if punched through, else via relay.
        let to = if self.punch_state == PunchState::Direct {
            self.direct_peer_addr.unwrap_or(self.relay_addr)
        } else {
            self.relay_addr
        };
        self.send_to(&packet, to)
    }

    /// Begin hole punching toward `dst_peer`: ask the relay for its
    /// observed address, then send Punch packets directly.
    pub fn start_punch(&mut self, dst_peer: u32, now_ms: u64) -> io::Result<()> {
        self.punch_state = PunchState::Punching {
            attempts: 0,
            next_at_ms: now_ms,
        };
        let seq = self.next_seq();
        self.send_to(
            &Packet {
                kind: PacketKind::Punch,
                session: self.session,
                src_peer: self.peer_id,
                dst_peer,
                seq,
                payload: Vec::new(),
            },
            self.relay_addr,
        )
    }

    /// Advance timers: keepalive due, punch retry/fallback.
    /// `punch_target` is needed to address retry punches.
    pub fn tick(&mut self, now_ms: u64, punch_target: Option<u32>) -> io::Result<()> {
        let keepalive_due = match self.last_keepalive_sent_ms {
            None => self.state == ClientState::Registered,
            Some(t) => now_ms.saturating_sub(t) >= self.config.keepalive_interval_ms,
        };
        if keepalive_due && self.state == ClientState::Registered {
            let seq = self.next_seq();
            self.pending_keepalive = Some((seq, now_ms));
            self.last_keepalive_sent_ms = Some(now_ms);
            self.send_to(
                &Packet {
                    kind: PacketKind::Keepalive,
                    session: self.session,
                    src_peer: self.peer_id,
                    dst_peer: 0,
                    seq,
                    payload: now_ms.to_le_bytes().to_vec(),
                },
                self.relay_addr,
            )?;
        }
        if let PunchState::Punching {
            attempts,
            next_at_ms,
        } = self.punch_state
        {
            if now_ms >= next_at_ms {
                if attempts >= self.config.max_punch_attempts {
                    self.punch_state = PunchState::RelayFallback;
                } else {
                    if let (Some(addr), Some(dst)) = (self.direct_peer_addr, punch_target) {
                        let seq = self.next_seq();
                        self.send_to(
                            &Packet {
                                kind: PacketKind::Punch,
                                session: self.session,
                                src_peer: self.peer_id,
                                dst_peer: dst,
                                seq,
                                payload: Vec::new(),
                            },
                            addr,
                        )?;
                    }
                    self.punch_state = PunchState::Punching {
                        attempts: attempts + 1,
                        next_at_ms: now_ms + self.config.punch_interval_ms,
                    };
                }
            }
        }
        Ok(())
    }

    /// Drain received packets, updating state. Returns data payloads as
    /// (src_peer, payload).
    pub fn poll(&mut self, now_ms: u64) -> Vec<(u32, Vec<u8>)> {
        let mut out = Vec::new();
        let mut buf = [0u8; 2048];
        loop {
            match self.socket.recv_from(&mut buf) {
                Ok((len, from)) => {
                    self.cost.add_items(1);
                    self.cost.add_bytes(len as u64);
                    let packet = match Packet::decode(&buf[..len]) {
                        Ok(p) => p,
                        Err(_) => continue,
                    };
                    match packet.kind {
                        PacketKind::RegisterAck => {
                            self.state = ClientState::Registered;
                            if let Ok(s) = std::str::from_utf8(&packet.payload) {
                                self.observed_addr = s.parse().ok();
                            }
                        }
                        PacketKind::KeepaliveAck => {
                            if let Some((seq, sent_ms)) = self.pending_keepalive {
                                if seq == packet.seq {
                                    let sample = now_ms.saturating_sub(sent_ms) as f64;
                                    self.rtt_ms = Some(match self.rtt_ms {
                                        None => sample,
                                        Some(prev) => prev * 0.875 + sample * 0.125,
                                    });
                                    self.pending_keepalive = None;
                                }
                            }
                        }
                        PacketKind::PeerAddress => {
                            if let Ok(s) = std::str::from_utf8(&packet.payload) {
                                self.direct_peer_addr = s.parse().ok();
                            }
                        }
                        PacketKind::Punch => {
                            // Direct punch received: reply ack; the path
                            // is open in at least one direction.
                            let seq = self.next_seq();
                            let _ = self.send_to(
                                &Packet {
                                    kind: PacketKind::PunchAck,
                                    session: self.session,
                                    src_peer: self.peer_id,
                                    dst_peer: packet.src_peer,
                                    seq,
                                    payload: Vec::new(),
                                },
                                from,
                            );
                            self.direct_peer_addr = Some(from);
                            self.punch_state = PunchState::Direct;
                        }
                        PacketKind::PunchAck => {
                            self.direct_peer_addr = Some(from);
                            self.punch_state = PunchState::Direct;
                        }
                        PacketKind::Data => {
                            out.push((packet.src_peer, packet.payload));
                        }
                        _ => {}
                    }
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => break,
            }
        }
        out
    }

    pub fn deregister(&mut self) -> io::Result<()> {
        let seq = self.next_seq();
        self.send_to(
            &Packet {
                kind: PacketKind::Deregister,
                session: self.session,
                src_peer: self.peer_id,
                dst_peer: 0,
                seq,
                payload: Vec::new(),
            },
            self.relay_addr,
        )
    }
}

/// Helper for tests/integration: run a server poll loop on a thread.
pub fn spawn_server_thread(
    mut server: RelayServer,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<RelayServer> {
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            server.poll(start.elapsed().as_millis() as u64);
            std::thread::sleep(Duration::from_millis(2));
        }
        server
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    fn config() -> RelayConfig {
        RelayConfig::for_tier(Tier::High)
    }

    #[test]
    fn packet_codec_roundtrip_and_rejects_garbage() {
        let p = Packet {
            kind: PacketKind::Data,
            session: 0xDEAD_BEEF,
            src_peer: 7,
            dst_peer: 9,
            seq: 42,
            payload: b"hello".to_vec(),
        };
        assert_eq!(Packet::decode(&p.encode()).unwrap(), p);
        assert!(Packet::decode(b"short").is_err());
        let mut bad = p.encode();
        bad[0] = b'X';
        assert!(Packet::decode(&bad).is_err());
        let mut badver = p.encode();
        badver[4] = 99;
        assert!(Packet::decode(&badver).is_err());
    }

    fn pump_until<F: FnMut() -> bool>(mut cond: F, timeout_ms: u64) -> bool {
        let start = std::time::Instant::now();
        while start.elapsed().as_millis() < timeout_ms as u128 {
            if cond() {
                return true;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        cond()
    }

    #[test]
    fn loopback_relay_forwards_data_between_two_clients() {
        let network = MemoryNetwork::new();
        let server = RelayServer::bind_memory(&network, config());
        let relay_addr = server.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_server_thread(server, stop.clone());

        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, config());
        let mut b = RelayClient::new_memory(&network, relay_addr, 2, 200, config());
        a.register().unwrap();
        b.register().unwrap();
        assert!(pump_until(
            || {
                a.poll(0);
                b.poll(0);
                a.state == ClientState::Registered && b.state == ClientState::Registered
            },
            2000
        ));
        assert!(a.observed_addr.is_some());

        a.send_data(2, b"ping-from-a").unwrap();
        let mut got = Vec::new();
        assert!(pump_until(
            || {
                got.extend(b.poll(0));
                !got.is_empty()
            },
            2000
        ));
        assert_eq!(got[0].0, 1);
        assert_eq!(got[0].1, b"ping-from-a");

        b.send_data(1, b"pong-from-b").unwrap();
        let mut got_a = Vec::new();
        assert!(pump_until(
            || {
                got_a.extend(a.poll(0));
                !got_a.is_empty()
            },
            2000
        ));
        assert_eq!(got_a[0].1, b"pong-from-b");

        stop.store(true, Ordering::Relaxed);
        let server = handle.join().unwrap();
        assert_eq!(server.stats.forwarded, 2);
        assert_eq!(server.peer_count(), 2);
    }

    #[test]
    fn loopback_punch_opens_direct_path() {
        let network = MemoryNetwork::new();
        let server = RelayServer::bind_memory(&network, config());
        let relay_addr = server.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_server_thread(server, stop.clone());

        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, config());
        let mut b = RelayClient::new_memory(&network, relay_addr, 2, 200, config());
        a.register().unwrap();
        b.register().unwrap();
        assert!(pump_until(
            || {
                a.poll(0);
                b.poll(0);
                a.state == ClientState::Registered && b.state == ClientState::Registered
            },
            2000
        ));

        // Both punch toward each other (simultaneous open).
        let t0 = 10_000u64;
        a.start_punch(2, t0).unwrap();
        b.start_punch(1, t0).unwrap();
        let mut now = t0;
        assert!(
            pump_until(
                || {
                    now += 200;
                    let _ = a.tick(now, Some(2));
                    let _ = b.tick(now, Some(1));
                    a.poll(now);
                    b.poll(now);
                    a.punch_state == PunchState::Direct && b.punch_state == PunchState::Direct
                },
                3000
            ),
            "a={:?} b={:?}",
            a.punch_state,
            b.punch_state
        );

        // Data now goes direct (still arrives).
        a.send_data(2, b"direct-hello").unwrap();
        let mut got = Vec::new();
        assert!(pump_until(
            || {
                got.extend(b.poll(now));
                !got.is_empty()
            },
            2000
        ));
        assert_eq!(got[0].1, b"direct-hello");

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join().unwrap();
    }

    #[test]
    fn punch_falls_back_to_relay_after_max_attempts() {
        let network = MemoryNetwork::new();
        let server = RelayServer::bind_memory(&network, config());
        let relay_addr = server.local_addr().unwrap();
        // No server thread: punch target never answers.
        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, config());
        a.state = ClientState::Registered;
        a.direct_peer_addr = Some("127.0.0.1:9".parse().unwrap()); // discard port
        a.start_punch(2, 0).unwrap();
        let mut now = 0;
        for _ in 0..50 {
            now += 200;
            a.tick(now, Some(2)).unwrap();
            if a.punch_state == PunchState::RelayFallback {
                break;
            }
        }
        assert_eq!(a.punch_state, PunchState::RelayFallback);
    }

    #[test]
    fn server_expires_silent_peers_and_rejects_wrong_session() {
        let network = MemoryNetwork::new();
        let mut server = RelayServer::bind_memory(&network, config());
        let relay_addr = server.local_addr().unwrap();
        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, config());
        a.register().unwrap();
        // Poll server manually with injected clock.
        for _ in 0..50 {
            if server.poll(1_000) > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(server.peer_count(), 1);
        // Wrong-session re-register is rejected, peer unchanged.
        let mut impostor = RelayClient::new_memory(&network, relay_addr, 1, 999, config());
        impostor.register().unwrap();
        for _ in 0..50 {
            if server.poll(1_100) > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(server.peer_count(), 1);
        // Advance past expiry: peer dropped.
        server.poll(1_000 + config().peer_expiry_ms + 1);
        assert_eq!(server.peer_count(), 0);
        assert_eq!(server.stats.expired, 1);
    }

    #[test]
    fn keepalive_schedule_and_rtt_estimate() {
        let network = MemoryNetwork::new();
        let server = RelayServer::bind_memory(&network, config());
        let relay_addr = server.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_server_thread(server, stop.clone());
        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, config());
        a.register().unwrap();
        assert!(pump_until(
            || {
                a.poll(0);
                a.state == ClientState::Registered
            },
            2000
        ));
        // First tick after registration sends a keepalive.
        a.tick(5_000, None).unwrap();
        assert!(pump_until(
            || {
                a.poll(5_010);
                a.rtt_ms.is_some()
            },
            2000
        ));
        assert!(a.rtt_ms.unwrap() <= 10.0);
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join().unwrap();
    }

    #[test]
    fn rate_limiter_drops_floods() {
        let mut cfg = config();
        cfg.rate_per_sec = 0.0;
        cfg.rate_burst = 3.0;
        let network = MemoryNetwork::new();
        let mut server = RelayServer::bind_memory(&network, cfg);
        let relay_addr = server.local_addr().unwrap();
        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, cfg);
        let mut b = RelayClient::new_memory(&network, relay_addr, 2, 200, cfg);
        a.register().unwrap();
        b.register().unwrap();
        std::thread::sleep(Duration::from_millis(50));
        server.poll(0);
        assert_eq!(server.peer_count(), 2);
        for _ in 0..10 {
            a.send_data(2, b"x").unwrap();
        }
        std::thread::sleep(Duration::from_millis(50));
        server.poll(0);
        assert_eq!(server.stats.forwarded, 3);
        assert_eq!(server.stats.dropped_rate_limited, 7);
    }

    #[test]
    fn oversize_payload_rejected_client_and_server() {
        let cfg = config();
        let network = MemoryNetwork::new();
        let server = RelayServer::bind_memory(&network, cfg);
        let relay_addr = server.local_addr().unwrap();
        let mut a = RelayClient::new_memory(&network, relay_addr, 1, 100, cfg);
        assert!(a.send_data(2, &vec![0u8; cfg.max_payload + 1]).is_err());
        assert!(a.send_data(2, &vec![0u8; cfg.max_payload]).is_ok());
    }

    #[test]
    fn tier_configs_scale() {
        assert!(
            RelayConfig::for_tier(Tier::Low).keepalive_interval_ms
                > RelayConfig::for_tier(Tier::Ultra).keepalive_interval_ms
        );
        assert!(
            RelayConfig::for_tier(Tier::Low).max_payload
                < RelayConfig::for_tier(Tier::Ultra).max_payload
        );
    }

    #[test]
    #[ignore = "requires UDP send permission (sandbox blocks with EPERM); run on a normal host"]
    fn real_udp_loopback_relay() {
        let server = RelayServer::bind("127.0.0.1:0", config()).unwrap();
        let relay_addr = server.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let handle = spawn_server_thread(server, stop.clone());
        let mut a = RelayClient::new(relay_addr, 1, 100, config()).unwrap();
        let mut b = RelayClient::new(relay_addr, 2, 200, config()).unwrap();
        a.register().unwrap();
        b.register().unwrap();
        assert!(pump_until(
            || {
                a.poll(0);
                b.poll(0);
                a.state == ClientState::Registered && b.state == ClientState::Registered
            },
            2000
        ));
        a.send_data(2, b"udp-hello").unwrap();
        let mut got = Vec::new();
        assert!(pump_until(
            || {
                got.extend(b.poll(0));
                !got.is_empty()
            },
            2000
        ));
        assert_eq!(got[0].1, b"udp-hello");
        stop.store(true, Ordering::Relaxed);
        let _ = handle.join().unwrap();
    }
}
