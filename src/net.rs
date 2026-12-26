//! Multiplayer networking (engine completion, 2026-12-25).
//!
//! Real transport, zero dependencies (std::net): UDP primary
//! (unreliable snapshots + a reliable-ordered control channel
//! with ack/resend), TCP alternative sharing the same packet
//! codec (length-prefixed). Entity replication: the host is
//! authoritative for the session (seed, start), every peer
//! replicates its player entity in snapshots at a fixed rate;
//! receivers interpolate remote entities from a snapshot buffer
//! with a small delay (standard snapshot interpolation, no
//! extrapolation beyond holding the last state).
//!
//! Honest limits, labeled everywhere they surface: LAN / direct
//! address only. The session code encodes the host's IP:port —
//! there is NO NAT traversal, NO relay, NO internet matchmaking
//! (that needs hosted infrastructure SevynOS does not run
//! today). Joining across the internet works only if the host
//! port is reachable (port-forward / same LAN / VPN/tailnet).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::time::{Duration, Instant};

pub const NET_MAGIC: u32 = 0x5345_564e; // "SEVN"
pub const NET_VERSION: u16 = 1;
pub const DEFAULT_PORT: u16 = 47921;
pub const MAX_PACKET: usize = 1200; // stay under typical MTU
pub const SNAPSHOT_HZ: f32 = 20.0;
pub const INTERP_DELAY: f32 = 0.12; // seconds behind newest snapshot

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgKind {
    Hello = 1,    // reliable: join request (name)
    Welcome = 2,  // reliable: peer id + seed + host name
    Start = 3,    // reliable: race start (seed, countdown)
    Snapshot = 4, // unreliable: replicated entities
    Input = 5,    // unreliable: client input to host (optional sync)
    Leave = 6,    // reliable: goodbye
    Ping = 7,     // unreliable: RTT probe (echoed as Pong)
    Pong = 8,
    Ack = 9, // reliable-channel acknowledgement
}

impl MsgKind {
    fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            1 => MsgKind::Hello,
            2 => MsgKind::Welcome,
            3 => MsgKind::Start,
            4 => MsgKind::Snapshot,
            5 => MsgKind::Input,
            6 => MsgKind::Leave,
            7 => MsgKind::Ping,
            8 => MsgKind::Pong,
            9 => MsgKind::Ack,
            _ => return None,
        })
    }
    pub fn reliable(&self) -> bool {
        matches!(
            self,
            MsgKind::Hello | MsgKind::Welcome | MsgKind::Start | MsgKind::Leave
        )
    }
}

/// One replicated entity. Runner player fields ride `custom`
/// (lane x, height y, distance, score, anim clip/time packed
/// by the game); position/rotation are the generic transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetEntity {
    pub id: u32,
    pub kind: u16,
    pub pos: [f32; 3],
    pub rot_y: f32,
    pub custom: [f32; 4],
}

impl NetEntity {
    pub const BYTES: usize = 4 + 2 + 2 + 12 + 4 + 16;
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.id.to_le_bytes());
        out.extend_from_slice(&self.kind.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        for f in self.pos {
            out.extend_from_slice(&f.to_le_bytes());
        }
        out.extend_from_slice(&self.rot_y.to_le_bytes());
        for f in self.custom {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    fn read(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < Self::BYTES {
            return None;
        }
        let f32at = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        Some(NetEntity {
            id: u32::from_le_bytes(bytes[0..4].try_into().unwrap()),
            kind: u16::from_le_bytes(bytes[4..6].try_into().unwrap()),
            pos: [f32at(8), f32at(12), f32at(16)],
            rot_y: f32at(20),
            custom: [f32at(24), f32at(28), f32at(32), f32at(36)],
        })
    }
    pub fn lerp(&self, other: &NetEntity, f: f32) -> NetEntity {
        let mut out = *other;
        for i in 0..3 {
            out.pos[i] = self.pos[i] + (other.pos[i] - self.pos[i]) * f;
        }
        // Shortest-arc angle lerp.
        let mut d = other.rot_y - self.rot_y;
        while d > std::f32::consts::PI {
            d -= std::f32::consts::TAU;
        }
        while d < -std::f32::consts::PI {
            d += std::f32::consts::TAU;
        }
        out.rot_y = self.rot_y + d * f;
        for i in 0..4 {
            out.custom[i] = self.custom[i] + (other.custom[i] - self.custom[i]) * f;
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Packet {
    pub kind: MsgKind,
    /// Reliable sequence (0 for unreliable).
    pub seq: u32,
    /// Sender's session tick (snapshot ordering).
    pub tick: u32,
    pub payload: Vec<u8>,
}

const HEADER: usize = 4 + 2 + 1 + 1 + 4 + 4;

impl Packet {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER + self.payload.len());
        out.extend_from_slice(&NET_MAGIC.to_le_bytes());
        out.extend_from_slice(&NET_VERSION.to_le_bytes());
        out.push(self.kind as u8);
        out.push(0);
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }
    pub fn decode(bytes: &[u8]) -> Option<Packet> {
        if bytes.len() < HEADER || bytes.len() > MAX_PACKET + HEADER {
            return None;
        }
        if u32::from_le_bytes(bytes[0..4].try_into().unwrap()) != NET_MAGIC {
            return None;
        }
        if u16::from_le_bytes(bytes[4..6].try_into().unwrap()) != NET_VERSION {
            return None;
        }
        Some(Packet {
            kind: MsgKind::from_u8(bytes[6])?,
            seq: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            tick: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            payload: bytes[HEADER..].to_vec(),
        })
    }
}

// Payload builders/parsers (shared with the TS mirror).

pub fn payload_hello(name: &str) -> Vec<u8> {
    name.as_bytes()[..name.len().min(48)].to_vec()
}

pub fn payload_welcome(peer_id: u32, seed: u32, host_name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&peer_id.to_le_bytes());
    out.extend_from_slice(&seed.to_le_bytes());
    out.extend_from_slice(&host_name.as_bytes()[..host_name.len().min(48)]);
    out
}

pub fn parse_welcome(payload: &[u8]) -> Option<(u32, u32, String)> {
    if payload.len() < 8 {
        return None;
    }
    Some((
        u32::from_le_bytes(payload[0..4].try_into().unwrap()),
        u32::from_le_bytes(payload[4..8].try_into().unwrap()),
        String::from_utf8_lossy(&payload[8..]).into_owned(),
    ))
}

pub fn payload_snapshot(entities: &[NetEntity]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + entities.len() * NetEntity::BYTES);
    out.extend_from_slice(&(entities.len() as u16).to_le_bytes());
    for e in entities {
        e.write(&mut out);
    }
    out
}

pub fn parse_snapshot(payload: &[u8]) -> Vec<NetEntity> {
    if payload.len() < 2 {
        return Vec::new();
    }
    let count = u16::from_le_bytes(payload[0..2].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let at = 2 + i * NetEntity::BYTES;
        match payload
            .get(at..at + NetEntity::BYTES)
            .and_then(NetEntity::read)
        {
            Some(e) => out.push(e),
            None => break,
        }
    }
    out
}

/// Session code: base36 of (ipv4 << 16 | port), grouped for
/// reading aloud ("K7QX-3M9P"). LAN/direct only — the code IS
/// the address, no directory service behind it.
pub fn session_code(addr: SocketAddr) -> Option<String> {
    let std::net::IpAddr::V4(ip) = addr.ip() else {
        return None;
    };
    let value = ((u32::from(ip) as u64) << 16) | addr.port() as u64;
    const DIGITS: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ"; // no I/L/O/U
    let mut n = value;
    let mut chars = Vec::new();
    loop {
        chars.push(DIGITS[(n % 32) as usize] as char);
        n /= 32;
        if n == 0 {
            break;
        }
    }
    while chars.len() < 10 {
        chars.push('0');
    }
    chars.reverse();
    let s: String = chars.into_iter().collect();
    Some(format!("{}-{}", &s[..5], &s[5..]))
}

pub fn parse_session_code(code: &str) -> Option<SocketAddr> {
    const DIGITS: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";
    let cleaned: String = code
        .chars()
        .filter(|c| *c != '-' && !c.is_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    if cleaned.is_empty() || cleaned.len() > 10 {
        return None;
    }
    let mut value: u64 = 0;
    for c in cleaned.chars() {
        let digit = DIGITS.iter().position(|&d| d as char == c)? as u64;
        value = value.checked_mul(32)?.checked_add(digit)?;
    }
    let port = (value & 0xffff) as u16;
    let ip = std::net::Ipv4Addr::from((value >> 16) as u32);
    if port == 0 {
        return None;
    }
    Some(SocketAddr::from((ip, port)))
}

/// Snapshot interpolation buffer for remote entities.
#[derive(Clone, Debug, Default)]
pub struct InterpBuffer {
    /// (receive_time_secs, tick, entities), oldest first.
    snapshots: Vec<(f32, u32, Vec<NetEntity>)>,
}

impl InterpBuffer {
    pub fn push(&mut self, now: f32, tick: u32, entities: Vec<NetEntity>) {
        if let Some((_, last_tick, _)) = self.snapshots.last() {
            if tick <= *last_tick {
                return; // stale / out-of-order snapshot
            }
        }
        self.snapshots.push((now, tick, entities));
        while self.snapshots.len() > 32 {
            self.snapshots.remove(0);
        }
    }

    /// Interpolated entities at render time `now` (delayed by
    /// INTERP_DELAY behind the newest snapshot). Holds the
    /// newest state when the buffer runs dry — never
    /// extrapolates into invented positions.
    pub fn sample(&self, now: f32) -> Vec<NetEntity> {
        let Some((newest_at, _, newest)) = self.snapshots.last() else {
            return Vec::new();
        };
        let target = (now - INTERP_DELAY).min(*newest_at);
        // Find bracketing snapshots.
        let mut before: Option<&(f32, u32, Vec<NetEntity>)> = None;
        let mut after: Option<&(f32, u32, Vec<NetEntity>)> = None;
        for snap in &self.snapshots {
            if snap.0 <= target {
                before = Some(snap);
            } else {
                after = Some(snap);
                break;
            }
        }
        match (before, after) {
            (Some(a), Some(b)) => {
                let span = (b.0 - a.0).max(1e-6);
                let f = ((target - a.0) / span).clamp(0.0, 1.0);
                b.2.iter()
                    .map(|e| match a.2.iter().find(|x| x.id == e.id) {
                        Some(prev) => prev.lerp(e, f),
                        None => *e,
                    })
                    .collect()
            }
            (Some(a), None) => a.2.clone(),
            _ => newest.clone(),
        }
    }

    pub fn clear(&mut self) {
        self.snapshots.clear();
    }
}

// ---------------------------------------------------------------------
// Transport + session
// ---------------------------------------------------------------------

enum Transport {
    Udp(UdpSocket),
    TcpHost(TcpListener),
    TcpPeer(TcpStream),
}

struct Peer {
    addr: SocketAddr,
    name: String,
    last_seen: Instant,
    /// Reliable packets awaiting ack: seq -> (packet, last_sent).
    unacked: HashMap<u32, (Packet, Instant)>,
    next_seq: u32,
    /// Highest reliable seq received (for duplicate drop + ack).
    recv_seq: u32,
    interp: InterpBuffer,
    rtt_ms: f32,
}

#[derive(Clone, Debug)]
pub enum NetEvent {
    PeerJoined {
        peer_id: u32,
        name: String,
    },
    PeerLeft {
        peer_id: u32,
    },
    /// Client side: host accepted us.
    Welcomed {
        peer_id: u32,
        seed: u32,
        host_name: String,
    },
    Started {
        seed: u32,
    },
    Snapshot {
        peer_id: u32,
        entities: Vec<NetEntity>,
    },
    Input {
        peer_id: u32,
        payload: Vec<u8>,
    },
}

pub struct NetSession {
    transport: Transport,
    pub is_host: bool,
    pub local_name: String,
    pub seed: u32,
    /// Our peer id (host = 0; clients get theirs from Welcome).
    pub peer_id: u32,
    peers: HashMap<u32, Peer>,
    next_peer_id: u32,
    /// Client side: the host peer (id 0) once joined.
    host_addr: Option<SocketAddr>,
    tick: u32,
    started: Instant,
    tcp_buffer: Vec<u8>,
    /// TCP host: accepted streams by peer id (peer.addr is the
    /// remote addr; streams live here).
    tcp_streams: HashMap<u32, TcpStream>,
    tcp_buffers: HashMap<u32, Vec<u8>>,
}

fn now_secs(started: Instant) -> f32 {
    started.elapsed().as_secs_f32()
}

impl NetSession {
    /// Host a session on `port` (0 = OS-chosen, for tests).
    /// Returns the session + the address peers join (LAN IP
    /// detection is the caller's job for the code display).
    pub fn host_udp(name: &str, port: u16, seed: u32) -> Result<Self, String> {
        let socket = UdpSocket::bind(("0.0.0.0", port))
            .map_err(|e| format!("net host bind :{port}: {e}"))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| format!("net host nonblocking: {e}"))?;
        Ok(Self::new(Transport::Udp(socket), true, name, seed))
    }

    pub fn host_tcp(name: &str, port: u16, seed: u32) -> Result<Self, String> {
        let listener = TcpListener::bind(("0.0.0.0", port))
            .map_err(|e| format!("net host tcp bind :{port}: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("net host tcp nonblocking: {e}"))?;
        Ok(Self::new(Transport::TcpHost(listener), true, name, seed))
    }

    pub fn join_udp(name: &str, host: SocketAddr) -> Result<Self, String> {
        let socket = UdpSocket::bind(("0.0.0.0", 0)).map_err(|e| format!("net join bind: {e}"))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| format!("net join nonblocking: {e}"))?;
        let mut session = Self::new(Transport::Udp(socket), false, name, 0);
        session.host_addr = Some(host);
        session.peers.insert(
            0,
            Peer {
                addr: host,
                name: String::new(),
                last_seen: Instant::now(),
                unacked: HashMap::new(),
                next_seq: 1,
                recv_seq: 0,
                interp: InterpBuffer::default(),
                rtt_ms: 0.0,
            },
        );
        session.send_reliable(0, MsgKind::Hello, payload_hello(name));
        Ok(session)
    }

    pub fn join_tcp(name: &str, host: SocketAddr) -> Result<Self, String> {
        let stream = TcpStream::connect_timeout(&host, Duration::from_secs(5))
            .map_err(|e| format!("net join tcp {host}: {e}"))?;
        stream
            .set_nonblocking(true)
            .map_err(|e| format!("net join tcp nonblocking: {e}"))?;
        let _ = stream.set_nodelay(true);
        let mut session = Self::new(Transport::TcpPeer(stream), false, name, 0);
        session.host_addr = Some(host);
        session.peers.insert(
            0,
            Peer {
                addr: host,
                name: String::new(),
                last_seen: Instant::now(),
                unacked: HashMap::new(),
                next_seq: 1,
                recv_seq: 0,
                interp: InterpBuffer::default(),
                rtt_ms: 0.0,
            },
        );
        session.send_reliable(0, MsgKind::Hello, payload_hello(name));
        Ok(session)
    }

    fn new(transport: Transport, is_host: bool, name: &str, seed: u32) -> Self {
        NetSession {
            transport,
            is_host,
            local_name: name.to_string(),
            seed,
            peer_id: 0,
            peers: HashMap::new(),
            next_peer_id: 1,
            host_addr: None,
            tick: 0,
            started: Instant::now(),
            tcp_buffer: Vec::new(),
            tcp_streams: HashMap::new(),
            tcp_buffers: HashMap::new(),
        }
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        match &self.transport {
            Transport::Udp(s) => s.local_addr().ok(),
            Transport::TcpHost(l) => l.local_addr().ok(),
            Transport::TcpPeer(s) => s.local_addr().ok(),
        }
    }

    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    pub fn peer_names(&self) -> Vec<(u32, String)> {
        let mut out: Vec<(u32, String)> = self
            .peers
            .iter()
            .map(|(id, p)| (*id, p.name.clone()))
            .collect();
        out.sort();
        out
    }

    pub fn peer_rtt_ms(&self, peer_id: u32) -> f32 {
        self.peers.get(&peer_id).map(|p| p.rtt_ms).unwrap_or(0.0)
    }

    fn send_raw(&mut self, peer_id: u32, packet: &Packet) {
        let bytes = packet.encode();
        match &self.transport {
            Transport::Udp(socket) => {
                if let Some(peer) = self.peers.get(&peer_id) {
                    let _ = socket.send_to(&bytes, peer.addr);
                }
            }
            Transport::TcpHost(_) => {
                if let Some(stream) = self.tcp_streams.get_mut(&peer_id) {
                    let mut frame = (bytes.len() as u32).to_le_bytes().to_vec();
                    frame.extend_from_slice(&bytes);
                    let _ = stream.write_all(&frame);
                }
            }
            Transport::TcpPeer(_) => {
                // Single stream; borrow split via raw pointer is
                // avoided by matching mutably below.
                if let Transport::TcpPeer(stream) = &mut self.transport {
                    let mut frame = (bytes.len() as u32).to_le_bytes().to_vec();
                    frame.extend_from_slice(&bytes);
                    let _ = stream.write_all(&frame);
                }
            }
        }
    }

    fn send_reliable(&mut self, peer_id: u32, kind: MsgKind, payload: Vec<u8>) {
        let seq = match self.peers.get_mut(&peer_id) {
            Some(peer) => {
                let seq = peer.next_seq;
                peer.next_seq += 1;
                seq
            }
            None => return,
        };
        let packet = Packet {
            kind,
            seq,
            tick: self.tick,
            payload,
        };
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.unacked.insert(seq, (packet.clone(), Instant::now()));
        }
        self.send_raw(peer_id, &packet);
    }

    fn send_unreliable(&mut self, peer_id: u32, kind: MsgKind, payload: Vec<u8>) {
        let packet = Packet {
            kind,
            seq: 0,
            tick: self.tick,
            payload,
        };
        self.send_raw(peer_id, &packet);
    }

    /// Host: tell everyone the race starts (reliable).
    pub fn broadcast_start(&mut self) {
        self.tick += 1;
        let ids: Vec<u32> = self.peers.keys().copied().collect();
        for id in ids {
            let mut payload = Vec::new();
            payload.extend_from_slice(&self.seed.to_le_bytes());
            self.send_reliable(id, MsgKind::Start, payload);
        }
    }

    /// Replicate our entities to every peer (unreliable, call
    /// at SNAPSHOT_HZ). Host relays client snapshots onward so
    /// every peer sees every ghost (star topology).
    pub fn broadcast_snapshot(&mut self, entities: &[NetEntity]) {
        self.tick += 1;
        let payload = payload_snapshot(entities);
        let ids: Vec<u32> = self.peers.keys().copied().collect();
        for id in ids {
            self.send_unreliable(id, MsgKind::Snapshot, payload.clone());
        }
    }

    pub fn send_input(&mut self, payload: Vec<u8>) {
        self.tick += 1;
        if self.is_host {
            let ids: Vec<u32> = self.peers.keys().copied().collect();
            for id in ids {
                self.send_unreliable(id, MsgKind::Input, payload.clone());
            }
        } else {
            self.send_unreliable(0, MsgKind::Input, payload);
        }
    }

    pub fn leave(&mut self) {
        let ids: Vec<u32> = self.peers.keys().copied().collect();
        for id in ids {
            self.send_reliable(id, MsgKind::Leave, Vec::new());
        }
    }

    /// Interpolated remote entities from one peer (ghost view).
    pub fn remote_entities(&self, peer_id: u32) -> Vec<NetEntity> {
        match self.peers.get(&peer_id) {
            Some(peer) => peer.interp.sample(now_secs(self.started)),
            None => Vec::new(),
        }
    }

    /// All peers' interpolated entities merged (host view of
    /// every ghost; client view = host-relayed set).
    pub fn all_remote_entities(&self) -> Vec<NetEntity> {
        let mut out = Vec::new();
        for id in self.peers.keys() {
            out.extend(self.remote_entities(*id));
        }
        out
    }

    /// Pump the transport: accept, receive, ack, resend, expire.
    /// Returns events since the last poll. Never blocks.
    pub fn poll(&mut self) -> Vec<NetEvent> {
        let mut events = Vec::new();
        // Accept TCP peers.
        if let Transport::TcpHost(listener) = &self.transport {
            loop {
                match listener.accept() {
                    Ok((stream, addr)) => {
                        let _ = stream.set_nonblocking(true);
                        let _ = stream.set_nodelay(true);
                        let id = self.next_peer_id;
                        self.next_peer_id += 1;
                        self.tcp_streams.insert(id, stream);
                        self.tcp_buffers.insert(id, Vec::new());
                        self.peers.insert(
                            id,
                            Peer {
                                addr,
                                name: String::new(),
                                last_seen: Instant::now(),
                                unacked: HashMap::new(),
                                next_seq: 1,
                                recv_seq: 0,
                                interp: InterpBuffer::default(),
                                rtt_ms: 0.0,
                            },
                        );
                    }
                    Err(_) => break,
                }
            }
        }
        // Receive.
        let mut received: Vec<(SocketAddr, Packet)> = Vec::new();
        match &self.transport {
            Transport::Udp(socket) => {
                let mut buf = [0u8; 2048];
                loop {
                    match socket.recv_from(&mut buf) {
                        Ok((n, addr)) => {
                            if let Some(packet) = Packet::decode(&buf[..n]) {
                                received.push((addr, packet));
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
            Transport::TcpHost(_) => {
                let ids: Vec<u32> = self.tcp_streams.keys().copied().collect();
                for id in ids {
                    let mut chunk = [0u8; 4096];
                    let read = match self.tcp_streams.get_mut(&id) {
                        Some(stream) => stream.read(&mut chunk),
                        None => continue,
                    };
                    match read {
                        Ok(0) => {
                            // Peer closed.
                            if let Some(peer) = self.peers.remove(&id) {
                                let _ = peer;
                                events.push(NetEvent::PeerLeft { peer_id: id });
                            }
                            self.tcp_streams.remove(&id);
                            self.tcp_buffers.remove(&id);
                        }
                        Ok(n) => {
                            let addr = self
                                .peers
                                .get(&id)
                                .map(|p| p.addr)
                                .unwrap_or_else(|| "0.0.0.0:0".parse().unwrap());
                            let buffer = self.tcp_buffers.entry(id).or_default();
                            buffer.extend_from_slice(&chunk[..n]);
                            for packet in drain_tcp_frames(buffer) {
                                received.push((addr, packet));
                            }
                        }
                        Err(_) => {}
                    }
                }
            }
            Transport::TcpPeer(_) => {
                let mut chunk = [0u8; 4096];
                let read = match &mut self.transport {
                    Transport::TcpPeer(stream) => stream.read(&mut chunk),
                    _ => unreachable!(),
                };
                if let Ok(n) = read {
                    if n > 0 {
                        self.tcp_buffer.extend_from_slice(&chunk[..n]);
                        let addr = self
                            .host_addr
                            .unwrap_or_else(|| "0.0.0.0:0".parse().unwrap());
                        let mut buffer = std::mem::take(&mut self.tcp_buffer);
                        for packet in drain_tcp_frames(&mut buffer) {
                            received.push((addr, packet));
                        }
                        self.tcp_buffer = buffer;
                    }
                }
            }
        }
        for (addr, packet) in received {
            self.handle_packet(addr, packet, &mut events);
        }
        // Resend unacked reliable packets (200ms), expire peers
        // silent for 10s (host side; clients keep trying).
        let now = Instant::now();
        let mut resend: Vec<(u32, Packet)> = Vec::new();
        let mut expired: Vec<u32> = Vec::new();
        for (id, peer) in self.peers.iter_mut() {
            for (packet, last_sent) in peer.unacked.values_mut() {
                if now.duration_since(*last_sent) > Duration::from_millis(200) {
                    *last_sent = now;
                    resend.push((*id, packet.clone()));
                }
            }
            if self.is_host && now.duration_since(peer.last_seen) > Duration::from_secs(10) {
                expired.push(*id);
            }
        }
        for (id, packet) in resend {
            self.send_raw(id, &packet);
        }
        for id in expired {
            self.peers.remove(&id);
            self.tcp_streams.remove(&id);
            self.tcp_buffers.remove(&id);
            events.push(NetEvent::PeerLeft { peer_id: id });
        }
        events
    }

    fn peer_id_for_addr(&self, addr: SocketAddr) -> Option<u32> {
        self.peers
            .iter()
            .find(|(_, p)| p.addr == addr)
            .map(|(id, _)| *id)
    }

    fn handle_packet(&mut self, addr: SocketAddr, packet: Packet, events: &mut Vec<NetEvent>) {
        // Host: a Hello from an unknown address creates the peer.
        if self.is_host && packet.kind == MsgKind::Hello && self.peer_id_for_addr(addr).is_none() {
            if matches!(self.transport, Transport::Udp(_)) {
                let id = self.next_peer_id;
                self.next_peer_id += 1;
                self.peers.insert(
                    id,
                    Peer {
                        addr,
                        name: String::new(),
                        last_seen: Instant::now(),
                        unacked: HashMap::new(),
                        next_seq: 1,
                        recv_seq: 0,
                        interp: InterpBuffer::default(),
                        rtt_ms: 0.0,
                    },
                );
            }
        }
        let Some(peer_id) = self.peer_id_for_addr(addr) else {
            return;
        };
        if let Some(peer) = self.peers.get_mut(&peer_id) {
            peer.last_seen = Instant::now();
        }
        // Reliable channel: ack + duplicate drop.
        if packet.kind.reliable() && packet.seq > 0 {
            let duplicate = match self.peers.get_mut(&peer_id) {
                Some(peer) => {
                    if packet.seq <= peer.recv_seq {
                        true
                    } else {
                        peer.recv_seq = packet.seq;
                        false
                    }
                }
                None => return,
            };
            let ack = Packet {
                kind: MsgKind::Ack,
                seq: packet.seq,
                tick: self.tick,
                payload: Vec::new(),
            };
            self.send_raw(peer_id, &ack);
            if duplicate {
                return;
            }
        }
        match packet.kind {
            MsgKind::Ack => {
                if let Some(peer) = self.peers.get_mut(&peer_id) {
                    peer.unacked.remove(&packet.seq);
                }
            }
            MsgKind::Hello => {
                let name = String::from_utf8_lossy(&packet.payload).into_owned();
                if let Some(peer) = self.peers.get_mut(&peer_id) {
                    peer.name = name.clone();
                }
                if self.is_host {
                    let welcome = payload_welcome(peer_id, self.seed, &self.local_name.clone());
                    self.send_reliable(peer_id, MsgKind::Welcome, welcome);
                    events.push(NetEvent::PeerJoined { peer_id, name });
                }
            }
            MsgKind::Welcome => {
                if let Some((peer_id_assigned, seed, host_name)) = parse_welcome(&packet.payload) {
                    self.peer_id = peer_id_assigned;
                    self.seed = seed;
                    if let Some(peer) = self.peers.get_mut(&0) {
                        peer.name = host_name.clone();
                    }
                    events.push(NetEvent::Welcomed {
                        peer_id: peer_id_assigned,
                        seed,
                        host_name,
                    });
                }
            }
            MsgKind::Start => {
                if packet.payload.len() >= 4 {
                    let seed = u32::from_le_bytes(packet.payload[0..4].try_into().unwrap());
                    self.seed = seed;
                    events.push(NetEvent::Started { seed });
                }
            }
            MsgKind::Snapshot => {
                let entities = parse_snapshot(&packet.payload);
                let now = now_secs(self.started);
                if let Some(peer) = self.peers.get_mut(&peer_id) {
                    peer.interp.push(now, packet.tick, entities.clone());
                }
                // Host relay: forward client snapshots to the
                // other clients so every ghost is visible to all.
                if self.is_host {
                    let others: Vec<u32> = self
                        .peers
                        .keys()
                        .copied()
                        .filter(|id| *id != peer_id)
                        .collect();
                    for id in others {
                        self.send_unreliable(id, MsgKind::Snapshot, payload_snapshot(&entities));
                    }
                }
                events.push(NetEvent::Snapshot { peer_id, entities });
            }
            MsgKind::Input => {
                events.push(NetEvent::Input {
                    peer_id,
                    payload: packet.payload.clone(),
                });
            }
            MsgKind::Leave => {
                self.peers.remove(&peer_id);
                self.tcp_streams.remove(&peer_id);
                self.tcp_buffers.remove(&peer_id);
                events.push(NetEvent::PeerLeft { peer_id });
            }
            MsgKind::Ping => {
                self.send_unreliable(peer_id, MsgKind::Pong, packet.payload.clone());
            }
            MsgKind::Pong => {
                if packet.payload.len() >= 8 {
                    let sent_ms = u64::from_le_bytes(packet.payload[0..8].try_into().unwrap());
                    let now_ms = self.started.elapsed().as_millis() as u64;
                    if let Some(peer) = self.peers.get_mut(&peer_id) {
                        peer.rtt_ms = now_ms.saturating_sub(sent_ms) as f32;
                    }
                }
            }
        }
    }

    pub fn ping_peers(&mut self) {
        let now_ms = self.started.elapsed().as_millis() as u64;
        let ids: Vec<u32> = self.peers.keys().copied().collect();
        for id in ids {
            self.send_unreliable(id, MsgKind::Ping, now_ms.to_le_bytes().to_vec());
        }
    }
}

fn drain_tcp_frames(buffer: &mut Vec<u8>) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        if buffer.len() < 4 {
            break;
        }
        let len = u32::from_le_bytes(buffer[0..4].try_into().unwrap()) as usize;
        if len > MAX_PACKET + HEADER {
            buffer.clear();
            break;
        }
        if buffer.len() < 4 + len {
            break;
        }
        let frame: Vec<u8> = buffer.drain(..4 + len).collect();
        if let Some(packet) = Packet::decode(&frame[4..]) {
            out.push(packet);
        }
    }
    out
}

/// Best-effort LAN IPv4 for the session code (UDP connect trick,
/// no traffic sent). Falls back to 127.0.0.1 labeled by caller.
pub fn lan_ipv4() -> Option<std::net::Ipv4Addr> {
    let socket = UdpSocket::bind(("0.0.0.0", 0)).ok()?;
    socket.connect(("192.168.1.1", 9)).ok()?;
    match socket.local_addr().ok()?.ip() {
        std::net::IpAddr::V4(ip) if !ip.is_loopback() && !ip.is_unspecified() => Some(ip),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pump(
        a: &mut NetSession,
        b: &mut NetSession,
        rounds: usize,
    ) -> (Vec<NetEvent>, Vec<NetEvent>) {
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        for _ in 0..rounds {
            ea.extend(a.poll());
            eb.extend(b.poll());
            std::thread::sleep(Duration::from_millis(5));
        }
        (ea, eb)
    }

    #[test]
    fn packet_and_payload_codecs() {
        let packet = Packet {
            kind: MsgKind::Snapshot,
            seq: 0,
            tick: 42,
            payload: payload_snapshot(&[NetEntity {
                id: 7,
                kind: 1,
                pos: [1.0, 2.0, -3.0],
                rot_y: 0.5,
                custom: [1.0, 2.0, 3.0, 4.0],
            }]),
        };
        let decoded = Packet::decode(&packet.encode()).unwrap();
        assert_eq!(decoded, packet);
        let entities = parse_snapshot(&decoded.payload);
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].pos, [1.0, 2.0, -3.0]);
        assert!(Packet::decode(b"garbage").is_none());
        let (id, seed, name) = parse_welcome(&payload_welcome(3, 99, "Kevon")).unwrap();
        assert_eq!((id, seed, name.as_str()), (3, 99, "Kevon"));
    }

    #[test]
    fn session_code_round_trip() {
        let addr: SocketAddr = "192.168.1.42:47921".parse().unwrap();
        let code = session_code(addr).unwrap();
        assert_eq!(parse_session_code(&code), Some(addr), "code {code}");
        assert_eq!(parse_session_code(&code.to_lowercase()), Some(addr));
        assert!(parse_session_code("!!!").is_none());
        assert!(parse_session_code("").is_none());
    }

    #[test]
    fn interp_buffer_interpolates_and_holds() {
        let mut buf = InterpBuffer::default();
        let e = |x: f32| {
            vec![NetEntity {
                id: 1,
                kind: 1,
                pos: [x, 0.0, 0.0],
                rot_y: 0.0,
                custom: [0.0; 4],
            }]
        };
        buf.push(0.0, 1, e(0.0));
        buf.push(0.1, 2, e(1.0));
        buf.push(0.05, 1, e(99.0)); // stale tick dropped
                                    // now=0.22 -> target 0.10 = newest exactly.
        assert!((buf.sample(0.22)[0].pos[0] - 1.0).abs() < 1e-5);
        // now=0.17 -> target 0.05 -> halfway.
        assert!((buf.sample(0.17)[0].pos[0] - 0.5).abs() < 1e-5);
        // Buffer dry: holds newest, no extrapolation.
        assert!((buf.sample(10.0)[0].pos[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn udp_two_instances_sync_ghost() {
        // Some sandboxes block UDP sends outright (EPERM from
        // an egress proxy): honest skip there, real run in CI.
        let probe = UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        if probe.send_to(b"probe", ("127.0.0.1", 9)).is_err() {
            eprintln!("SKIP udp sync test: UDP send blocked in this sandbox");
            return;
        }
        let mut host = NetSession::host_udp("Host", 0, 1234).unwrap();
        let host_addr: SocketAddr = format!("127.0.0.1:{}", host.local_addr().unwrap().port())
            .parse()
            .unwrap();
        let mut client = NetSession::join_udp("Guest", host_addr).unwrap();
        let (host_events, client_events) = pump(&mut host, &mut client, 40);
        assert!(
            host_events
                .iter()
                .any(|e| matches!(e, NetEvent::PeerJoined { name, .. } if name == "Guest")),
            "host saw join: {host_events:?}"
        );
        assert!(
            client_events.iter().any(|e| matches!(
                e,
                NetEvent::Welcomed { seed: 1234, host_name, .. } if host_name == "Host"
            )),
            "client welcomed with seed: {client_events:?}"
        );
        assert_eq!(client.peer_id, 1);
        // Start + snapshots both ways.
        host.broadcast_start();
        let host_player = NetEntity {
            id: 100,
            kind: 1,
            pos: [-2.2, 0.0, -50.0],
            rot_y: 3.14,
            custom: [50.0, 125.0, 1.0, 0.5],
        };
        let guest_player = NetEntity {
            id: 101,
            kind: 1,
            pos: [2.2, 1.0, -48.0],
            rot_y: 3.14,
            custom: [48.0, 100.0, 2.0, 0.25],
        };
        for _ in 0..10 {
            host.broadcast_snapshot(&[host_player]);
            client.broadcast_snapshot(&[guest_player]);
            host.poll();
            client.poll();
            std::thread::sleep(Duration::from_millis(10));
        }
        let client_sees = client.all_remote_entities();
        assert!(
            client_sees
                .iter()
                .any(|e| e.id == 100 && (e.pos[0] + 2.2).abs() < 0.01),
            "client sees host ghost: {client_sees:?}"
        );
        let host_sees = host.all_remote_entities();
        assert!(
            host_sees
                .iter()
                .any(|e| e.id == 101 && (e.pos[0] - 2.2).abs() < 0.01),
            "host sees guest ghost: {host_sees:?}"
        );
        // Leave propagates.
        client.leave();
        let (host_events, _) = pump(&mut host, &mut client, 20);
        assert!(
            host_events
                .iter()
                .any(|e| matches!(e, NetEvent::PeerLeft { peer_id: 1 })),
            "host saw leave: {host_events:?}"
        );
    }

    #[test]
    fn tcp_two_instances_sync() {
        let mut host = NetSession::host_tcp("Host", 0, 777).unwrap();
        let host_addr: SocketAddr = format!("127.0.0.1:{}", host.local_addr().unwrap().port())
            .parse()
            .unwrap();
        let mut client = NetSession::join_tcp("Guest", host_addr).unwrap();
        let (host_events, client_events) = pump(&mut host, &mut client, 40);
        assert!(
            host_events
                .iter()
                .any(|e| matches!(e, NetEvent::PeerJoined { .. })),
            "tcp host saw join: {host_events:?}"
        );
        assert!(
            client_events
                .iter()
                .any(|e| matches!(e, NetEvent::Welcomed { seed: 777, .. })),
            "tcp client welcomed: {client_events:?}"
        );
        host.broadcast_snapshot(&[NetEntity {
            id: 100,
            kind: 1,
            pos: [0.0, 0.0, -10.0],
            rot_y: 0.0,
            custom: [0.0; 4],
        }]);
        pump(&mut host, &mut client, 20);
        assert!(
            client.all_remote_entities().iter().any(|e| e.id == 100),
            "tcp snapshot replicated"
        );
    }
}
