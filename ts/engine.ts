// Sevyn game engine — RN/TypeScript API (slice 4, 2026-12-25).
//
// The native core is Rust (src/: hand-rolled ECS, fixed
// 60 Hz sim, FOV-62 projection draw-list, wgpu backend). This
// module is the developer-facing TS surface — Three.js-familiar
// Scene/Camera/Mesh shapes — plus a sim mirror implementing the
// identical constants and rules as the Rust crate, so the
// Runner Native screen plays the same game today. Keep
// constants in lockstep with src/runner.rs / src/audio.rs /
// src/render.rs. No shims: rendering is the real projection
// draw-list (wgpu via sevyn-gamed, RN Views fallback), audio is
// the real procedural synth (audiod plays the generated WAVs).
//
// Slice 3: procedural materials (material id + phase per quad),
// ECS particles, camera shake/FOV kick, spring lane movement,
// buffered/coyote input, swept AABB collision, fixed-timestep
// interpolation, and the procedural audio API.
// Slice 4: glTF 2.0 models (Model/MeshInstance/Scene3d,
// frameJson mesh instances, coin model in the Runner), scene
// JSON + asset-manifest contracts shared with the cook step
// and the Sevyn Code editor tools.

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

/** Three.js-familiar declarative scene description. */
export interface Mesh {
  kind: "box" | "capsule" | "coin" | "tree";
  position: Vec3;
  size: { w: number; h: number };
  color: string;
  material?: MaterialId;
}

export interface Scene {
  background: string;
  meshes: Mesh[];
}

export interface Camera {
  position: Vec3;
  fov: number;
}

/** Procedural material ids — wire-stable, mirror of
 * src/render.rs Material. The wgpu shader shades these; the RN
 * Views fallback draws the quad's base colour. */
export const Material = {
  Flat: 0,
  Asphalt: 1,
  Grass: 2,
  LanePaint: 3,
  Sky: 4,
  Coin: 5,
  HazardLow: 6,
  HazardHigh: 7,
  HazardFull: 8,
  Foliage: 9,
  Trunk: 10,
  Player: 11,
  Particle: 12,
  Shadow: 13,
} as const;
export type MaterialId = (typeof Material)[keyof typeof Material];

export interface Quad {
  x: number;
  y: number;
  w: number;
  h: number;
  color: string;
  radius: number;
  z: number;
  material: MaterialId;
  /** Scroll offset / coin spin / particle life fraction. */
  phase: number;
}

export const FOV_DEGREES = 62;

export function project(
  cam: Camera,
  p: Vec3,
  width: number,
  height: number,
): { sx: number; sy: number; scale: number } | null {
  const dz = cam.position.z - p.z;
  if (dz <= 0.5) return null;
  const focal = height / 2 / Math.tan(((cam.fov * Math.PI) / 180 / 2) as number);
  return {
    sx: width / 2 + ((p.x - cam.position.x) * focal) / dz,
    sy: height * 0.58 - ((p.y - cam.position.y) * focal) / dz,
    scale: focal / dz,
  };
}

// ------------------------------------------------------------------
// Physics-lite — mirror of src/physics.rs
// ------------------------------------------------------------------

export interface Aabb {
  min: [number, number, number];
  max: [number, number, number];
}

export function aabbFromBase(
  x: number,
  baseY: number,
  z: number,
  w: number,
  h: number,
  depth: number,
): Aabb {
  return {
    min: [x - w / 2, baseY, z - depth / 2],
    max: [x + w / 2, baseY + h, z + depth / 2],
  };
}

export function aabbOverlaps(a: Aabb, b: Aabb): boolean {
  return [0, 1, 2].every((i) => a.min[i] < b.max[i] && b.min[i] < a.max[i]);
}

/** Swept AABB time of impact in [0, dt], or null. Continuous:
 * a fast obstacle cannot tunnel through the player. */
export function sweptToi(
  a: Aabb,
  aVel: [number, number, number],
  b: Aabb,
  bVel: [number, number, number],
  dt: number,
): number | null {
  if (aabbOverlaps(a, b)) return 0;
  let tEnter = 0;
  let tExit = dt;
  for (let i = 0; i < 3; i++) {
    const v = aVel[i] - bVel[i];
    if (Math.abs(v) < 1e-9) {
      if (a.min[i] >= b.max[i] || b.min[i] >= a.max[i]) return null;
      continue;
    }
    let t1 = v > 0 ? (b.min[i] - a.max[i]) / v : (b.max[i] - a.min[i]) / v;
    let t2 = v > 0 ? (b.max[i] - a.min[i]) / v : (b.min[i] - a.max[i]) / v;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tEnter = Math.max(tEnter, t1);
    tExit = Math.min(tExit, t2);
    if (tEnter > tExit) return null;
  }
  return tEnter <= dt ? Math.max(0, tEnter) : null;
}

/** Critically-damped spring step (lane movement). */
export function springStep(
  x: number,
  v: number,
  target: number,
  omega: number,
  dt: number,
): [number, number] {
  const accel = omega * omega * (target - x) - 2 * omega * v;
  const v2 = v + accel * dt;
  const x2 = x + v2 * dt;
  if (Math.abs(target - x2) < 0.015 && Math.abs(v2) < 0.4) return [target, 0];
  return [x2, v2];
}

/** Gravity jump step; falling is heavier than rising. */
export function jumpStep(
  y: number,
  vy: number,
  gravity: number,
  fallScale: number,
  dt: number,
): [number, number, boolean] {
  const g = vy < 0 ? gravity * fallScale : gravity;
  const vy2 = vy - g * dt;
  const y2 = y + vy2 * dt;
  if (y2 <= 0 && vy2 < 0) return [0, 0, true];
  return [Math.max(0, y2), vy2, false];
}

// ------------------------------------------------------------------
// Runner sim — mirror of src/runner.rs
// ------------------------------------------------------------------

export const LANE_X: readonly number[] = [-2.2, 0, 2.2];
export const START_SPEED = 14;
export const MAX_SPEED = 26;
export const SPEED_RAMP = 0.15;
export const SPAWN_Z = -72;
export const DESPAWN_Z = 9;
export const CLEAR_HEIGHT = 0.85;
export const GRAVITY = 22;
export const JUMP_VELOCITY = 9;
export const FALL_SCALE = 1.35;
export const SLAM_VELOCITY = -15;
export const SLIDE_SECONDS = 0.6;
export const COIN_SCORE = 25;
export const FIXED_DT = 1 / 60;
export const LANE_OMEGA = 18;
export const INPUT_BUFFER_SECONDS = 0.12;
export const COYOTE_SECONDS = 0.09;
export const HITSTOP_SECONDS = 0.09;
export const MAX_PARTICLES = 260;
export const PLAYER_W = 0.72;
export const PLAYER_H = 1.64;
export const PLAYER_SLIDE_H = 0.65;
export const PLAYER_DEPTH = 0.7;

export type NativeStatus = "ready" | "running" | "paused" | "over";
export type EntityKind =
  | "player"
  | "obstacle-low"
  | "obstacle-high"
  | "obstacle-full"
  | "coin"
  | "tree"
  | "particle";

export interface Entity {
  id: number;
  kind: EntityKind;
  x: number;
  y: number;
  z: number;
  // Particle component (kind === "particle" only).
  vx?: number;
  vy?: number;
  vz?: number;
  life?: number;
  maxLife?: number;
  size?: number;
  color?: string;
  gravityScale?: number;
  drag?: number;
}

export interface NativeInput {
  steer: number;
  jump: boolean;
  slide: boolean;
  pause: boolean;
  start: boolean;
}

export const NO_INPUT: NativeInput = {
  steer: 0,
  jump: false,
  slide: false,
  pause: false,
  start: false,
};

export interface NativeRunner {
  status: NativeStatus;
  lane: number;
  playerX: number;
  playerY: number;
  playerVx: number;
  vy: number;
  slideLeft: number;
  speed: number;
  distance: number;
  coins: number;
  best: number;
  entities: Entity[];
  nextId: number;
  rng: number;
  fxRng: number;
  nextRowIn: number;
  nextTreeIn: number;
  accumulator: number;
  prevPlayerX: number;
  prevPlayerY: number;
  prevDistance: number;
  lastTravel: number;
  jumpBuffer: number;
  slideBuffer: number;
  coyote: number;
  grounded: boolean;
  shake: number;
  fovKick: number;
  squashLeft: number;
  hitstopLeft: number;
  time: number;
  dustIn: number;
  coinEvent: boolean;
  crashEvent: boolean;
  jumpEvent: boolean;
  landEvent: boolean;
  slideEvent: boolean;
  startEvent: boolean;
}

function nextRandom(s: NativeRunner): number {
  s.rng = (s.rng * 1103515245 + 12345) & 0x7fffffff;
  return s.rng / 0x7fffffff;
}

function nextFxRandom(s: NativeRunner): number {
  s.fxRng = (s.fxRng * 1103515245 + 12345) & 0x7fffffff;
  return s.fxRng / 0x7fffffff;
}

export function newNativeRunner(seed = 7, best = 0): NativeRunner {
  const sd = seed >>> 0 || 7;
  return {
    status: "ready",
    lane: 1,
    playerX: 0,
    playerY: 0,
    playerVx: 0,
    vy: 0,
    slideLeft: 0,
    speed: START_SPEED,
    distance: 0,
    coins: 0,
    best,
    entities: [{ id: 0, kind: "player", x: 0, y: 0, z: 0 }],
    nextId: 1,
    rng: sd,
    fxRng: (sd ^ 0x9e3779b9) & 0x7fffffff,
    nextRowIn: 26,
    nextTreeIn: 4,
    accumulator: 0,
    prevPlayerX: 0,
    prevPlayerY: 0,
    prevDistance: 0,
    lastTravel: 0,
    jumpBuffer: 0,
    slideBuffer: 0,
    coyote: 0,
    grounded: true,
    shake: 0,
    fovKick: 0,
    squashLeft: 0,
    hitstopLeft: 0,
    time: 0,
    dustIn: 0,
    coinEvent: false,
    crashEvent: false,
    jumpEvent: false,
    landEvent: false,
    slideEvent: false,
    startEvent: false,
  };
}

export function nativeScore(s: NativeRunner): number {
  return Math.floor(s.distance) + s.coins * COIN_SCORE;
}

/** Camera FOV now: 62 + speed kick + juice kick. */
export function nativeFov(s: NativeRunner): number {
  const speedKick =
    Math.max(0, Math.min(1, (s.speed - START_SPEED) / (MAX_SPEED - START_SPEED))) * 6;
  return FOV_DEGREES + speedKick + s.fovKick;
}

/** Render interpolation factor between fixed steps. */
export function nativeAlpha(s: NativeRunner): number {
  return Math.max(0, Math.min(1, s.accumulator / FIXED_DT));
}

function burst(
  s: NativeRunner,
  x: number,
  y: number,
  z: number,
  count: number,
  colors: string[],
  speed: number,
  up: number,
  size: number,
  life: number,
  gravityScale: number,
): void {
  for (let i = 0; i < count; i++) {
    if (s.entities.filter((e) => e.kind === "particle").length >= MAX_PARTICLES)
      return;
    const angle = nextFxRandom(s) * Math.PI * 2;
    const radial = speed * (0.35 + 0.65 * nextFxRandom(s));
    const color = colors[Math.floor(nextFxRandom(s) * colors.length) % colors.length];
    const maxLife = life * (0.6 + 0.7 * nextFxRandom(s));
    s.entities.push({
      id: s.nextId++,
      kind: "particle",
      x,
      y,
      z,
      vx: Math.cos(angle) * radial,
      vy: up * (0.4 + nextFxRandom(s)),
      vz: Math.sin(angle) * radial * 0.6,
      life: maxLife,
      maxLife,
      size: size * (0.7 + 0.6 * nextFxRandom(s)),
      color,
      gravityScale,
      drag: 1.6,
    });
  }
}

function updateParticles(s: NativeRunner, dt: number, travel: number): void {
  const dead = new Set<number>();
  for (const e of s.entities) {
    if (e.kind !== "particle") continue;
    e.life = (e.life ?? 0) - dt;
    if (e.life <= 0) {
      dead.add(e.id);
      continue;
    }
    const drag = Math.max(0, 1 - (e.drag ?? 0) * dt);
    e.vx = (e.vx ?? 0) * drag;
    e.vz = (e.vz ?? 0) * drag;
    e.vy = (e.vy ?? 0) - GRAVITY * (e.gravityScale ?? 1) * dt;
    e.x += e.vx * dt;
    e.y = Math.max(0.03, e.y + e.vy * dt);
    e.z += e.vz * dt + travel;
  }
  if (dead.size > 0) s.entities = s.entities.filter((e) => !dead.has(e.id));
}

function decayJuice(s: NativeRunner, dt: number): void {
  s.shake = Math.max(0, s.shake - dt * 2.6);
  s.fovKick = Math.max(0, s.fovKick - dt * 14);
  s.squashLeft = Math.max(0, s.squashLeft - dt);
}

function spawnRow(s: NativeRunner): void {
  const two = nextRandom(s) < 0.45;
  const free = Math.floor(nextRandom(s) * 3) % 3;
  const kinds: EntityKind[] = ["obstacle-low", "obstacle-high", "obstacle-full"];
  for (let lane = 0; lane < 3; lane++) {
    if (lane === free) continue;
    if (!two && lane !== (free + 1) % 3) continue;
    s.entities.push({
      id: s.nextId++,
      kind: kinds[Math.floor(nextRandom(s) * 3) % 3],
      x: LANE_X[lane],
      y: 0,
      z: SPAWN_Z,
    });
  }
  for (let i = 0; i < 5; i++) {
    s.entities.push({
      id: s.nextId++,
      kind: "coin",
      x: LANE_X[free],
      y: 0.9,
      z: SPAWN_Z - i * 2,
    });
  }
}

function entityAabb(e: Entity): Aabb | null {
  switch (e.kind) {
    case "obstacle-low":
      return aabbFromBase(e.x, 0, e.z, 1.9, CLEAR_HEIGHT, 0.6);
    case "obstacle-high":
      return aabbFromBase(e.x, 1.05, e.z, 1.9, 0.55, 0.6);
    case "obstacle-full":
      return aabbFromBase(e.x, 0, e.z, 1.9, 2.1, 0.6);
    case "coin":
      return {
        min: [e.x - 0.42, e.y - 0.42, e.z - 0.45],
        max: [e.x + 0.42, e.y + 0.42, e.z + 0.45],
      };
    default:
      return null;
  }
}

function stepNative(s: NativeRunner, dt: number, input: NativeInput): void {
  s.coinEvent = false;
  s.crashEvent = false;
  s.jumpEvent = false;
  s.landEvent = false;
  s.slideEvent = false;
  s.prevPlayerX = s.playerX;
  s.prevPlayerY = s.playerY;
  s.prevDistance = s.distance;
  s.time += dt;

  if (input.steer < 0) s.lane = Math.max(0, s.lane - 1);
  if (input.steer > 0) s.lane = Math.min(2, s.lane + 1);
  [s.playerX, s.playerVx] = springStep(s.playerX, s.playerVx, LANE_X[s.lane], LANE_OMEGA, dt);

  if (input.jump) s.jumpBuffer = INPUT_BUFFER_SECONDS;
  else s.jumpBuffer = Math.max(0, s.jumpBuffer - dt);
  if (input.slide) {
    s.slideBuffer = INPUT_BUFFER_SECONDS;
    if (!s.grounded && s.vy > SLAM_VELOCITY) s.vy = SLAM_VELOCITY;
  } else {
    s.slideBuffer = Math.max(0, s.slideBuffer - dt);
  }
  s.coyote = s.grounded ? COYOTE_SECONDS : Math.max(0, s.coyote - dt);

  if (s.jumpBuffer > 0 && (s.grounded || s.coyote > 0)) {
    s.vy = JUMP_VELOCITY;
    s.slideLeft = 0;
    s.jumpBuffer = 0;
    s.coyote = 0;
    s.grounded = false;
    s.jumpEvent = true;
    burst(s, s.playerX, 0.08, 0.3, 6, ["#d6c7a8", "#b8a888"], 1.4, 0.8, 0.14, 0.4, 0.35);
  }
  if (s.slideBuffer > 0 && s.grounded) {
    if (s.slideLeft <= 0) s.slideEvent = true;
    s.slideLeft = SLIDE_SECONDS;
    s.slideBuffer = 0;
  }

  if (!s.grounded || s.vy !== 0 || s.playerY > 0) {
    const fallSpeed = -s.vy;
    const [y, vy, landed] = jumpStep(s.playerY, s.vy, GRAVITY, FALL_SCALE, dt);
    s.playerY = y;
    s.vy = vy;
    if (landed) {
      s.grounded = true;
      s.landEvent = true;
      s.squashLeft = 0.16;
      s.shake = Math.max(s.shake, Math.min(0.22, fallSpeed / 60));
      burst(s, s.playerX, 0.08, 0.3, 10, ["#d6c7a8", "#b8a888", "#e8dcc0"], 2.0, 1.0, 0.16, 0.5, 0.4);
    }
  }
  if (s.slideLeft > 0) s.slideLeft = Math.max(0, s.slideLeft - dt);

  s.speed = Math.min(MAX_SPEED, s.speed + SPEED_RAMP * dt);
  const travel = s.speed * dt;
  s.lastTravel = travel;
  s.distance += travel;

  s.nextRowIn -= travel;
  if (s.nextRowIn <= 0) {
    spawnRow(s);
    s.nextRowIn = 17 + nextRandom(s) * 9;
  }
  s.nextTreeIn -= travel;
  if (s.nextTreeIn <= 0) {
    for (const side of [-6.4, 6.4]) {
      s.entities.push({ id: s.nextId++, kind: "tree", x: side, y: 0, z: SPAWN_Z });
    }
    s.nextTreeIn = 7 + nextRandom(s) * 6;
  }

  s.dustIn -= dt;
  if (s.grounded && s.dustIn <= 0) {
    const sliding = s.slideLeft > 0;
    s.dustIn = sliding ? 0.05 : 0.13;
    burst(s, s.playerX, 0.06, 0.45, sliding ? 3 : 2, ["#cbbfa3", "#b8a888"], 0.9, 0.55, 0.13, 0.45, 0.3);
  }

  const playerH = s.slideLeft > 0 ? PLAYER_SLIDE_H : PLAYER_H;
  const playerBox = aabbFromBase(s.prevPlayerX, s.prevPlayerY, 0, PLAYER_W, playerH, PLAYER_DEPTH);
  const playerVel: [number, number, number] = [
    (s.playerX - s.prevPlayerX) / dt,
    (s.playerY - s.prevPlayerY) / dt,
    0,
  ];

  const dead = new Set<number>();
  const coinBursts: Entity[] = [];
  for (const e of s.entities) {
    if (e.kind === "player" || e.kind === "particle") continue;
    const startZ = e.z;
    e.z += travel;
    if (e.z > DESPAWN_Z) {
      dead.add(e.id);
      continue;
    }
    const box = entityAabb({ ...e, z: startZ });
    if (box && startZ > -3 && startZ < 3) {
      const hit = sweptToi(box, [0, 0, s.speed], playerBox, playerVel, dt);
      if (hit !== null) {
        if (e.kind === "coin") {
          s.coins += 1;
          s.coinEvent = true;
          s.fovKick = Math.min(2.2, s.fovKick + 0.7);
          coinBursts.push(e);
          dead.add(e.id);
        } else {
          s.status = "over";
          s.crashEvent = true;
          s.hitstopLeft = HITSTOP_SECONDS;
          s.shake = 1;
          s.fovKick = 3;
          s.best = Math.max(s.best, nativeScore(s));
        }
      }
    }
  }
  if (dead.size > 0) s.entities = s.entities.filter((e) => !dead.has(e.id));
  for (const e of coinBursts) {
    burst(s, e.x, e.y, e.z, 12, ["#fbbf24", "#f59e0b", "#fde68a"], 2.6, 2.2, 0.13, 0.55, 0.55);
  }
  if (s.crashEvent) {
    burst(s, s.playerX, 0.9, 0, 28, ["#f97316", "#ef4444", "#9ca3af", "#2563eb"], 4.2, 3.6, 0.17, 0.9, 0.8);
  }

  updateParticles(s, dt, travel);
  decayJuice(s, dt);
}

/** Advance by a real frame dt at fixed 60 Hz steps. Mutates and
 * returns the state (game loop owns it; tests clone via seed). */
export function advanceNative(
  s: NativeRunner,
  dt: number,
  input: NativeInput,
): NativeRunner {
  s.startEvent = false;
  if (input.pause) {
    if (s.status === "running") s.status = "paused";
    else if (s.status === "paused") s.status = "running";
  }
  if (input.start) {
    if (s.status === "ready" || s.status === "paused") {
      s.status = "running";
      s.startEvent = true;
    } else if (s.status === "over") {
      const fresh = newNativeRunner(s.rng, Math.max(s.best, nativeScore(s)));
      fresh.status = "running";
      fresh.startEvent = true;
      return fresh;
    }
  }
  if (s.status === "over") {
    // Hit-stop, then the crash burst plays out.
    let fxDt = Math.min(dt, 0.1);
    if (s.hitstopLeft > 0) {
      const used = Math.min(fxDt, s.hitstopLeft);
      s.hitstopLeft -= used;
      fxDt -= used;
    }
    if (fxDt > 0) {
      s.time += fxDt;
      updateParticles(s, fxDt, 0);
      decayJuice(s, fxDt);
    }
    return s;
  }
  if (s.status !== "running") return s;
  s.accumulator += Math.min(dt, 0.1);
  let first = true;
  while (s.accumulator >= FIXED_DT) {
    s.accumulator -= FIXED_DT;
    stepNative(s, FIXED_DT, first ? input : NO_INPUT);
    first = false;
    if (s.status !== "running") {
      s.accumulator = 0;
      break;
    }
  }
  return s;
}

// ------------------------------------------------------------------
// Draw-list — mirror of src/render.rs
// ------------------------------------------------------------------

export const SKY = "#87ceeb";

export function nativeDrawList(s: NativeRunner, width: number, height: number): Quad[] {
  const alpha = nativeAlpha(s);
  const playerX = s.prevPlayerX + (s.playerX - s.prevPlayerX) * alpha;
  const playerY = s.prevPlayerY + (s.playerY - s.prevPlayerY) * alpha;
  const distance = s.prevDistance + (s.distance - s.prevDistance) * alpha;
  const cam: Camera = {
    position: {
      x: playerX * 0.45 + s.shake * 0.32 * Math.sin(s.time * 47),
      y: 5.4 + s.shake * 0.22 * Math.cos(s.time * 59),
      z: 8.6,
    },
    fov: nativeFov(s),
  };
  const out: Quad[] = [];
  const box = (
    cx: number,
    baseY: number,
    z: number,
    w: number,
    h: number,
    color: string,
    radius: number,
    material: MaterialId,
    phase: number,
  ): void => {
    const p = project(cam, { x: cx, y: baseY, z }, width, height);
    if (!p) return;
    out.push({
      x: p.sx - (w * p.scale) / 2,
      y: p.sy - h * p.scale,
      w: w * p.scale,
      h: h * p.scale,
      color,
      radius: radius * p.scale,
      z,
      material,
      phase,
    });
  };
  const shadow = (cx: number, z: number, w: number, strength: number): void => {
    const color =
      strength > 0.75 ? "#00000066" : strength > 0.45 ? "#0000004d" : "#00000033";
    box(cx, 0.02, z, w, 0.18, color, 0.03, Material.Shadow, strength);
  };

  const skyBands = ["#6db9e8", "#87ceeb", "#a8dcf5", "#cdeffb"];
  skyBands.forEach((color, i) => {
    out.push({
      x: 0,
      y: height * 0.16 * i,
      w: width,
      h: height * 0.16 + 1,
      color,
      radius: 0,
      z: -100,
      material: Material.Sky,
      phase: i,
    });
  });

  const band = 4;
  const offset = distance % (band * 2);
  for (let i = 0; i < 18; i++) {
    const z = 6 - i * band + offset;
    const phase = distance + z;
    const far = project(cam, { x: 0, y: 0, z }, width, height);
    if (!far) continue;
    const near = project(cam, { x: 0, y: 0, z: z + band }, width, height);
    const yTop = far.sy;
    const spanH = Math.max(1, (near ? near.sy : height) - yTop);
    const strip = (
      x0: number,
      x1: number,
      y: number,
      h: number,
      color: string,
      material: MaterialId,
      zz: number,
    ): void => {
      const l = project(cam, { x: x0, y: 0, z }, width, height);
      const r = project(cam, { x: x1, y: 0, z }, width, height);
      if (l && r) {
        out.push({
          x: l.sx,
          y,
          w: Math.max(1, r.sx - l.sx),
          h,
          color,
          radius: 0,
          z: zz,
          material,
          phase,
        });
      }
    };
    strip(-80, 80, yTop, spanH + 1, i % 2 === 0 ? "#2f9e44" : "#2b9340", Material.Grass, z);
    strip(-3.9, 3.9, yTop, spanH + 1, i % 2 === 0 ? "#454b57" : "#3f4550", Material.Asphalt, z + 0.01);
    for (const dashX of [-1.1, 1.1])
      strip(dashX - 0.075, dashX + 0.075, yTop, Math.max(1, spanH * 0.52), "#f8fafc", Material.LanePaint, z + 0.02);
    for (const edgeX of [-3.78, 3.78])
      strip(edgeX - 0.09, edgeX + 0.09, yTop, spanH + 1, "#f97316", Material.LanePaint, z + 0.02);
  }

  const zLag = s.lastTravel * (1 - alpha);
  for (const e of s.entities) {
    const z = e.z - zLag;
    switch (e.kind) {
      case "tree":
        shadow(e.x, z, 1.6, 0.5);
        box(e.x, 0, z, 0.35, 1.1, "#7c4a21", 0, Material.Trunk, e.x);
        box(e.x, 0.9, z, 1.7, 2.6, "#1e7a34", 0.8, Material.Foliage, e.x * 3);
        break;
      case "obstacle-low":
        shadow(e.x, z, 2.0, 0.85);
        box(e.x, 0, z, 1.9, 0.8, "#f97316", 0.08, Material.HazardLow, 0);
        break;
      case "obstacle-high":
        shadow(e.x, z, 2.0, 0.7);
        box(e.x, 1.05, z, 1.9, 0.55, "#ef4444", 0.08, Material.HazardHigh, 0);
        box(e.x - 0.85, 0, z, 0.16, 1.6, "#991b1b", 0, Material.Flat, 0);
        box(e.x + 0.85, 0, z, 0.16, 1.6, "#991b1b", 0, Material.Flat, 0);
        break;
      case "obstacle-full":
        shadow(e.x, z, 2.0, 0.9);
        box(e.x, 0, z, 1.9, 2.1, "#7c3aed", 0.08, Material.HazardFull, 0);
        break;
      case "coin": {
        const spin = s.time * 4.2 + e.z * 0.35;
        const squash = Math.max(0.16, Math.min(1, Math.abs(Math.cos(spin))));
        shadow(e.x, z, 0.7, 0.4);
        box(e.x, e.y - 0.32, z, 0.64 * squash, 0.64, "#fbbf24", 0.32, Material.Coin, spin);
        break;
      }
      case "particle": {
        const frac = Math.max(0, Math.min(1, (e.life ?? 0) / (e.maxLife ?? 1)));
        const size = (e.size ?? 0.12) * (0.45 + 0.55 * frac);
        box(e.x, e.y - size / 2, z, size, size, e.color ?? "#ffffff", size / 2, Material.Particle, frac);
        break;
      }
      case "player":
        break;
    }
  }

  const sliding = s.slideLeft > 0;
  const squash = s.squashLeft > 0 ? Math.min(1, s.squashLeft / 0.16) * 0.32 : 0;
  const bodyH = (sliding ? 0.65 : 1.15) * (1 - squash);
  const bodyW = 0.72 * (1 + squash * 0.7);
  const lean = Math.max(-0.09, Math.min(0.09, s.playerVx * 0.012));
  shadow(
    playerX,
    0,
    0.95 / (1 + playerY * 0.55),
    Math.max(0.25, Math.min(1, 1 - playerY * 0.32)),
  );
  box(playerX + lean, playerY, 0, bodyW, bodyH, "#2563eb", 0.36, Material.Player, lean);
  if (!sliding) {
    box(playerX + lean * 1.8, playerY + bodyH - 0.03, 0, 0.52, 0.52, "#f2c79b", 0.26, Material.Flat, 0);
    box(playerX + lean * 1.8, playerY + bodyH + 0.33, 0, 0.6, 0.2, "#f97316", 0.1, Material.Flat, 0);
  }

  out.sort((a, b) => a.z - b.z);
  return out;
}

// ------------------------------------------------------------------
// wgpu surface payload + keyboard map (pure, tested)
// ------------------------------------------------------------------

/** Serialize a draw-list for Sevyn.gameRender (sevyn-gamed):
 * {"w":W,"h":H,"quads":[[x,y,w,h,"#rrggbb",radius,z,material,
 * phase],...]} in painter order (slice 3; the daemon still
 * accepts slice-2 7-field quads from older apps). */
export function drawListJson(quads: Quad[], width: number, height: number): string {
  const r1 = (v: number): number => Math.round(v * 10) / 10;
  const r2 = (v: number): number => Math.round(v * 100) / 100;
  return JSON.stringify({
    w: Math.round(width),
    h: Math.round(height),
    quads: quads.map((q) => [
      r1(q.x),
      r1(q.y),
      r1(q.w),
      r1(q.h),
      q.color,
      r1(q.radius),
      r1(q.z),
      q.material,
      r2(q.phase),
    ]),
  });
}

/** Evdev keycode -> Runner input (Sevyn.onKey delivery).
 * Left/Right or A/D steer, Up/W/Space/Enter jump+start,
 * Down/S slide, P/Esc pause, M mute (handled by the app via
 * keyToAudioAction). Null for keys the game does not use. */
export function keyToInput(key: number): Partial<NativeInput> | null {
  switch (key) {
    case 105: // KEY_LEFT
    case 30: // KEY_A
      return { steer: -1 };
    case 106: // KEY_RIGHT
    case 32: // KEY_D
      return { steer: 1 };
    case 103: // KEY_UP
    case 17: // KEY_W
    case 57: // KEY_SPACE
    case 28: // KEY_ENTER
      return { jump: true, start: true };
    case 108: // KEY_DOWN
    case 31: // KEY_S
      return { slide: true };
    case 25: // KEY_P
    case 1: // KEY_ESC
      return { pause: true };
    default:
      return null;
  }
}

/** Audio keys: M mute toggle, +/- volume. */
export function keyToAudioAction(
  key: number,
): "mute" | "volume-up" | "volume-down" | null {
  switch (key) {
    case 50: // KEY_M
      return "mute";
    case 13: // KEY_EQUAL (+)
      return "volume-up";
    case 12: // KEY_MINUS
      return "volume-down";
    default:
      return null;
  }
}

/** Honest surface label from a gameSurfaceStatus/gameRender
 * reply: wgpu backend + device, software called software. */
export function surfaceLabel(reply: {
  ok: boolean;
  backend?: string;
  device?: string;
  software?: boolean;
  error?: string;
}): string {
  if (!reply.ok)
    return "RN Views fallback (wgpu unavailable: " + (reply.error ?? "unknown") + ")";
  const kind = reply.software ? "software" : "GPU";
  return (
    "wgpu " +
    (reply.backend ?? "?") +
    " · " +
    (reply.device ?? "unknown device") +
    " (" +
    kind +
    ")"
  );
}

// ------------------------------------------------------------------
// Procedural audio — mirror of src/audio.rs
// ------------------------------------------------------------------

export const SAMPLE_RATE = 22050;

export type SoundName =
  | "coin"
  | "jump"
  | "slide"
  | "land"
  | "crash"
  | "ui"
  | "start"
  | "loop";

export const SOUND_DURATIONS: Record<SoundName, number> = {
  coin: 0.28,
  jump: 0.22,
  slide: 0.3,
  land: 0.18,
  crash: 0.55,
  ui: 0.09,
  start: 0.45,
  loop: 8.0,
};

export const SOUND_FILES: Record<SoundName, string> = {
  coin: "coin.wav",
  jump: "jump.wav",
  slide: "slide.wav",
  land: "land.wav",
  crash: "crash.wav",
  ui: "ui.wav",
  start: "start.wav",
  loop: "loop.wav",
};

/** Bundled-asset path inside an installed .sevyn package
 * (loader extracts to /var/lib/sevyn/apps/<id>/). */
export function soundAssetPath(appId: string, sound: SoundName): string {
  return "/var/lib/sevyn/apps/" + appId + "/assets/sounds/" + SOUND_FILES[sound];
}

function synthNoise(state: { v: number }): number {
  state.v = (state.v * 1103515245 + 12345) & 0x7fffffff;
  return state.v / 0x3fffffff - 1;
}

const sine = (phase: number): number => Math.sin(phase * Math.PI * 2);
const square = (phase: number): number => (phase - Math.floor(phase) < 0.5 ? 1 : -1);
const triangle = (phase: number): number =>
  2 * Math.abs(2 * (phase - Math.floor(phase + 0.5))) - 1;
const decay = (t: number, duration: number): number => Math.exp((-4 * t) / duration);

function loopSample(
  t: number,
  noise: { v: number },
  lp: { v: number },
): number {
  const chords: [number, number[]][] = [
    [110.0, [440.0, 523.25, 659.25, 880.0]],
    [87.31, [349.23, 440.0, 523.25, 698.46]],
    [130.81, [523.25, 659.25, 783.99, 1046.5]],
    [98.0, [392.0, 493.88, 587.33, 783.99]],
  ];
  const chord = Math.min(3, Math.floor(t / 2));
  const [root, arp] = chords[chord];
  const ct = t - chord * 2;
  const eighth = Math.floor(ct / 0.25);
  const bt = ct - eighth * 0.25;
  const bassF = eighth % 4 === 3 ? root * 2 : root;
  const bass = triangle(bassF * bt) * decay(bt, 0.24) * 0.42;
  const sixteenth = Math.floor(ct / 0.125);
  const at = ct - sixteenth * 0.125;
  const arpV = square(arp[sixteenth % 4] * at) * decay(at, 0.11) * 0.13;
  const n = synthNoise(noise);
  lp.v += 0.65 * (n - lp.v);
  const hat =
    eighth % 2 === 1 && bt < 0.045 ? (n - lp.v) * decay(bt, 0.045) * 0.16 : 0;
  return bass + arpV + hat;
}

/** Render one sound to mono PCM in [-1, 1]. Deterministic;
 * identical recipes/constants to src/audio.rs. */
export function synthPcm(sound: SoundName, volume = 1): Float32Array {
  const vol = Math.max(0, Math.min(1, volume));
  const duration = SOUND_DURATIONS[sound];
  const count = Math.round(duration * SAMPLE_RATE);
  const out = new Float32Array(count);
  const noise = { v: 0x5eed };
  const lp = { v: 0 };
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    let v = 0;
    switch (sound) {
      case "coin":
        v =
          t < 0.09
            ? sine(987.77 * t) * decay(t, 0.09) * 0.55
            : sine(1318.51 * (t - 0.09)) * decay(t - 0.09, duration - 0.09) * 0.55;
        break;
      case "jump": {
        const f = 300 + 420 * (t / duration);
        v = sine(f * t) * decay(t, duration) * 0.5;
        break;
      }
      case "slide": {
        const n = synthNoise(noise);
        const alpha = 0.35 * (1 - t / duration) + 0.04;
        lp.v += alpha * (n - lp.v);
        v = lp.v * Math.sin((t / duration) * Math.PI) * 0.9;
        break;
      }
      case "land": {
        const n = synthNoise(noise);
        lp.v += 0.18 * (n - lp.v);
        v = (sine(85 * t) * 0.8 + lp.v * 0.35) * decay(t, duration);
        break;
      }
      case "crash": {
        const n = synthNoise(noise);
        lp.v += 0.5 * (n - lp.v);
        const f = 220 - 160 * (t / duration);
        v = (lp.v * 0.85 + square(f * t) * 0.22) * decay(t, duration);
        break;
      }
      case "ui":
        v = sine(659.25 * t) * decay(t, duration) * 0.45;
        break;
      case "start": {
        const notes = [523.25, 659.25, 783.99, 1046.5];
        const step = duration / 4;
        const idx = Math.min(3, Math.floor(t / step));
        const t2 = t - idx * step;
        v = triangle(notes[idx] * t2) * decay(t2, step * 1.6) * 0.55;
        break;
      }
      case "loop": {
        const fade = Math.max(0, Math.min(1, t / 0.005, (duration - t) / 0.005));
        v = loopSample(t, noise, lp) * fade;
        break;
      }
    }
    out[i] = Math.max(-1, Math.min(1, v * vol));
  }
  return out;
}

/** Encode a sound as 16-bit mono WAV bytes (audiod's format). */
export function synthWavBytes(sound: SoundName, volume = 1): Uint8Array {
  const pcm = synthPcm(sound, volume);
  const bytes = new Uint8Array(44 + pcm.length * 2);
  const view = new DataView(bytes.buffer);
  const writeAscii = (offset: number, text: string): void => {
    for (let i = 0; i < text.length; i++) bytes[offset + i] = text.charCodeAt(i);
  };
  writeAscii(0, "RIFF");
  view.setUint32(4, 36 + pcm.length * 2, true);
  writeAscii(8, "WAVE");
  writeAscii(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, SAMPLE_RATE, true);
  view.setUint32(28, SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(36, "data");
  view.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) {
    view.setInt16(44 + i * 2, Math.round(pcm[i] * 32767), true);
  }
  return bytes;
}

/** Playback state: volume, mute, honest availability. The
 * platform layer sets `unavailable` from its audio probe;
 * planSound then refuses with that reason. */
export interface GameAudioState {
  volume: number; // 0..1
  muted: boolean;
  unavailable: string | null;
}

export function newGameAudio(): GameAudioState {
  return { volume: 0.8, muted: false, unavailable: null };
}

export function planSound(
  audio: GameAudioState,
  sound: SoundName,
): { ok: true; sound: SoundName; volume: number } | { ok: false; reason: string } {
  if (audio.unavailable) return { ok: false, reason: "audio unavailable: " + audio.unavailable };
  if (audio.muted) return { ok: false, reason: "muted" };
  return { ok: true, sound, volume: Math.max(0, Math.min(1, audio.volume)) };
}

export function audioLabel(audio: GameAudioState): string {
  if (audio.unavailable) return "Sound unavailable (" + audio.unavailable + ")";
  if (audio.muted) return "Sound off";
  return "Sound on · vol " + Math.round(audio.volume * 100);
}

// ------------------------------------------------------------------
// glTF models + textured meshes (slice 4) — mirror of src/gltf.rs,
// src/mesh.rs, src/cook.rs and the protocol.rs frame extension.
// Models are real glTF 2.0 files (.glb/.gltf) the daemon loads
// from allowlisted paths (installed app assets, editor
// projects), caches, and draws textured with depth + lighting,
// interleaved with the painter-ordered quads by z. When the
// wgpu surface is unavailable the app falls back to quad
// rendering and labels it — meshes are never faked in RN Views.
// ------------------------------------------------------------------

/** A glTF model asset reference (path inside the installed
 * bundle or an editor project). */
export interface Model {
  /** Absolute path sevyn-gamed loads (allowlisted roots only). */
  path: string;
  name: string;
}

/** One placed model instance in a frame. */
export interface MeshInstance {
  model: string;
  pos: [number, number, number];
  rotY?: number;
  rotX?: number;
  scale?: number;
  wireframe?: boolean;
  tint?: [number, number, number, number];
  /** Skeletal/morph animation clip to pose in the daemon. */
  anim?: { clip: string; time: number; loop?: boolean };
  /** Morph target weights (editor sliders / gameplay squash). */
  morph?: number[];
  castShadow?: boolean;
}

export interface Camera3d {
  eye: [number, number, number];
  target: [number, number, number];
  fov: number;
}

/** Declarative 3D scene: camera + placed models (+ optional
 * background quad colour the app draws first). */
export interface Scene3d {
  camera: Camera3d;
  meshes: MeshInstance[];
}

/** Per-model stats sevyn-gamed returns in the gameRender reply
 * (editor inspector / honest labels). */
export interface ModelStats {
  path: string;
  tris: number;
  verts: number;
  meshes: number;
  materials: { mesh: string; material: string; tris: number; texture: boolean }[];
  textures: number;
  nodes: number;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  warnings: string[];
  clips?: { name: string; duration: number }[];
  skins?: number;
  joints?: number;
  hasLights?: boolean;
}

/** Bundled-asset path inside an installed .sevyn package. */
export function modelAssetPath(appId: string, file: string): string {
  return "/var/lib/sevyn/apps/" + appId + "/assets/models/" + file;
}

/** The Runner coin model shipped in the Runner bundle. */
export const COIN_MODEL_FILE = "coin.glb";
export function coinModelPath(appId = "runner"): string {
  return modelAssetPath(appId, COIN_MODEL_FILE);
}

/** Runner follow camera for mesh rendering — same eye/target
 * the draw-list projection uses, so coins sit in the track. */
export function runnerCamera3d(s: NativeRunner): Camera3d {
  const alpha = nativeAlpha(s);
  const playerX = s.prevPlayerX + (s.playerX - s.prevPlayerX) * alpha;
  return {
    eye: [
      playerX * 0.45 + s.shake * 0.32 * Math.sin(s.time * 47),
      5.4 + s.shake * 0.22 * Math.cos(s.time * 59),
      8.6,
    ],
    target: [playerX * 0.45, 0.9, -12],
    fov: nativeFov(s),
  };
}

/** Coin entities as glTF mesh instances (spin matches the
 * slice-3 coin quad). Pair with nativeDrawList filtering
 * Material.Coin quads out so coins are not drawn twice. */
export function coinMeshInstances(s: NativeRunner, modelPath: string): MeshInstance[] {
  const alpha = nativeAlpha(s);
  const zLag = s.lastTravel * (1 - alpha);
  const out: MeshInstance[] = [];
  for (const e of s.entities) {
    if (e.kind !== "coin") continue;
    const z = e.z - zLag;
    if (z > 4 || z < -80) continue;
    out.push({
      model: modelPath,
      pos: [e.x, e.y, z],
      rotY: s.time * 4.2 + e.z * 0.35,
      scale: 1,
    });
  }
  return out;
}

/** Drop coin quads (the glTF meshes replace them); shadows and
 * everything else stay. */
export function withoutCoinQuads(quads: Quad[]): Quad[] {
  return quads.filter((q) => q.material !== Material.Coin);
}

/** Serialize a full frame: quads + optional mesh instances and
 * camera3d (protocol.rs parse_frame). drawListJson remains the
 * quads-only form older daemons accept. */
export function frameJson(
  quads: Quad[],
  width: number,
  height: number,
  meshes: MeshInstance[] = [],
  camera?: Camera3d,
  lights?: SceneLights,
): string {
  const r1 = (v: number): number => Math.round(v * 10) / 10;
  const r2 = (v: number): number => Math.round(v * 100) / 100;
  const r3 = (v: number): number => Math.round(v * 1000) / 1000;
  const payload: Record<string, unknown> = {
    w: Math.round(width),
    h: Math.round(height),
    quads: quads.map((q) => [
      r1(q.x),
      r1(q.y),
      r1(q.w),
      r1(q.h),
      q.color,
      r1(q.radius),
      r1(q.z),
      q.material,
      r2(q.phase),
    ]),
  };
  if (meshes.length > 0) {
    if (!camera) throw new Error("frameJson: meshes require a camera3d");
    payload.camera3d = {
      eye: camera.eye.map(r3),
      target: camera.target.map(r3),
      fov: r1(camera.fov),
    };
    payload.meshes = meshes.map((m) => {
      const entry: Record<string, unknown> = {
        model: m.model,
        pos: m.pos.map(r3),
        rotY: r3(m.rotY ?? 0),
        rotX: r3(m.rotX ?? 0),
        scale: r3(m.scale ?? 1),
      };
      if (m.wireframe) entry.wireframe = true;
      if (m.tint) entry.tint = m.tint.map(r3);
      if (m.anim)
        entry.anim = { clip: m.anim.clip, time: r3(m.anim.time), loop: m.anim.loop ?? true };
      if (m.morph && m.morph.length > 0) entry.morph = m.morph.map(r3);
      if (m.castShadow === false) entry.castShadow = false;
      return entry;
    });
  }
  if (lights) payload.lights = lights;
  return JSON.stringify(payload);
}

/** Orbit camera for model viewers (mirror of mesh.rs orbit_eye). */
export function orbitCamera(
  target: [number, number, number],
  yaw: number,
  pitch: number,
  distance: number,
  fov = 50,
): Camera3d {
  const p = Math.max(-1.45, Math.min(1.45, pitch));
  return {
    eye: [
      target[0] + distance * Math.cos(p) * Math.sin(yaw),
      target[1] + distance * Math.sin(p),
      target[2] + distance * Math.cos(p) * Math.cos(yaw),
    ],
    target,
    fov,
  };
}

// --- Scene JSON (editor inspector + cook validation mirror) ---

export interface SceneEntity {
  name: string;
  model?: string;
  position: [number, number, number];
  rotationY?: number;
  scale?: number;
  color?: string;
}

export interface SceneFile {
  name: string;
  entities: SceneEntity[];
}

/** Parse + validate scene JSON; error string or the scene.
 * Same contract as cook.rs validate_scene. */
export function parseSceneJson(
  text: string,
): { scene: SceneFile } | { error: string } {
  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch (e) {
    return { error: "scene is not valid JSON: " + (e instanceof Error ? e.message : String(e)) };
  }
  if (typeof data !== "object" || data === null)
    return { error: "scene must be a JSON object" };
  const root = data as Record<string, unknown>;
  if (!Array.isArray(root.entities)) return { error: "scene missing entities array" };
  const entities: SceneEntity[] = [];
  for (let i = 0; i < root.entities.length; i++) {
    const raw = root.entities[i] as Record<string, unknown>;
    if (typeof raw !== "object" || raw === null)
      return { error: "entity " + i + " must be an object" };
    if (typeof raw.name !== "string" || raw.name === "")
      return { error: "entity " + i + " missing name" };
    const pos = raw.position ?? [0, 0, 0];
    if (
      !Array.isArray(pos) ||
      pos.length !== 3 ||
      pos.some((v) => typeof v !== "number" || !isFinite(v))
    )
      return { error: "entity " + i + " position must be [x,y,z] numbers" };
    if (raw.scale !== undefined && (typeof raw.scale !== "number" || raw.scale <= 0))
      return { error: "entity " + i + " scale must be a positive number" };
    entities.push({
      name: raw.name,
      model: typeof raw.model === "string" ? raw.model : undefined,
      position: [pos[0] as number, pos[1] as number, pos[2] as number],
      rotationY: typeof raw.rotationY === "number" ? raw.rotationY : undefined,
      scale: typeof raw.scale === "number" ? raw.scale : undefined,
      color: typeof raw.color === "string" ? raw.color : undefined,
    });
  }
  return {
    scene: {
      name: typeof root.name === "string" ? root.name : "scene",
      entities,
    },
  };
}

/** Scene entities with models -> mesh instances for a frame.
 * `resolveModel` maps a scene-relative model path to the
 * absolute path the daemon may load. */
export function sceneMeshInstances(
  scene: SceneFile,
  resolveModel: (model: string) => string,
): MeshInstance[] {
  return scene.entities
    .filter((e) => e.model)
    .map((e) => ({
      model: resolveModel(e.model as string),
      pos: e.position,
      rotY: e.rotationY ?? 0,
      scale: e.scale ?? 1,
    }));
}

// --- Asset manifest (cook.rs mirror) ---

export interface CookedAsset {
  path: string;
  kind: string;
  bytes: number;
  sha256: string;
  triangles?: number;
  vertices?: number;
  textures?: number;
  warnings?: string[];
}

export interface AssetManifest {
  version: number;
  totalBytes: number;
  assets: CookedAsset[];
}

export function parseAssetManifest(
  text: string,
): { manifest: AssetManifest } | { error: string } {
  try {
    const data = JSON.parse(text) as AssetManifest;
    if (data.version !== 1 || !Array.isArray(data.assets))
      return { error: "unsupported asset manifest (want version 1)" };
    return { manifest: data };
  } catch (e) {
    return {
      error: "asset manifest is not valid JSON: " + (e instanceof Error ? e.message : String(e)),
    };
  }
}

/** Honest mesh-surface label: model + tris when the daemon
 * rendered meshes, the fallback reason when it did not. */
export function meshLabel(
  reply: { ok: boolean; models?: ModelStats[]; error?: string },
  fallbackReason: string | null,
): string {
  if (fallbackReason) return "glTF meshes off (" + fallbackReason + ") — coin quads";
  if (!reply.ok) return "glTF meshes off (" + (reply.error ?? "daemon error") + ") — coin quads";
  const models = reply.models ?? [];
  if (models.length === 0) return "glTF meshes: none in frame";
  const tris = models.reduce((sum, m) => sum + m.tris, 0);
  const warnings = models.flatMap((m) => m.warnings);
  return (
    "glTF " +
    models.map((m) => m.path.split("/").pop()).join(", ") +
    " · " +
    tris +
    " tris" +
    (warnings.length > 0 ? " · " + warnings.join("; ") : "")
  );
}

// ------------------------------------------------------------------
// Lighting (light.rs mirror): PBR sun + shadow map, point/spot
// ------------------------------------------------------------------

export interface DirectionalLight {
  dir: [number, number, number];
  color?: [number, number, number];
  intensity?: number;
  shadow?: boolean;
  off?: boolean;
}

export interface PointLight {
  pos: [number, number, number];
  color?: [number, number, number];
  intensity?: number;
  range?: number;
}

export interface SpotLight {
  pos: [number, number, number];
  dir: [number, number, number];
  color?: [number, number, number];
  intensity?: number;
  range?: number;
  inner?: number;
  outer?: number;
}

export interface SceneLights {
  sun?: DirectionalLight;
  ambient?: {
    sky?: [number, number, number];
    ground?: [number, number, number];
    intensity?: number;
  };
  points?: PointLight[];
  spots?: SpotLight[];
  shadowCenter?: [number, number, number];
  shadowRadius?: number;
  exposure?: number;
}

/** Runner daytime rig with the shadow cascade fitted around
 * the player (coins/player cast onto the track). */
export function runnerLights(s: NativeRunner): SceneLights {
  return {
    sun: { dir: [0.45, 0.85, 0.55], color: [1, 0.95, 0.85], intensity: 2.6, shadow: true },
    ambient: { sky: [0.55, 0.7, 0.95], ground: [0.35, 0.42, 0.3], intensity: 0.55 },
    shadowCenter: [s.playerX * 0.5, 0, -10],
    shadowRadius: 26,
    exposure: 1,
  };
}

// ------------------------------------------------------------------
// Animation (anim.rs mirror): mixer state the app drives; the
// daemon samples/skins. Sampling math here powers the editor
// preview + gameplay clip selection identically.
// ------------------------------------------------------------------

export type LoopMode = "once" | "repeat" | "pingpong";

export interface AnimationAction {
  clip: string;
  time: number;
  timeScale: number;
  loop: LoopMode;
  weight: number;
  playing: boolean;
  finished: boolean;
}

export interface AnimationMixer {
  actions: AnimationAction[];
  /** Current dominant clip name (for labels). */
  current: string | null;
}

export function newAnimationMixer(): AnimationMixer {
  return { actions: [], current: null };
}

/** Play a clip (hard switch; crossfade weight ramping is the
 * daemon mixer's job when both clips are sent — the app sends
 * the dominant clip per instance). */
export function mixerPlay(
  mixer: AnimationMixer,
  clip: string,
  loop: LoopMode = "repeat",
): AnimationAction {
  const existing = mixer.actions.find((a) => a.clip === clip && a.playing);
  if (existing && mixer.current === clip) return existing;
  const action: AnimationAction = {
    clip,
    time: 0,
    timeScale: 1,
    loop,
    weight: 1,
    playing: true,
    finished: false,
  };
  mixer.actions = [action];
  mixer.current = clip;
  return action;
}

export function mixerUpdate(mixer: AnimationMixer, dt: number): void {
  for (const a of mixer.actions) {
    if (a.playing) a.time += dt * a.timeScale;
  }
}

/** Clip-local sample time (anim.rs Action::sample_time). */
export function actionSampleTime(
  action: AnimationAction,
  duration: number,
): number {
  if (duration <= 0) return 0;
  if (action.loop === "once") return Math.max(0, Math.min(duration, action.time));
  if (action.loop === "repeat") return ((action.time % duration) + duration) % duration;
  const cycle = ((action.time % (duration * 2)) + duration * 2) % (duration * 2);
  return cycle <= duration ? cycle : duration * 2 - cycle;
}

/** Quaternion slerp (anim.rs quat_slerp mirror). */
export function quatSlerp(
  a: [number, number, number, number],
  b: [number, number, number, number],
  t: number,
): [number, number, number, number] {
  const norm = (q: [number, number, number, number]) => {
    const len = Math.hypot(q[0], q[1], q[2], q[3]) || 1;
    return [q[0] / len, q[1] / len, q[2] / len, q[3] / len] as [
      number,
      number,
      number,
      number,
    ];
  };
  const qa = norm(a);
  let qb = norm(b);
  let dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  if (dot < 0) {
    dot = -dot;
    qb = [-qb[0], -qb[1], -qb[2], -qb[3]];
  }
  if (dot > 0.9995) {
    return norm([
      qa[0] + (qb[0] - qa[0]) * t,
      qa[1] + (qb[1] - qa[1]) * t,
      qa[2] + (qb[2] - qa[2]) * t,
      qa[3] + (qb[3] - qa[3]) * t,
    ]);
  }
  const theta = Math.acos(Math.max(-1, Math.min(1, dot)));
  const sinTheta = Math.sin(theta);
  const wa = Math.sin((1 - t) * theta) / sinTheta;
  const wb = Math.sin(t * theta) / sinTheta;
  return [
    qa[0] * wa + qb[0] * wb,
    qa[1] * wa + qb[1] * wb,
    qa[2] * wa + qb[2] * wb,
    qa[3] * wa + qb[3] * wb,
  ];
}

/** The rigged Runner character shipped in the Runner bundle. */
export const RUNNER_MODEL_FILE = "runner.glb";
export function runnerModelPath(appId = "runner"): string {
  return modelAssetPath(appId, RUNNER_MODEL_FILE);
}

/** Animated player mesh instance for the current sim state:
 * run cycle scaled by speed, jump/slide poses, idle at menu,
 * squash morph on landing. Facing -Z (rotY = PI from the
 * camera's view of the model's front). */
export function playerMeshInstance(
  s: NativeRunner,
  mixer: AnimationMixer,
  modelPath: string,
): MeshInstance {
  const alpha = nativeAlpha(s);
  const playerX = s.prevPlayerX + (s.playerX - s.prevPlayerX) * alpha;
  const playerY = s.prevPlayerY + (s.playerY - s.prevPlayerY) * alpha;
  let clip = "idle";
  let loop: LoopMode = "repeat";
  if (s.status === "running") {
    if (s.playerY > 0.05) {
      clip = "jump";
      loop = "once";
    } else if (s.slideLeft > 0) {
      clip = "slide";
      loop = "once";
    } else {
      clip = "run";
    }
  }
  const action = mixerPlay(mixer, clip, loop);
  action.timeScale = clip === "run" ? 0.75 + s.speed / 26 : 1;
  return {
    model: modelPath,
    pos: [playerX, playerY, 0],
    rotY: Math.PI,
    scale: 1,
    anim: { clip, time: action.time, loop: loop === "repeat" },
    morph: [Math.min(1, s.squashLeft / 0.16)],
    castShadow: true,
  };
}

// ------------------------------------------------------------------
// Networking (net.rs mirror): session codes, entity replication
// shapes, snapshot interpolation for ghost rendering. Transport
// lives in sevyn-gamed (NET verb via Sevyn.gameNet); LAN/direct
// only — no NAT traversal, no matchmaking.
// ------------------------------------------------------------------

export interface NetEntity {
  id: number;
  kind: number;
  pos: [number, number, number];
  rotY: number;
  /** Game-packed: [distance, score, clipIndex, clipTime]. */
  custom: [number, number, number, number];
}

export const NET_PLAYER_KIND = 1;
export const RUNNER_CLIPS = ["run", "idle", "jump", "slide"] as const;

const SESSION_DIGITS = "0123456789ABCDEFGHJKMNPQRSTVWXYZ";

/** Decode a session code to "ip:port" (net.rs mirror). */
export function parseSessionCode(code: string): string | null {
  const cleaned = code.replace(/[-\s]/g, "").toUpperCase();
  if (cleaned.length === 0 || cleaned.length > 10) return null;
  let value = BigInt(0);
  for (const c of cleaned) {
    const digit = SESSION_DIGITS.indexOf(c);
    if (digit < 0) return null;
    value = value * BigInt(32) + BigInt(digit);
  }
  const port = Number(value & BigInt(0xffff));
  const ipNum = Number(value >> BigInt(16));
  if (port === 0) return null;
  const ip = [
    (ipNum >>> 24) & 255,
    (ipNum >>> 16) & 255,
    (ipNum >>> 8) & 255,
    ipNum & 255,
  ].join(".");
  return ip + ":" + port;
}

/** Encode "ip:port" as a session code (net.rs mirror). */
export function sessionCode(addr: string): string | null {
  const match = /^(\d+)\.(\d+)\.(\d+)\.(\d+):(\d+)$/.exec(addr.trim());
  if (!match) return null;
  const ip =
    (Number(match[1]) << 24) |
    (Number(match[2]) << 16) |
    (Number(match[3]) << 8) |
    Number(match[4]);
  let value = (BigInt(ip >>> 0) << BigInt(16)) | BigInt(Number(match[5]));
  let chars = "";
  do {
    chars = SESSION_DIGITS[Number(value % BigInt(32))] + chars;
    value /= BigInt(32);
  } while (value > BigInt(0));
  chars = chars.padStart(10, "0");
  return chars.slice(0, 5) + "-" + chars.slice(5);
}

/** Snapshot interpolation buffer (net.rs InterpBuffer mirror). */
export interface InterpBuffer {
  snapshots: { at: number; tick: number; entities: NetEntity[] }[];
}

export function newInterpBuffer(): InterpBuffer {
  return { snapshots: [] };
}

export const NET_INTERP_DELAY = 0.12;

export function interpPush(
  buffer: InterpBuffer,
  now: number,
  tick: number,
  entities: NetEntity[],
): void {
  const last = buffer.snapshots[buffer.snapshots.length - 1];
  if (last && tick <= last.tick) return;
  buffer.snapshots.push({ at: now, tick, entities });
  while (buffer.snapshots.length > 32) buffer.snapshots.shift();
}

export function interpSample(buffer: InterpBuffer, now: number): NetEntity[] {
  const snaps = buffer.snapshots;
  if (snaps.length === 0) return [];
  const newest = snaps[snaps.length - 1];
  const target = Math.min(now - NET_INTERP_DELAY, newest.at);
  let before: (typeof snaps)[number] | undefined;
  let after: (typeof snaps)[number] | undefined;
  for (const snap of snaps) {
    if (snap.at <= target) before = snap;
    else {
      after = snap;
      break;
    }
  }
  if (before && after) {
    const span = Math.max(after.at - before.at, 1e-6);
    const f = Math.max(0, Math.min(1, (target - before.at) / span));
    return after.entities.map((e) => {
      const prev = before.entities.find((x) => x.id === e.id);
      if (!prev) return e;
      return {
        ...e,
        pos: [
          prev.pos[0] + (e.pos[0] - prev.pos[0]) * f,
          prev.pos[1] + (e.pos[1] - prev.pos[1]) * f,
          prev.pos[2] + (e.pos[2] - prev.pos[2]) * f,
        ] as [number, number, number],
        custom: prev.custom.map(
          (c, i) => c + (e.custom[i] - c) * f,
        ) as [number, number, number, number],
      };
    });
  }
  return (before ?? newest).entities;
}

/** Our player as a replicated entity (ghost mode). Distance is
 * the race-progress axis; ghosts render at relative z. */
export function playerNetEntity(s: NativeRunner, peerId: number): NetEntity {
  const clipIndex =
    s.playerY > 0.05 ? 2 : s.slideLeft > 0 ? 3 : s.status === "running" ? 0 : 1;
  return {
    id: 100 + peerId,
    kind: NET_PLAYER_KIND,
    pos: [s.playerX, s.playerY, 0],
    rotY: Math.PI,
    custom: [s.distance, nativeScore(s), clipIndex, s.time],
  };
}

/** Remote ghost as an animated, translucent mesh instance at
 * relative distance to us (ahead = farther -Z). */
export function ghostMeshInstance(
  ghost: NetEntity,
  localDistance: number,
  modelPath: string,
): MeshInstance | null {
  const relativeZ = -(ghost.custom[0] - localDistance);
  if (relativeZ > 6 || relativeZ < -70) return null;
  const clip = RUNNER_CLIPS[Math.round(ghost.custom[2])] ?? "run";
  return {
    model: modelPath,
    pos: [ghost.pos[0], ghost.pos[1], relativeZ],
    rotY: Math.PI,
    scale: 1,
    tint: [0.65, 0.85, 1, 0.55],
    anim: { clip, time: ghost.custom[3], loop: true },
    castShadow: false,
  };
}
