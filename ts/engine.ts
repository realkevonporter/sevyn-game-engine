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
  NightSky: 14,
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
  code?: string;
}): string {
  if (!reply.ok) {
    // Daemon unreachable (host code game-unavailable), daemon up
    // but still probing, and daemon up with no adapter are three
    // different faults — label them differently; the first two
    // heal on their own and the app keeps re-probing.
    if (reply.code === "game-unavailable")
      // Keep the host's errno detail (e.g. connect refused vs
      // socket missing vs timeout) — discarding it left the HUD
      // unable to distinguish a dead daemon from a stolen/stale
      // socket (GF65 dark games, v0.19.0).
      return (
        "game service unreachable — retrying" +
        (reply.error ? ": " + reply.error : "")
      );
    if (reply.code === "probing")
      return "game service probing GPU adapter — retrying";
    return "no wgpu adapter: " + (reply.error ?? "unknown");
  }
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
  | "loop"
  // Legacy engine band names (render the wave-5 voice at
  // 900/2200/3900/5800 rpm under load).
  | "engine-idle"
  | "engine-low"
  | "engine-mid"
  | "engine-high"
  // Wave 5 (2026-12-30): 8 RPM bands x {load, coast/lift}.
  | "engine-900"
  | "engine-900-coast"
  | "engine-1500"
  | "engine-1500-coast"
  | "engine-2200"
  | "engine-2200-coast"
  | "engine-3000"
  | "engine-3000-coast"
  | "engine-3900"
  | "engine-3900-coast"
  | "engine-4800"
  | "engine-4800-coast"
  | "engine-5800"
  | "engine-5800-coast"
  | "engine-6900"
  | "engine-6900-coast"
  | "nitro"
  | "skid"
  | "checkpoint"
  | "countdown"
  | "countdown-go"
  | "finish"
  | "horn"
  | "cash"
  | "night-loop"
  | "city-ambience"
  | "passby"
  | "shift";

/** Engine band centers (rpm) for the wave-5 voice, ascending. */
export const ENGINE_BAND_RPMS = [900, 1500, 2200, 3000, 3900, 4800, 5800, 6900];

/** Band sound name for a center rpm + coast (throttle lift). */
export function engineSoundName(rpm: number, coast: boolean): SoundName {
  return ("engine-" + rpm + (coast ? "-coast" : "")) as SoundName;
}

/** Exact engine-loop length: integer firing cycles nearest
 * 4 s (firing rate = rpm/30 Hz, 4-cyl 4-stroke). */
export function engineLoopSeconds(rpm: number): number {
  const firingHz = rpm / 30;
  return Math.max(1, Math.round(4 * firingHz)) / firingHz;
}

/** (rpm center, load) for engine-voice sounds, else null. */
export function engineVoice(sound: SoundName): [number, number] | null {
  const legacy: Record<string, number> = {
    "engine-idle": 900,
    "engine-low": 2200,
    "engine-mid": 3900,
    "engine-high": 5800,
  };
  if (sound in legacy) return [legacy[sound], 1.0];
  const m = /^engine-(\d+)(-coast)?$/.exec(sound);
  if (!m) return null;
  return [Number(m[1]), m[2] ? 0.25 : 1.0];
}

export const SOUND_DURATIONS: Record<SoundName, number> = {
  coin: 0.28,
  jump: 0.22,
  slide: 0.3,
  land: 0.18,
  crash: 0.6,
  ui: 0.09,
  start: 0.45,
  loop: 8.0,
  "engine-idle": engineLoopSeconds(900),
  "engine-low": engineLoopSeconds(2200),
  "engine-mid": engineLoopSeconds(3900),
  "engine-high": engineLoopSeconds(5800),
  "engine-900": engineLoopSeconds(900),
  "engine-900-coast": engineLoopSeconds(900),
  "engine-1500": engineLoopSeconds(1500),
  "engine-1500-coast": engineLoopSeconds(1500),
  "engine-2200": engineLoopSeconds(2200),
  "engine-2200-coast": engineLoopSeconds(2200),
  "engine-3000": engineLoopSeconds(3000),
  "engine-3000-coast": engineLoopSeconds(3000),
  "engine-3900": engineLoopSeconds(3900),
  "engine-3900-coast": engineLoopSeconds(3900),
  "engine-4800": engineLoopSeconds(4800),
  "engine-4800-coast": engineLoopSeconds(4800),
  "engine-5800": engineLoopSeconds(5800),
  "engine-5800-coast": engineLoopSeconds(5800),
  "engine-6900": engineLoopSeconds(6900),
  "engine-6900-coast": engineLoopSeconds(6900),
  nitro: 0.9,
  skid: 0.8,
  checkpoint: 0.35,
  countdown: 0.18,
  "countdown-go": 0.5,
  finish: 1.2,
  horn: 0.5,
  cash: 0.4,
  "night-loop": 16.0,
  "city-ambience": 16.0,
  passby: 1.1,
  shift: 0.22,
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
  "engine-idle": "engine-idle.wav",
  "engine-low": "engine-low.wav",
  "engine-mid": "engine-mid.wav",
  "engine-high": "engine-high.wav",
  "engine-900": "engine-900.wav",
  "engine-900-coast": "engine-900-coast.wav",
  "engine-1500": "engine-1500.wav",
  "engine-1500-coast": "engine-1500-coast.wav",
  "engine-2200": "engine-2200.wav",
  "engine-2200-coast": "engine-2200-coast.wav",
  "engine-3000": "engine-3000.wav",
  "engine-3000-coast": "engine-3000-coast.wav",
  "engine-3900": "engine-3900.wav",
  "engine-3900-coast": "engine-3900-coast.wav",
  "engine-4800": "engine-4800.wav",
  "engine-4800-coast": "engine-4800-coast.wav",
  "engine-5800": "engine-5800.wav",
  "engine-5800-coast": "engine-5800-coast.wav",
  "engine-6900": "engine-6900.wav",
  "engine-6900-coast": "engine-6900-coast.wav",
  nitro: "nitro.wav",
  skid: "skid.wav",
  checkpoint: "checkpoint.wav",
  countdown: "countdown.wav",
  "countdown-go": "countdown-go.wav",
  finish: "finish.wav",
  horn: "horn.wav",
  cash: "cash.wav",
  "night-loop": "night-loop.wav",
  "city-ambience": "city-ambience.wav",
  passby: "passby.wav",
  shift: "shift.wav",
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

// Wave-5 buffer-rendered voices — mirror of src/audio.rs
// (identical recipes/constants). See audio.rs for the root
// cause writeup: the old engine bands were sine-dominant
// under laptop-speaker cutoff, the menu loop was the loudest
// file in the game, skid/crash were piercing/bodyless.

function rmsOf(pcm: Float32Array): number {
  let sum = 0;
  for (const v of pcm) sum += v * v;
  return Math.sqrt(sum / Math.max(1, pcm.length));
}

function peakOf(pcm: Float32Array): number {
  let peak = 0;
  for (const v of pcm) peak = Math.max(peak, Math.abs(v));
  return peak;
}

function normalizePcm(pcm: Float32Array, targetRmsDb: number, peakCap: number): void {
  const rms = rmsOf(pcm);
  if (rms > 0) {
    const gain = Math.pow(10, targetRmsDb / 20) / rms;
    for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
  }
  const peak = peakOf(pcm);
  if (peak > peakCap) {
    const gain = peakCap / peak;
    for (let i = 0; i < pcm.length; i++) pcm[i] *= gain;
  }
}

function endFades(pcm: Float32Array, fadeSeconds: number): void {
  const fade = Math.min(Math.floor(fadeSeconds * SAMPLE_RATE), Math.floor(pcm.length / 2));
  for (let i = 0; i < fade; i++) {
    const g = i / fade;
    pcm[i] *= g;
    pcm[pcm.length - 1 - i] *= g;
  }
}

function loopedFilteredNoise(count: number, alpha: number, seed: number): Float32Array {
  const xf = Math.floor(0.12 * SAMPLE_RATE);
  const noise = { v: seed };
  let lp = 0;
  const raw = new Float32Array(count + xf);
  for (let i = 0; i < raw.length; i++) {
    lp += alpha * (synthNoise(noise) - lp);
    raw[i] = lp;
  }
  const out = raw.slice(0, count);
  for (let i = 0; i < Math.min(xf, count); i++) {
    const w = i / xf;
    out[i] = raw[i] * w + raw[i + count] * (1 - w);
  }
  return out;
}

/** Synthesized 4-cyl 4-stroke: exhaust firing-pulse harmonic
 * stack (formant-shaped, load-brightened) + crank-rate burble
 * + load-scaled intake noise. RMS -19 dBFS idle load rising
 * to -12 at 6900; coast 5 dB under load. */
function renderEngine(rpm: number, load: number): Float32Array {
  const firingHz = rpm / 30;
  const count = Math.round(engineLoopSeconds(rpm) * SAMPLE_RATE);
  const TABLE = 4096;
  const table = new Float32Array(TABLE);
  for (let k = 1; firingHz * k <= 6500; k++) {
    const fk = firingHz * k;
    const formant =
      0.55 +
      0.9 * Math.exp(-(Math.log2(fk / 130) ** 2) / 0.8) +
      0.75 * Math.exp(-(Math.log2(fk / 460) ** 2) / 0.55) +
      0.35 * Math.exp(-(Math.log2(fk / 1150) ** 2) / 0.7);
    const bright = k === 1 ? 1 : 0.7 + 0.5 * load;
    const amp = (formant / Math.pow(k, 1.02 - 0.28 * load)) * bright;
    const phaseOff = 0.35 * Math.sin(k * 1.7);
    for (let i = 0; i < TABLE; i++) {
      const phase = (i / TABLE) * 2;
      table[i] += amp * Math.sin(phase * k * Math.PI * 2 + phaseOff);
    }
  }
  const amDepth = (0.32 - 0.18 * load) * (1.15 - Math.min(1, rpm / 3500) * 0.55);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const phase = ((firingHz * t) % 2) / 2;
    const pos = phase * TABLE;
    const idx = Math.floor(pos) % TABLE;
    const frac = pos - Math.floor(pos);
    const a = table[idx];
    const b = table[(idx + 1) % TABLE];
    const burble =
      1 - amDepth * 0.5 + amDepth * 0.5 * Math.sin((rpm / 60) * t * Math.PI * 2 + 1.1);
    out[i] = (a + (b - a) * frac) * burble;
  }
  const intakeGain = (0.015 + 0.3 * Math.pow(load, 1.6)) * Math.min(1, rpm / 4200 + 0.25);
  if (intakeGain > 0.001) {
    const fast = loopedFilteredNoise(count, 0.38, 0x5eed);
    const slow = loopedFilteredNoise(count, 0.1, 0x5eed);
    const scale = intakeGain * peakOf(out) * 0.9;
    for (let i = 0; i < count; i++) out[i] += (fast[i] - slow[i]) * scale;
  }
  const rpmFrac = Math.max(0, Math.min(1, (rpm - 900) / 6000));
  normalizePcm(out, -19 + 7 * rpmFrac - (load < 0.5 ? 5 : 0), 0.78);
  endFades(out, 0.003);
  return out;
}

/** Quiet city ambience bed: dark noise wash + traffic swells,
 * no tones, ~14 dB under the idle engine. */
function renderCityAmbience(): Float32Array {
  const count = Math.floor(16 * SAMPLE_RATE);
  const wash = loopedFilteredNoise(count, 0.06, 0x0c17);
  const bandFast = loopedFilteredNoise(count, 0.3, 0x0c17);
  const bandSlow = loopedFilteredNoise(count, 0.07, 0x0c17);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const swell =
      0.78 +
      0.22 * Math.sin((t / 8) * Math.PI * 2) +
      0.14 * Math.sin((t / 3.2) * Math.PI * 2 + 1.3);
    let pass = 0;
    for (const center of [3.1, 9.4, 13.8]) {
      const d = (t - center) / 1.2;
      pass += Math.exp(-d * d);
    }
    out[i] = wash[i] * 2.2 * swell + (bandFast[i] - bandSlow[i]) * (0.05 + 0.22 * pass);
  }
  normalizePcm(out, -33, 0.22);
  endFades(out, 0.005);
  return out;
}

/** AI/traffic doppler pass-by (pitch falls as it passes). */
function renderPassby(): Float32Array {
  const duration = 1.1;
  const count = Math.round(duration * SAMPLE_RATE);
  const noise = { v: 0x9a55 };
  let lpFast = 0;
  let lpSlow = 0;
  let phase = 0;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const frac = t / duration;
    const firingHz = 190 + (135 - 190) * frac;
    phase += firingHz / SAMPLE_RATE;
    let stack = 0;
    for (let k = 1; k <= 14 && firingHz * k <= 5000; k++) {
      const fk = firingHz * k;
      const formant =
        0.55 +
        0.9 * Math.exp(-(Math.log2(fk / 130) ** 2) / 0.8) +
        0.75 * Math.exp(-(Math.log2(fk / 460) ** 2) / 0.55);
      stack +=
        (formant / Math.pow(k, 0.95)) *
        Math.sin(phase * k * Math.PI * 2 + 0.35 * Math.sin(k * 1.7));
    }
    const n = synthNoise(noise);
    lpFast += 0.5 * (n - lpFast);
    lpSlow += 0.09 * (n - lpSlow);
    const swell = Math.pow(Math.sin(frac * Math.PI), 1.5);
    out[i] = (stack * 0.55 + (lpFast - lpSlow) * 0.8) * swell;
  }
  normalizePcm(out, -17, 0.5);
  endFades(out, 0.004);
  return out;
}

/** Upshift cue: exhaust pitch drop + soft clutch thunk. */
function renderShift(): Float32Array {
  const duration = 0.22;
  const count = Math.round(duration * SAMPLE_RATE);
  let phase = 0;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const frac = t / duration;
    const firingHz = 155 + (98 - 155) * Math.min(1, frac);
    phase += firingHz / SAMPLE_RATE;
    let stack = 0;
    for (let k = 1; k <= 10; k++) {
      stack +=
        (1 / Math.pow(k, 0.9)) *
        Math.sin(phase * k * Math.PI * 2 + 0.35 * Math.sin(k * 1.7));
    }
    const thunk = sine(68 * t) * decay(t, 0.09) * 0.5;
    const env = Math.min(1, Math.sin(frac * Math.PI));
    out[i] = (stack * 0.5 + thunk) * env;
  }
  normalizePcm(out, -16, 0.45);
  endFades(out, 0.003);
  return out;
}

/** Tire skid: band-passed noise, no sine squeal. */
function renderSkid(): Float32Array {
  const duration = 0.8;
  const count = Math.round(duration * SAMPLE_RATE);
  const noise = { v: 0x5eed };
  let lpFast = 0;
  let lpSlow = 0;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const n = synthNoise(noise);
    lpFast += 0.3 * (n - lpFast);
    lpSlow += 0.07 * (n - lpSlow);
    const wobble = 0.85 + 0.15 * sine(7 * t);
    out[i] = (lpFast - lpSlow) * wobble * Math.sin((t / duration) * Math.PI);
  }
  normalizePcm(out, -19, 0.38);
  endFades(out, 0.004);
  return out;
}

/** Collision thud: low pitch-drop body + dark crunch. */
function renderCrash(): Float32Array {
  const duration = 0.6;
  const count = Math.round(duration * SAMPLE_RATE);
  const noise = { v: 0x5eed };
  let lp = 0;
  let phase = 0;
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const frac = t / duration;
    phase += (95 - 57 * frac) / SAMPLE_RATE;
    const body = Math.sin(phase * Math.PI * 2) * decay(t, 0.45);
    const n = synthNoise(noise);
    lp += 0.34 * (n - lp);
    const crunch = lp * decay(t, 0.22) * 1.35;
    const tick = t < 0.03 ? (n - lp) * decay(t, 0.03) * 0.25 : 0;
    out[i] = body + crunch + tick;
  }
  normalizePcm(out, -15, 0.62);
  endFades(out, 0.003);
  return out;
}

/** Night-drive loop, softened: pad + soft bass only (square
 * arp/kick/hats removed), RMS-normalized quiet. */
function renderNightLoop(): Float32Array {
  const chords: [number, number[]][] = [
    [73.42, [293.66, 349.23, 440.0]],
    [58.27, [233.08, 293.66, 349.23]],
    [87.31, [349.23, 440.0, 523.25]],
    [65.41, [261.63, 329.63, 392.0]],
  ];
  const count = Math.floor(16 * SAMPLE_RATE);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const t = i / SAMPLE_RATE;
    const chord = Math.min(3, Math.floor(t / 4));
    const [root, pad] = chords[chord];
    const ct = t - chord * 4;
    const eighth = Math.floor(ct / 0.25);
    const bt = ct - eighth * 0.25;
    const bassF = eighth % 8 === 6 ? root * 1.5 : eighth % 4 === 3 ? root * 2 : root;
    const bass = triangle(bassF * bt) * decay(bt, 0.23) * 0.5;
    const padEnv = Math.min(1, ct / 0.6) * Math.max(0, Math.min(1, (4 - ct) / 0.6));
    const padV = pad.reduce((sum, f) => sum + sine(f * t), 0) * 0.16 * padEnv;
    out[i] = bass + padV;
  }
  normalizePcm(out, -27, 0.34);
  endFades(out, 0.005);
  return out;
}

/** Render one sound to mono PCM in [-1, 1]. Deterministic;
 * identical recipes/constants to src/audio.rs. */
export function synthPcm(sound: SoundName, volume = 1): Float32Array {
  const vol = Math.max(0, Math.min(1, volume));
  const voice = engineVoice(sound);
  const buffered =
    voice !== null
      ? renderEngine(voice[0], voice[1])
      : sound === "city-ambience"
        ? renderCityAmbience()
        : sound === "passby"
          ? renderPassby()
          : sound === "shift"
            ? renderShift()
            : sound === "skid"
              ? renderSkid()
              : sound === "crash"
                ? renderCrash()
                : sound === "night-loop"
                  ? renderNightLoop()
                  : null;
  if (buffered !== null) {
    for (let i = 0; i < buffered.length; i++) {
      buffered[i] = Math.max(-1, Math.min(1, buffered[i] * vol));
    }
    return buffered;
  }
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
      case "crash":
        break; // buffer-rendered above
      case "ui":
        v = sine(659.25 * t) * decay(t, duration) * 0.3;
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
        const fade = Math.max(0, Math.min(1, t / 0.003, (duration - t) / 0.003));
        v = loopSample(t, noise, lp) * fade;
        break;
      }
      default:
        break; // engine bands + ambience/passby/shift are buffer-rendered above
      case "nitro": {
        const n = synthNoise(noise);
        const alpha = 0.08 + 0.5 * (t / duration);
        lp.v += alpha * (n - lp.v);
        v =
          (lp.v * 0.72 + sine(48 * t) * decay(t, duration) * 0.38) *
          Math.sin((t / duration) * Math.PI);
        break;
      }
      case "skid":
        break; // buffer-rendered above
      case "checkpoint":
        v =
          t < 0.12
            ? sine(880 * t) * decay(t, 0.12) * 0.28
            : sine(1174.66 * (t - 0.12)) * decay(t - 0.12, duration - 0.12) * 0.28;
        break;
      case "countdown":
        v = (sine(440 * t) * 0.26 + square(440 * t) * 0.05) * decay(t, duration);
        break;
      case "countdown-go":
        v = (square(880 * t) * 0.07 + sine(880 * t) * 0.3) * decay(t, duration);
        break;
      case "finish": {
        const notes = [587.33, 739.99, 880.0, 1174.66];
        const step = duration / 4;
        const idx = Math.min(3, Math.floor(t / step));
        const t2 = t - idx * step;
        v =
          (triangle(notes[idx] * t2) * 0.38 + sine(notes[idx] * 2 * t2) * 0.12) *
          decay(t2, step * 1.8);
        break;
      }
      case "horn": {
        const env =
          t < duration * 0.7
            ? Math.min(1, t / 0.02)
            : decay(t - duration * 0.7, duration * 0.3);
        v =
          (sine(370 * t) * 0.15 +
            sine(466.16 * t) * 0.15 +
            sine(740 * t) * 0.04 +
            sine(932.32 * t) * 0.04) *
          env;
        break;
      }
      case "cash": {
        const notes = [1567.98, 1975.53, 2349.32, 3135.96];
        const step = duration / 4;
        const idx = Math.min(3, Math.floor(t / step));
        const t2 = t - idx * step;
        v = sine(notes[idx] * t2) * decay(t2, step * 1.7) * 0.32;
        break;
      }
      case "night-loop":
      case "city-ambience":
      case "passby":
      case "shift":
        break; // buffer-rendered above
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
  return { volume: 0.7, muted: false, unavailable: null };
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
  /** Local roll (suspension attitude). */
  rotZ?: number;
  scale?: number;
  /** Non-uniform scale override [sx, sy, sz]. */
  scale3?: [number, number, number];
  /** Instance colours for "paint"/"neon" material slots. */
  paint?: [number, number, number];
  neon?: [number, number, number];
  wireframe?: boolean;
  tint?: [number, number, number, number];
  /** Skeletal/morph animation clip to pose in the daemon. */
  anim?: { clip: string; time: number; loop?: boolean };
  /** Morph target weights (editor sliders / gameplay squash). */
  morph?: number[];
  castShadow?: boolean;
  /** Previous-frame instance transform (velocity buffer /
   * motion blur). Send for dynamic objects (cars); omit for
   * static geometry — its velocity is then camera-motion
   * only, which is correct. Missing prev rotations default
   * to the current rotations in the daemon. */
  prevPos?: [number, number, number];
  prevRotY?: number;
  prevRotX?: number;
  prevRotZ?: number;
}

export interface Camera3d {
  eye: [number, number, number];
  target: [number, number, number];
  fov: number;
  /** Previous-frame eye/target (velocity buffer). Send as a
   * pair for motion blur; omit for a static camera. An object
   * moving with the camera then stays sharp while the world
   * smears, from per-object velocity alone. */
  prevEye?: [number, number, number];
  prevTarget?: [number, number, number];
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
export interface StaticSceneUpload {
  id: string;
  meshes: MeshInstance[];
}

export function frameJson(
  quads: Quad[],
  width: number,
  height: number,
  meshes: MeshInstance[] = [],
  camera?: Camera3d,
  lights?: SceneLights,
  staticScene?: StaticSceneUpload,
  useStatic?: string,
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
  const meshEntry = (m: MeshInstance): Record<string, unknown> => {
    const entry: Record<string, unknown> = {
      model: m.model,
      pos: m.pos.map(r3),
      rotY: r3(m.rotY ?? 0),
      rotX: r3(m.rotX ?? 0),
      scale: r3(m.scale ?? 1),
    };
    if (m.rotZ) entry.rotZ = r3(m.rotZ);
    if (m.scale3) entry.scale3 = m.scale3.map(r3);
    if (m.paint) entry.paint = m.paint.map(r3);
    if (m.neon) entry.neon = m.neon.map(r3);
    if (m.wireframe) entry.wireframe = true;
    if (m.tint) entry.tint = m.tint.map(r3);
    if (m.anim)
      entry.anim = { clip: m.anim.clip, time: r3(m.anim.time), loop: m.anim.loop ?? true };
    if (m.morph && m.morph.length > 0) entry.morph = m.morph.map(r3);
    if (m.castShadow === false) entry.castShadow = false;
    if (m.prevPos) entry.prevPos = m.prevPos.map(r3);
    if (m.prevRotY !== undefined) entry.prevRotY = r3(m.prevRotY);
    if (m.prevRotX !== undefined) entry.prevRotX = r3(m.prevRotX);
    if (m.prevRotZ !== undefined) entry.prevRotZ = r3(m.prevRotZ);
    return entry;
  };
  if (meshes.length > 0 || staticScene || useStatic) {
    if (!camera) throw new Error("frameJson: meshes require a camera3d");
    payload.camera3d = {
      eye: camera.eye.map(r3),
      target: camera.target.map(r3),
      fov: r1(camera.fov),
      ...(camera.prevEye && camera.prevTarget
        ? {
            prevEye: camera.prevEye.map(r3),
            prevTarget: camera.prevTarget.map(r3),
          }
        : {}),
    };
    payload.meshes = meshes.map(meshEntry);
    if (staticScene) {
      payload.staticScene = {
        id: staticScene.id,
        meshes: staticScene.meshes.map(meshEntry),
      };
    }
    if (useStatic) payload.useStatic = useStatic;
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
  /** Requested shadow. Honest limit: point cube shadows are
   * not implemented yet — mark streetlights/headlights as
   * spots for real shadow maps. */
  shadow?: boolean;
}

export interface SpotLight {
  pos: [number, number, number];
  dir: [number, number, number];
  color?: [number, number, number];
  intensity?: number;
  range?: number;
  inner?: number;
  outer?: number;
  /** Cast a real perspective shadow map (re-aimed per frame).
   * The first quality.spotShadowCount shadow spots in list
   * order get maps — order nearest-first. */
  shadow?: boolean;
}

/** Frame-graph quality (light.rs RenderQuality mirror).
 * Tier picks the preset; explicit fields override it.
 * SSAO is real at every tier (tier0 quarter-res);
 * ssaoScale 0 / motionBlurSamples 0 / planarScale 0 /
 * volumetricSteps 0 are the explicit off switches. */
export interface RenderQuality {
  /** 0 low, 1 default, 2 high, 3 ultra (v0.24.0). */
  tier?: number;
  ssaoScale?: number;
  motionBlurSamples?: number;
  planarScale?: number;
  volumetricSteps?: number;
  volumetricScale?: number;
  shadowMapSize?: number;
  spotShadowCount?: number;
  spotShadowSize?: number;
  /** Internal render resolution scale 0.5..1 (scene/post
   * targets, composite upscales, HUD native). Tier presets
   * keep 1 — adaptive quality lowers it under load. */
  renderScale?: number;
  /** Temporal anti-aliasing: jittered projection +
   * velocity-reprojected history (on at every tier;
   * false = explicit off for deterministic frames). */
  taa?: boolean;
  /** Steady-state TAA history weight 0..0.98. */
  taaHistoryWeight?: number;
  /** Clustered forward lighting (increment 2): up to 256
   * point+spot lights, frustum-cluster assignment.
   * false = legacy 8+8 uniform path. */
  clustered?: boolean;
  /** Per-cluster light-list cap (overflow counted). */
  maxClusterLights?: number;
  /** Spot shadow atlas edge px (rects shelf-pack). */
  shadowAtlasSize?: number;
  /** Probe GI irradiance grid (hemisphere fallback). */
  probeGi?: boolean;
  /** SSR resolution scale (0 = off) + march steps. */
  ssrScale?: number;
  ssrSteps?: number;
}

/** Adaptive quality (adaptive.rs mirror): the sent quality
 * is the CEILING. The renderer seeds effective quality from
 * the adapter type (Cpu -> tier0 scales, Integrated ->
 * tier1, Discrete -> ceiling) and walks it down/up against
 * the frame-time EMA vs targetMs, in the order planar ->
 * volumetric -> SSAO -> motion -> spot shadows -> render
 * scale, never below tier0 floors, never disabling a
 * feature. Enabled by default at a 33.3 ms (30 fps) target;
 * disable for deterministic frames. STATUS exposes
 * adaptive state + effectiveQuality. */
export interface AdaptiveQuality {
  enabled?: boolean;
  targetMs?: number;
  /** Dynamic resolution scaling: continuous render-scale
   * controller against targetMs (needs TAA on). */
  drs?: boolean;
}

/** Tier presets, identical to RenderQuality::for_tier. */
export function renderQualityForTier(tier: number): Required<RenderQuality> {
  if (tier <= 0)
    return {
      tier: 0, ssaoScale: 0.25, motionBlurSamples: 8, planarScale: 0.5,
      volumetricSteps: 16, volumetricScale: 0.5, shadowMapSize: 1024,
      spotShadowCount: 2, spotShadowSize: 512, renderScale: 1,
      taa: true, taaHistoryWeight: 0.88,
      clustered: true, maxClusterLights: 16, shadowAtlasSize: 1024,
      probeGi: true, ssrScale: 0.5, ssrSteps: 24,
    };
  if (tier >= 3)
    return {
      tier: 3, ssaoScale: 1, motionBlurSamples: 24, planarScale: 1,
      volumetricSteps: 40, volumetricScale: 0.75, shadowMapSize: 4096,
      spotShadowCount: 8, spotShadowSize: 1024, renderScale: 1,
      taa: true, taaHistoryWeight: 0.96,
      clustered: true, maxClusterLights: 128, shadowAtlasSize: 4096,
      probeGi: true, ssrScale: 1, ssrSteps: 96,
    };
  if (tier >= 2)
    return {
      tier: 2, ssaoScale: 1, motionBlurSamples: 16, planarScale: 1,
      volumetricSteps: 40, volumetricScale: 0.5, shadowMapSize: 2048,
      spotShadowCount: 8, spotShadowSize: 1024, renderScale: 1,
      taa: true, taaHistoryWeight: 0.95,
      clustered: true, maxClusterLights: 64, shadowAtlasSize: 4096,
      probeGi: true, ssrScale: 1, ssrSteps: 64,
    };
  return {
    tier: 1, ssaoScale: 0.5, motionBlurSamples: 12, planarScale: 0.5,
    volumetricSteps: 24, volumetricScale: 0.5, shadowMapSize: 2048,
    spotShadowCount: 4, spotShadowSize: 1024, renderScale: 1,
    taa: true, taaHistoryWeight: 0.92,
    clustered: true, maxClusterLights: 32, shadowAtlasSize: 2048,
    probeGi: true, ssrScale: 0.5, ssrSteps: 48,
  };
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
  /** Realism pass atmosphere (protocol.rs parse_lights).
   * heightFalloff: fog density falls exp(-falloff * height
   * above groundY), integrated along the view ray; 0 = flat. */
  fog?: {
    color?: [number, number, number];
    density?: number;
    heightFalloff?: number;
  };
  /** Wet-surface strength 0..1 (streaks + roughness lerp). */
  wetness?: number;
  /** HDR bloom strength 0..1 (bright-pass above ~1.0 linear). */
  bloom?: number;
  /** Scene time seconds (puddle shimmer phase). */
  time?: number;
  /** HDR frame-graph quality tier/scales. Default tier 1. */
  quality?: RenderQuality;
  /** World Y of the ground plane (height fog / planar). */
  groundY?: number;
  /** Clearcoat lobe for paint-slot materials. */
  clearcoat?: { amount?: number; roughness?: number };
  /** Monotonic frame counter (temporal jitter phase). */
  frameIndex?: number;
  /** Motion-blur shutter: fraction of frame velocity
   * integrated (default 0.5 = 180-degree shutter). */
  motionBlurShutter?: number;
  /** Planar reflection switch + frame-time EMA budget (ms)
   * for auto-off. Still gated by wetness in the daemon. */
  planar?: { enabled?: boolean; budgetMs?: number };
  /** Volumetric raymarch strength 0..2 (0 = off). Still
   * gated by fog density in the daemon. */
  volumetric?: { strength?: number };
  /** Adaptive quality ceiling walk (default enabled,
   * 33.3 ms target). See AdaptiveQuality. */
  adaptive?: AdaptiveQuality;
  /** Stable scene/area id for per-scene DRS memory. */
  sceneId?: string;
  /** Probe GI strength 0..2 (0 = hemisphere only). */
  probeGiStrength?: number;
  /** SSR strength 0..1 (confidence blend ceiling). */
  ssrStrength?: number;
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

// ------------------------------------------------------------------
// Vehicle physics + procedural night city (Sevyn Underground,
// 2026-12-26) — mirror of src/vehicle.rs and src/city.rs with
// identical constants. Heading theta: forward = (sin, cos) in
// xz, cars authored nose +Z. pitch nose-up positive (renderer
// rotX = -pitch), roll right-down positive (rotZ = -roll).
// ------------------------------------------------------------------

export const VEHICLE_FIXED_DT = 1 / 60;
export const VEHICLE_GRAVITY = 22;
export const GEAR_TOP_SPEEDS = [11, 15, 23, 33, 45, 59, 75];
export const IDLE_RPM = 900;
export const REDLINE_RPM = 7600;
export const DRIFT_SLIP_RAD = 0.21;
export const DRIFT_MIN_SPEED = 11;
export const REST_HEIGHT = 0.42;
export const WHEEL_RADIUS = 0.34;

export interface VehicleSpec {
  engineAccel: number;
  grip: number;
  topSpeedScale: number;
  brakeAccel: number;
  nitroAccel: number;
  nitroCapacity: number;
  wheelbase: number;
  footprintOffset: number;
  footprintRadius: number;
  mass: number;
}

export const STOCK_VEHICLE_SPEC: VehicleSpec = {
  engineAccel: 16.5,
  grip: 7.5,
  topSpeedScale: 1.0,
  brakeAccel: 24,
  nitroAccel: 9,
  nitroCapacity: 5,
  wheelbase: 2.65,
  footprintOffset: 1.25,
  footprintRadius: 0.98,
  mass: 1.0,
};

export interface VehicleInput {
  steer: number;
  throttle: number;
  brake: number;
  handbrake: boolean;
  nitro: boolean;
  shiftUp: boolean;
  shiftDown: boolean;
}

export const NO_VEHICLE_INPUT: VehicleInput = {
  steer: 0,
  throttle: 0,
  brake: 0,
  handbrake: false,
  nitro: false,
  shiftUp: false,
  shiftDown: false,
};

export interface Vehicle {
  x: number;
  y: number;
  z: number;
  vx: number;
  vy: number;
  vz: number;
  heading: number;
  steerAngle: number;
  gear: number;
  rpm: number;
  manualShift: boolean;
  nitro: number;
  nitroActive: boolean;
  pitch: number;
  pitchVel: number;
  roll: number;
  rollVel: number;
  heave: number;
  heaveVel: number;
  grounded: boolean;
  wheelSpin: number;
  slipAngle: number;
  drifting: boolean;
  shifted: boolean;
  landed: boolean;
  airtime: number;
  prevGroundY: number;
  /** Previous step ground vertical velocity (crest launch). */
  groundVel: number;
}

export function newVehicle(
  x: number,
  z: number,
  heading: number,
  spec: VehicleSpec = STOCK_VEHICLE_SPEC,
): Vehicle {
  return {
    x,
    y: REST_HEIGHT,
    z,
    vx: 0,
    vy: 0,
    vz: 0,
    heading,
    steerAngle: 0,
    gear: 1,
    rpm: IDLE_RPM,
    manualShift: false,
    nitro: spec.nitroCapacity * 0.5,
    nitroActive: false,
    pitch: 0,
    pitchVel: 0,
    roll: 0,
    rollVel: 0,
    heave: 0,
    heaveVel: 0,
    grounded: true,
    wheelSpin: 0,
    slipAngle: 0,
    drifting: false,
    shifted: false,
    landed: false,
    airtime: 0,
    prevGroundY: 0,
    groundVel: 0,
  };
}

export function vehicleForward(v: Vehicle): [number, number] {
  return [Math.sin(v.heading), Math.cos(v.heading)];
}
export function vehicleRight(v: Vehicle): [number, number] {
  return [Math.cos(v.heading), -Math.sin(v.heading)];
}
export function vehicleLocalVelocity(v: Vehicle): [number, number] {
  const [fx, fz] = vehicleForward(v);
  const [rx, rz] = vehicleRight(v);
  return [v.vx * fx + v.vz * fz, v.vx * rx + v.vz * rz];
}
export function vehicleSpeed(v: Vehicle): number {
  return Math.hypot(v.vx, v.vz);
}

const clampN = (v: number, lo: number, hi: number): number =>
  Math.max(lo, Math.min(hi, v));

export function torqueCurve(rpmFrac: number): number {
  const t = clampN(rpmFrac, 0, 1);
  return t < 0.72 ? 0.55 + 0.45 * (t / 0.72) : 1.0 - 0.22 * ((t - 0.72) / 0.28);
}

export function rpmForSpeed(
  spec: VehicleSpec,
  gear: number,
  forwardSpeed: number,
): number {
  const top = GEAR_TOP_SPEEDS[Math.min(6, gear)] * spec.topSpeedScale;
  const floorSpeed =
    gear <= 1 ? 0 : GEAR_TOP_SPEEDS[gear - 1] * spec.topSpeedScale * 0.62;
  const frac =
    top > floorSpeed
      ? clampN((Math.abs(forwardSpeed) - floorSpeed) / (top - floorSpeed), 0, 1)
      : 1;
  return IDLE_RPM + frac * (REDLINE_RPM - IDLE_RPM);
}

/** Advance one fixed step (mirror of vehicle.rs step_vehicle). */
export function stepVehicle(
  v: Vehicle,
  spec: VehicleSpec,
  input: VehicleInput,
  groundHeight: (x: number, z: number) => number,
  dt: number,
): void {
  v.shifted = false;
  v.landed = false;
  let [vf, vl] = vehicleLocalVelocity(v);
  const speed = vehicleSpeed(v);

  const lock = 0.62 - 0.46 * clampN(speed / 70, 0, 1);
  // Sign (mirror of vehicle.rs): forward=(sin,cos) in xz, so
  // heading increase rotates toward +x = screen-LEFT from a
  // chase camera facing +z. Right input (+1) therefore needs
  // a negative steerAngle so heading decreases (yaw right).
  const targetSteer = -clampN(input.steer, -1, 1) * lock;
  const steerRate = Math.abs(targetSteer) > Math.abs(v.steerAngle) ? 5.2 : 7.5;
  v.steerAngle += clampN(targetSteer - v.steerAngle, -steerRate * dt, steerRate * dt);

  const topHere = GEAR_TOP_SPEEDS[Math.min(6, v.gear)] * spec.topSpeedScale;
  if (v.manualShift) {
    if (input.shiftUp && v.gear < 6) {
      v.gear += 1;
      v.shifted = true;
    }
    if (input.shiftDown && v.gear > 1) {
      v.gear -= 1;
      v.shifted = true;
    }
  } else if (v.gear >= 1) {
    if (v.gear < 6 && vf > topHere * 0.985) {
      v.gear += 1;
      v.shifted = true;
    } else if (v.gear > 1) {
      const floorSpeed = GEAR_TOP_SPEEDS[v.gear - 1] * spec.topSpeedScale * 0.55;
      if (vf < floorSpeed) {
        v.gear -= 1;
        v.shifted = true;
      }
    }
  }
  if (v.gear >= 1 && Math.abs(vf) < 0.6 && input.brake > 0.1 && input.throttle < 0.1) {
    v.gear = 0;
  } else if (v.gear === 0 && input.throttle > 0.1 && vf > -0.6) {
    v.gear = 1;
  }
  v.rpm = rpmForSpeed(spec, v.gear, vf);
  if (speed < 1 && input.throttle > 0.1 && v.gear >= 1) {
    v.rpm = Math.max(
      v.rpm,
      IDLE_RPM + input.throttle * (REDLINE_RPM - IDLE_RPM) * 0.85,
    );
  }

  let accel = 0;
  const throttle = clampN(input.throttle, 0, 1);
  const brake = clampN(input.brake, 0, 1);
  if (v.grounded) {
    if (v.gear >= 1) {
      const leverage = Math.pow(GEAR_TOP_SPEEDS[1] / GEAR_TOP_SPEEDS[v.gear], 0.55);
      const rpmFrac = (v.rpm - IDLE_RPM) / (REDLINE_RPM - IDLE_RPM);
      const atLimiter = vf >= topHere && !v.nitroActive;
      if (throttle > 0 && !atLimiter) {
        accel += spec.engineAccel * leverage * torqueCurve(rpmFrac) * throttle;
      }
    } else if (brake > 0 && vf > -GEAR_TOP_SPEEDS[0]) {
      accel -= spec.engineAccel * 0.55 * brake;
    }
    if (v.gear === 0 && throttle > 0 && vf < 0) {
      accel += spec.brakeAccel * 0.75 * throttle;
    }
    if (brake > 0 && vf > 0.4) accel -= spec.brakeAccel * brake;
    if (input.handbrake) {
      accel -= Math.sign(vf) * 7 * clampN(Math.abs(vf) / 8, 0, 1);
    }
  }
  v.nitroActive = input.nitro && v.nitro > 0 && v.gear >= 1 && throttle > 0.05;
  if (v.nitroActive) {
    v.nitro = Math.max(0, v.nitro - dt);
    accel += spec.nitroAccel;
  }
  accel -= vf * Math.abs(vf) * 0.0006;
  if (v.grounded) {
    accel -= vf * 0.03;
    // Slope gravity: hills cost speed, descents gain it
    // (pitch is last step's suspension attitude, which
    // tracks ground pitch; mirror of vehicle.rs).
    accel -= 9.81 * Math.sin(v.pitch);
  }

  const [fx0, fz0] = vehicleForward(v);
  const [rx0, rz0] = vehicleRight(v);
  const prevVf = vf;
  vf += accel * dt;
  const cap =
    v.gear === 0
      ? GEAR_TOP_SPEEDS[0]
      : GEAR_TOP_SPEEDS[6] * spec.topSpeedScale + (v.nitroActive ? 9 : 0);
  vf = v.gear >= 1 ? Math.min(vf, cap) : Math.max(vf, -cap);
  if (brake > 0 && prevVf > 0 && vf < 0 && v.gear >= 1) vf = 0;

  const slipBefore = Math.atan2(vl, Math.max(0.001, Math.abs(vf)));
  let gripRate = spec.grip;
  if (input.handbrake) gripRate *= 0.15;
  else if (Math.abs(slipBefore) > DRIFT_SLIP_RAD && throttle > 0.25) gripRate *= 0.32;
  if (!v.grounded) gripRate = 0;
  const vlAfter = vl * Math.exp(-gripRate * dt);
  if (Math.abs(slipBefore) > DRIFT_SLIP_RAD) {
    vf -= vf * 0.5 * Math.abs(slipBefore) * dt;
  }
  if (throttle === 0 && brake === 0 && Math.abs(vf) < 0.25 && Math.abs(vlAfter) < 0.25) {
    vf = 0;
  }
  v.vx = fx0 * vf + rx0 * vlAfter;
  v.vz = fz0 * vf + rz0 * vlAfter;

  if (v.grounded && Math.abs(vf) > 0.05) {
    let yawRate = (vf / spec.wheelbase) * Math.tan(v.steerAngle);
    const yawCap = 2.6 - 1.5 * clampN(speed / 70, 0, 1);
    if (input.handbrake || Math.abs(slipBefore) > DRIFT_SLIP_RAD) yawRate *= 1.5;
    yawRate = clampN(yawRate, -yawCap, yawCap);
    v.heading += yawRate * dt;
    while (v.heading > Math.PI) v.heading -= Math.PI * 2;
    while (v.heading <= -Math.PI) v.heading += Math.PI * 2;
  }
  const [vfNow, vlNow] = vehicleLocalVelocity(v);
  v.slipAngle =
    Math.atan2(vlNow, Math.max(0.001, Math.abs(vfNow))) * (vfNow < 0 ? -1 : 1);
  v.drifting =
    v.grounded && vfNow > DRIFT_MIN_SPEED && Math.abs(v.slipAngle) > DRIFT_SLIP_RAD;
  if (v.drifting) {
    v.nitro = Math.min(
      spec.nitroCapacity,
      v.nitro + dt * 0.55 * clampN(Math.abs(v.slipAngle) / 0.6, 0.3, 1.6),
    );
  }
  const [fx, fz] = vehicleForward(v);
  const [rx, rz] = vehicleRight(v);

  const halfWb = spec.wheelbase / 2;
  const halfTrack = 0.82;
  // Corners clamped to centre ±1.2 m: a wheel over a deck
  // edge / parapet must not drag the average down 7 m and
  // false-launch the car; centre leaving the deck still
  // drops the average and edge-launches honestly.
  const gCentre = groundHeight(v.x, v.z);
  const corner = (along: number, side: number): number =>
    clampN(
      groundHeight(v.x + fx * along + rx * side, v.z + fz * along + rz * side),
      gCentre - 1.2,
      gCentre + 1.2,
    );
  const gFl = corner(halfWb, -halfTrack);
  const gFr = corner(halfWb, halfTrack);
  const gRl = corner(-halfWb, -halfTrack);
  const gRr = corner(-halfWb, halfTrack);
  const groundAvg = (gFl + gFr + gRl + gRr) / 4;
  const groundPitch = Math.atan2((gFl + gFr) / 2 - (gRl + gRr) / 2, spec.wheelbase);
  const groundRoll = Math.atan2((gFr + gRr) / 2 - (gFl + gRl) / 2, halfTrack * 2);
  const restY = groundAvg + REST_HEIGHT;
  const groundVel = dt > 0 ? (groundAvg - v.prevGroundY) / dt : 0;
  if (v.grounded) {
    const groundDrop = v.prevGroundY - groundAvg;
    // Crest launch: ground was rising under the car and now
    // falls away faster than gravity can follow.
    const crest =
      vf > 7 &&
      v.groundVel > 1.2 &&
      groundVel < v.groundVel - 9.81 * dt;
    // Edge launch: deck/ramp lip — ground drops out from
    // under the car (flat deck edge included, pitch ~0).
    const edge = groundDrop > 0.35 && vf > 3;
    const lip = groundDrop > 0.22 && vf > 7 && v.pitch > 0.03;
    if (crest || edge || lip) {
      v.grounded = false;
      v.vy = crest
        ? v.groundVel
        : Math.max(
            v.groundVel,
            v.pitch > 0.03 ? Math.max(2.2, Math.sin(v.pitch) * vf * 0.92) : 0,
          );
      v.airtime = 0;
    } else {
      v.y = restY + v.heave;
      v.vy = 0;
    }
  }
  v.prevGroundY = groundAvg;
  v.groundVel =
    v.grounded && Math.abs(groundVel) < 30 ? groundVel : 0;
  if (!v.grounded) {
    v.airtime += dt;
    v.vy -= VEHICLE_GRAVITY * dt;
    v.y += v.vy * dt;
    if (v.y <= restY && v.vy <= 0) {
      v.y = restY;
      v.grounded = true;
      v.landed = true;
      v.heaveVel = v.vy * 0.35;
      v.vy = 0;
      if (v.airtime > 0.45) v.nitro = Math.min(spec.nitroCapacity, v.nitro + 0.8);
    }
  }
  const latAccel = vf * ((vf / spec.wheelbase) * Math.tan(v.steerAngle));
  const pitchTarget = v.grounded
    ? groundPitch + clampN(accel, -24, 16) * 0.0035
    : v.pitch * 0.98;
  const rollTarget = v.grounded
    ? -groundRoll - clampN(latAccel, -18, 18) * 0.0042
    : v.roll * 0.98;
  const spring = (
    pos: number,
    vel: number,
    target: number,
    omega: number,
  ): [number, number] => {
    const a = omega * omega * (target - pos) - 2 * 0.72 * omega * vel;
    const vel2 = vel + a * dt;
    return [pos + vel2 * dt, vel2];
  };
  [v.pitch, v.pitchVel] = spring(v.pitch, v.pitchVel, pitchTarget, 7);
  v.pitch = clampN(v.pitch, -0.5, 0.5);
  [v.roll, v.rollVel] = spring(v.roll, v.rollVel, rollTarget, 8);
  v.roll = clampN(v.roll, -0.5, 0.5);
  [v.heave, v.heaveVel] = spring(v.heave, v.heaveVel, 0, 9);
  v.heave = clampN(v.heave, -0.22, 0.22);
  if (v.grounded) v.y = restY + v.heave;

  v.x += v.vx * dt;
  v.z += v.vz * dt;
  v.wheelSpin += (vf / WHEEL_RADIUS) * dt;
  if (Math.abs(v.wheelSpin) > Math.PI * 2 * 64) v.wheelSpin %= Math.PI * 2;
}

export interface Impact {
  strength: number;
  normal: [number, number];
}

/** Shared wall response: push out along the contact normal,
 * kill/reflect the into-surface velocity (restitution 0.22 so
 * a head-on hit stops), scrub the tangent in proportion to
 * impact so a glancing scrape slides along the facade instead
 * of sticking. Returns the into-surface speed (0 = no hit). */
function resolveWallContact(
  v: Vehicle,
  nx: number,
  nz: number,
  penetration: number,
): number {
  v.x += nx * penetration;
  v.z += nz * penetration;
  const into = -(v.vx * nx + v.vz * nz);
  if (into <= 0) return 0;
  const tx = -nz;
  const tz = nx;
  const tangent = v.vx * tx + v.vz * tz;
  const normalAfter = into * 0.22;
  const tangentAfter = tangent * (1 - 0.45 * clampN(into / 14, 0, 1));
  v.vx = nx * normalAfter + tx * tangentAfter;
  v.vz = nz * normalAfter + tz * tangentAfter;
  if (into > 6) v.heaveVel -= Math.min(0.5, into * 0.012);
  return into;
}

/** Two-circle footprint vs AABBs [minX, minZ, maxX, maxZ]. */
export function collideVehicleAabbs(
  v: Vehicle,
  spec: VehicleSpec,
  boxes: [number, number, number, number][],
): Impact {
  let strongest: Impact = { strength: 0, normal: [0, 0] };
  const [fx, fz] = vehicleForward(v);
  for (const [minX, minZ, maxX, maxZ] of boxes) {
    for (const side of [-1, 1]) {
      const cx = v.x + fx * spec.footprintOffset * side;
      const cz = v.z + fz * spec.footprintOffset * side;
      const nearX = clampN(cx, minX, maxX);
      const nearZ = clampN(cz, minZ, maxZ);
      const dx = cx - nearX;
      const dz = cz - nearZ;
      const distSq = dx * dx + dz * dz;
      const radius = spec.footprintRadius;
      if (distSq >= radius * radius) continue;
      let nx: number;
      let nz: number;
      let penetration: number;
      if (distSq > 1e-8) {
        const dist = Math.sqrt(distSq);
        nx = dx / dist;
        nz = dz / dist;
        penetration = radius - dist;
      } else {
        const left = cx - minX;
        const right = maxX - cx;
        const top = cz - minZ;
        const bottom = maxZ - cz;
        const m = Math.min(left, right, top, bottom);
        if (m === left) [nx, nz, penetration] = [-1, 0, left + radius];
        else if (m === right) [nx, nz, penetration] = [1, 0, right + radius];
        else if (m === top) [nx, nz, penetration] = [0, -1, top + radius];
        else [nx, nz, penetration] = [0, 1, bottom + radius];
      }
      const into = resolveWallContact(v, nx, nz, penetration);
      if (into > strongest.strength) strongest = { strength: into, normal: [nx, nz] };
    }
  }
  return strongest;
}

/** A solid footprint outline in world XZ (either winding).
 * Real building footprints and rotated props/cars collide as
 * polygons: an axis-aligned box around a rotated footprint
 * both swallows the street beside it (invisible wall) and,
 * once inset to compensate, lets the car drive metres into
 * the facade (drive-through). The polygon is the wall the
 * player sees. */
export type CollisionPolygon = readonly (readonly [number, number])[];

/** True when (x, z) is inside the polygon (ray cast). */
export function pointInPolygon(
  x: number,
  z: number,
  poly: CollisionPolygon,
): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, zi] = poly[i];
    const [xj, zj] = poly[j];
    if (
      zi > z !== zj > z &&
      x < ((xj - xi) * (z - zi)) / (zj - zi) + xi
    ) {
      inside = !inside;
    }
  }
  return inside;
}

/** Signed distance to the polygon: negative inside, else the
 * distance to the nearest edge. Exported for placement tests
 * (parked cars / props must sit clear of footprints). */
export function polygonDistance(
  x: number,
  z: number,
  poly: CollisionPolygon,
): number {
  let best = Infinity;
  for (let i = 0; i < poly.length; i++) {
    const [ax, az] = poly[i];
    const [bx, bz] = poly[(i + 1) % poly.length];
    const ex = bx - ax;
    const ez = bz - az;
    const lenSq = ex * ex + ez * ez;
    const t =
      lenSq > 1e-12
        ? clampN(((x - ax) * ex + (z - az) * ez) / lenSq, 0, 1)
        : 0;
    const dx = x - (ax + ex * t);
    const dz = z - (az + ez * t);
    best = Math.min(best, dx * dx + dz * dz);
  }
  const dist = Math.sqrt(best);
  return pointInPolygon(x, z, poly) ? -dist : dist;
}

/** Two-circle footprint vs footprint polygons. Each circle is
 * pushed out of the nearest edge; a centre already inside is
 * ejected through that edge (never left embedded, never
 * tunnelled to the far side). Same slide/stop response as
 * collideVehicleAabbs. */
export function collideVehiclePolygons(
  v: Vehicle,
  spec: VehicleSpec,
  polys: readonly CollisionPolygon[],
): Impact {
  let strongest: Impact = { strength: 0, normal: [0, 0] };
  const [fx, fz] = vehicleForward(v);
  const radius = spec.footprintRadius;
  for (const poly of polys) {
    if (poly.length < 3) continue;
    for (const side of [-1, 1]) {
      const cx = v.x + fx * spec.footprintOffset * side;
      const cz = v.z + fz * spec.footprintOffset * side;
      // Nearest point on the outline.
      let nearX = 0;
      let nearZ = 0;
      let bestSq = Infinity;
      for (let i = 0; i < poly.length; i++) {
        const [ax, az] = poly[i];
        const [bx, bz] = poly[(i + 1) % poly.length];
        const ex = bx - ax;
        const ez = bz - az;
        const lenSq = ex * ex + ez * ez;
        const t =
          lenSq > 1e-12
            ? clampN(((cx - ax) * ex + (cz - az) * ez) / lenSq, 0, 1)
            : 0;
        const px = ax + ex * t;
        const pz = az + ez * t;
        const dx = cx - px;
        const dz = cz - pz;
        const distSq = dx * dx + dz * dz;
        if (distSq < bestSq) {
          bestSq = distSq;
          nearX = px;
          nearZ = pz;
        }
      }
      const inside = pointInPolygon(cx, cz, poly);
      const dist = Math.sqrt(bestSq);
      if (!inside && dist >= radius) continue;
      let nx: number;
      let nz: number;
      let penetration: number;
      if (inside) {
        // Eject through the nearest edge: normal points from
        // the centre toward that edge's nearest point.
        if (dist > 1e-6) {
          nx = (nearX - cx) / dist;
          nz = (nearZ - cz) / dist;
        } else {
          nx = -fx;
          nz = -fz;
        }
        penetration = dist + radius;
      } else if (dist > 1e-6) {
        nx = (cx - nearX) / dist;
        nz = (cz - nearZ) / dist;
        penetration = radius - dist;
      } else {
        continue;
      }
      const into = resolveWallContact(v, nx, nz, penetration);
      if (into > strongest.strength) strongest = { strength: into, normal: [nx, nz] };
    }
  }
  return strongest;
}

/** Car-vs-car on the real two-circle footprints (four circle
 * pairs). The old single centre circle (reach = radii + 0.9)
 * fired ~0.6 m before side-by-side bodies touched yet let
 * nose-to-tail bodies overlap ~1.9 m before contact — both
 * read as broken collision. Mass-weighted push-out and an
 * inelastic velocity exchange along the contact normal. */
export function collideVehicles(
  a: Vehicle,
  specA: VehicleSpec,
  b: Vehicle,
  specB: VehicleSpec,
): Impact {
  const [afx, afz] = vehicleForward(a);
  const [bfx, bfz] = vehicleForward(b);
  const reach = specA.footprintRadius + specB.footprintRadius;
  let strongest: Impact = { strength: 0, normal: [0, 0] };
  for (const sideA of [-1, 1]) {
    for (const sideB of [-1, 1]) {
      const ax = a.x + afx * specA.footprintOffset * sideA;
      const az = a.z + afz * specA.footprintOffset * sideA;
      const bx = b.x + bfx * specB.footprintOffset * sideB;
      const bz = b.z + bfz * specB.footprintOffset * sideB;
      const dx = bx - ax;
      const dz = bz - az;
      const distSq = dx * dx + dz * dz;
      if (distSq >= reach * reach || distSq < 1e-8) continue;
      const dist = Math.sqrt(distSq);
      const nx = dx / dist;
      const nz = dz / dist;
      const penetration = reach - dist;
      const totalMass = specA.mass + specB.mass;
      a.x -= nx * penetration * (specB.mass / totalMass);
      a.z -= nz * penetration * (specB.mass / totalMass);
      b.x += nx * penetration * (specA.mass / totalMass);
      b.z += nz * penetration * (specA.mass / totalMass);
      const rel = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz;
      if (rel >= 0) continue;
      const impulse = -rel * 0.72;
      a.vx -= nx * impulse * (specB.mass / totalMass);
      a.vz -= nz * impulse * (specB.mass / totalMass);
      b.vx += nx * impulse * (specA.mass / totalMass);
      b.vz += nz * impulse * (specA.mass / totalMass);
      if (-rel > strongest.strength) {
        strongest = { strength: -rel, normal: [-nx, -nz] };
      }
    }
  }
  return strongest;
}

export function isNearMiss(
  player: Vehicle,
  otherX: number,
  otherZ: number,
  otherVx: number,
  otherVz: number,
): boolean {
  const dx = otherX - player.x;
  const dz = otherZ - player.z;
  const dist = Math.hypot(dx, dz);
  if (dist < 2.6 || dist > 5.2) return false;
  const relSpeed = Math.hypot(player.vx - otherVx, player.vz - otherVz);
  if (relSpeed < 14) return false;
  const [fx, fz] = vehicleForward(player);
  return dx * fx + dz * fz > -1;
}

// --- City (mirror of src/city.rs) ---

export const CITY_BLOCKS = 7;
export const CITY_PITCH = 76;
export const CITY_ROAD_WIDTH = 16;
export const CITY_BLOCK_SIZE = 60;
export const CITY_HALF = 274;
export const CITY_FIRST_LINE = -266;
export const CITY_SEED = 0x5eed2601;
/** Wall-sign variants sign-0..sign-9.glb (mirror of
 * underground_models::SIGN_VARIANTS; v0.27.0: 4 -> 10). */
export const SIGN_VARIANTS = 10;
export const LANE_OFFSET = 4;

export function roadLine(i: number): number {
  return CITY_FIRST_LINE + i * CITY_PITCH;
}
export function nearestLine(v: number): number {
  return Math.max(
    0,
    Math.min(CITY_BLOCKS, Math.round((v - CITY_FIRST_LINE) / CITY_PITCH)),
  );
}

export interface CityBuilding {
  x: number;
  z: number;
  w: number;
  d: number;
  height: number;
  variant: number;
  sign: number;
  signWall: number;
  /** Second wall sign (v0.27.0), -1 = none. Optional so
   * older consumers keep compiling; placement that ignores
   * it renders only the primary sign. */
  sign2?: number;
  signWall2?: number;
}
export interface CityStreetlight {
  x: number;
  z: number;
  heading: number;
}
export interface CityRamp {
  x: number;
  z: number;
  heading: number;
  length: number;
  width: number;
  height: number;
}
export interface Checkpoint {
  x: number;
  z: number;
  heading: number;
}
export interface City {
  buildings: CityBuilding[];
  streetlights: CityStreetlight[];
  ramps: CityRamp[];
  shards: [number, number][];
  plaza: [number, number];
  garage: [number, number];
}

function cityRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff;
    return state / 0x7fffffff;
  };
}

export function generateCity(seed: number = CITY_SEED): City {
  const rng = cityRng(seed);
  const buildings: CityBuilding[] = [];
  const plazaBlock: [number, number] = [5, 2];
  const blockCentre = (bx: number, bz: number): [number, number] => [
    roadLine(bx) + CITY_PITCH / 2,
    roadLine(bz) + CITY_PITCH / 2,
  ];
  const plaza = blockCentre(plazaBlock[0], plazaBlock[1]);
  for (let bz = 0; bz < CITY_BLOCKS; bz++) {
    for (let bx = 0; bx < CITY_BLOCKS; bx++) {
      if (bx === plazaBlock[0] && bz === plazaBlock[1]) continue;
      const [cx, cz] = blockCentre(bx, bz);
      const centreDist = Math.hypot(bx - 3, bz - 3);
      for (let lotZ = 0; lotZ < 2; lotZ++) {
        for (let lotX = 0; lotX < 2; lotX++) {
          const lx = cx - 15 + lotX * 30;
          const lz = cz - 15 + lotZ * 30;
          const w = 19 + rng() * 7;
          const d = 19 + rng() * 7;
          const base = 46 - centreDist * 7;
          const height = clampN(base * (0.55 + rng() * 0.9), 11, 68);
          const variant = Math.floor(rng() * 6) % 6;
          const signRoll = rng();
          // v0.27.0: probability 0.34 -> 0.60, variants 4 -> 10
          // (mirror of city.rs; RNG stream changes vs v0.26).
          const sign =
            signRoll < 0.6 ? Math.floor(rng() * SIGN_VARIANTS) % SIGN_VARIANTS : -1;
          let signWall: number;
          if (lotX === 0 && rng() < 0.5) signWall = 2;
          else if (lotX === 1 && rng() < 0.5) signWall = 3;
          else if (lotZ === 0) signWall = 0;
          else signWall = 1;
          // Second sign (v0.27.0): lot hash, not RNG (mirror of
          // city.rs wrapping_mul(2654435761) >> 24).
          const lotIdx =
            Math.imul((bz * CITY_BLOCKS + bx) * 4 + lotZ * 2 + lotX, 2654435761) >>> 24;
          const sign2 =
            lotIdx % 100 < 30
              ? sign >= 0
                ? (sign + 1 + ((lotIdx >> 3) % 9)) % SIGN_VARIANTS
                : lotIdx % SIGN_VARIANTS
              : -1;
          const signWall2 =
            signWall < 2 ? (lotX === 0 ? 2 : 3) : lotZ === 0 ? 0 : 1;
          buildings.push({
            x: lx, z: lz, w, d, height, variant, sign, signWall, sign2, signWall2,
          });
        }
      }
    }
  }
  const streetlights: CityStreetlight[] = [];
  for (let i = 0; i <= CITY_BLOCKS; i++) {
    const line = roadLine(i);
    let k = 0;
    for (let v = -CITY_HALF + 19; v < CITY_HALF - 10; v += 38) {
      const side = k % 2 === 0 ? 1 : -1;
      const off = CITY_ROAD_WIDTH / 2 + 1.2;
      streetlights.push({
        x: line + side * off,
        z: v,
        heading: side > 0 ? -Math.PI / 2 : Math.PI / 2,
      });
      streetlights.push({
        x: v,
        z: line + side * off,
        heading: side > 0 ? Math.PI : 0,
      });
      k++;
    }
  }
  const ramps: CityRamp[] = [
    { x: plaza[0] - 14, z: plaza[1], heading: Math.PI / 2, length: 13, width: 7, height: 2.4 },
    { x: plaza[0] + 14, z: plaza[1], heading: -Math.PI / 2, length: 13, width: 7, height: 2.4 },
    { x: plaza[0], z: plaza[1] - 14, heading: 0, length: 13, width: 7, height: 2.4 },
    { x: plaza[0], z: plaza[1] + 14, heading: Math.PI, length: 13, width: 7, height: 2.4 },
  ];
  const shards: [number, number][] = [];
  for (const [dx, dz] of [
    [-24, -24],
    [24, -24],
    [-24, 24],
    [24, 24],
    [0, 0],
  ] as [number, number][]) {
    shards.push([plaza[0] + dx, plaza[1] + dz]);
  }
  for (let i = 0; i < 15; i++) {
    const bx = Math.floor(rng() * CITY_BLOCKS) % CITY_BLOCKS;
    const bz = Math.floor(rng() * CITY_BLOCKS) % CITY_BLOCKS;
    const [cx, cz] = blockCentre(bx, bz);
    shards.push([cx + (rng() - 0.5) * 3, cz + (rng() - 0.5) * 3]);
  }
  const garage: [number, number] = [roadLine(1) + LANE_OFFSET, roadLine(6) - 20];
  return { buildings, streetlights, ramps, shards, plaza, garage };
}

export function cityCollisionBoxes(
  city: City,
): [number, number, number, number][] {
  // Authored building models are 24x24 m at the wall plane
  // but ground-floor pilasters/trim reach x +-12.57, z +-13.2
  // (measured from the GLBs): the collider covers the trim
  // the player sees, scaled with the instance, so the nose
  // stops at the facade instead of sinking ~1.3 m into it.
  const boxes: [number, number, number, number][] = city.buildings.map((b) => [
    b.x - b.w / 2 - 0.57 * (b.w / 24),
    b.z - b.d / 2 - 1.2 * (b.d / 24),
    b.x + b.w / 2 + 0.57 * (b.w / 24),
    b.z + b.d / 2 + 1.2 * (b.d / 24),
  ]);
  const h = CITY_HALF;
  const t = 6;
  boxes.push([-h - t, -h - t, h + t, -h]);
  boxes.push([-h - t, h, h + t, h + t]);
  boxes.push([-h - t, -h, -h, h]);
  boxes.push([h, -h, h + t, h]);
  return boxes;
}

export function cityGroundHeight(city: City, x: number, z: number): number {
  let best = 0;
  for (const ramp of city.ramps) {
    const fx = Math.sin(ramp.heading);
    const fz = Math.cos(ramp.heading);
    const rx = Math.cos(ramp.heading);
    const rz = -Math.sin(ramp.heading);
    const dx = x - ramp.x;
    const dz = z - ramp.z;
    const along = dx * fx + dz * fz;
    const side = dx * rx + dz * rz;
    if (
      along < -ramp.length / 2 ||
      along > ramp.length / 2 ||
      Math.abs(side) > ramp.width / 2
    ) {
      continue;
    }
    const t = (along + ramp.length / 2) / ramp.length;
    best = Math.max(best, t * ramp.height);
  }
  return best;
}

export function cityOnRoad(x: number, z: number): boolean {
  const near = (v: number): boolean =>
    Math.abs(v - roadLine(nearestLine(v))) <= CITY_ROAD_WIDTH / 2;
  return near(x) || near(z);
}

const gate = (x: number, z: number, heading: number): Checkpoint => ({
  x,
  z,
  heading,
});

export function circuitRoute(): Checkpoint[] {
  const w = roadLine(2);
  const e = roadLine(5);
  const n = roadLine(2);
  const s = roadLine(5);
  return [
    gate(w, n, Math.PI / 2),
    gate(roadLine(3), n, Math.PI / 2),
    gate(roadLine(4), n, Math.PI / 2),
    gate(e, n, 0),
    gate(e, roadLine(3), 0),
    gate(e, roadLine(4), 0),
    gate(e, s, -Math.PI / 2),
    gate(roadLine(4), s, -Math.PI / 2),
    gate(roadLine(3), s, -Math.PI / 2),
    gate(w, s, Math.PI),
    gate(w, roadLine(4), Math.PI),
    gate(w, roadLine(3), Math.PI),
  ];
}

export function sprintRoute(): Checkpoint[] {
  return [
    gate(roadLine(1), roadLine(6), Math.PI),
    gate(roadLine(1), roadLine(5), Math.PI),
    gate(roadLine(1), roadLine(4), Math.PI / 2),
    gate(roadLine(2), roadLine(4), Math.PI / 2),
    gate(roadLine(3), roadLine(4), Math.PI),
    gate(roadLine(3), roadLine(3), Math.PI / 2),
    gate(roadLine(4), roadLine(3), Math.PI),
    gate(roadLine(4), roadLine(2), Math.PI / 2),
    gate(roadLine(5), roadLine(2), Math.PI),
    gate(roadLine(5), roadLine(1), Math.PI / 2),
    gate(roadLine(6), roadLine(1), Math.PI),
    gate(roadLine(6), roadLine(0), Math.PI),
  ];
}

export function driftRoute(): Checkpoint[] {
  const px = roadLine(5) + 38;
  const pz = roadLine(2) + 38;
  return [
    gate(px - 38, pz - 38, Math.PI / 2),
    gate(px + 38, pz - 38, 0),
    gate(px + 38, pz + 38, -Math.PI / 2),
    gate(px - 38, pz + 38, Math.PI),
  ];
}

export function dragRoute(): Checkpoint[] {
  const z = roadLine(7) - LANE_OFFSET;
  return [
    gate(roadLine(1) + 10, z, Math.PI / 2),
    gate(roadLine(1) + 210, z, Math.PI / 2),
    gate(roadLine(1) + 410, z, Math.PI / 2),
  ];
}

/** Underground model file names shipped in the app bundle. */
export const UNDERGROUND_MODELS = [
  "car-hatch.glb",
  "car-coupe.glb",
  "car-sedan.glb",
  "wheel-0.glb",
  "wheel-1.glb",
  "wheel-2.glb",
  "spoiler-0.glb",
  "spoiler-1.glb",
  "building-0-0.glb",
  "building-0-1.glb",
  "building-0-2.glb",
  "building-0-3.glb",
  "building-1-0.glb",
  "building-1-1.glb",
  "building-1-2.glb",
  "building-1-3.glb",
  "building-2-0.glb",
  "building-2-1.glb",
  "building-2-2.glb",
  "building-2-3.glb",
  "building-3-0.glb",
  "building-3-1.glb",
  "building-3-2.glb",
  "building-3-3.glb",
  "building-4-0.glb",
  "building-4-1.glb",
  "building-4-2.glb",
  "building-4-3.glb",
  "building-5-0.glb",
  "building-5-1.glb",
  "building-5-2.glb",
  "building-5-3.glb",
  "road.glb",
  "intersection.glb",
  "block-base.glb",
  "plaza.glb",
  "ground.glb",
  "streetlight.glb",
  "sign-0.glb",
  "sign-1.glb",
  "sign-2.glb",
  "sign-3.glb",
  "sign-4.glb",
  "sign-5.glb",
  "sign-6.glb",
  "sign-7.glb",
  "sign-8.glb",
  "sign-9.glb",
  "billboard.glb",
  "arch.glb",
  "cone.glb",
  "barrier.glb",
  "ramp.glb",
  "shard.glb",
  "wall.glb",
  "traffic-light.glb",
  "storefront.glb",
  "bench.glb",
  "planter.glb",
  "hydrant.glb",
  "dumpster.glb",
  "bus-stop.glb",
  "glow-cone.glb",
  "skyline.glb",
] as const;

/** Building facade styles (mirror of underground_models.rs
 * BUILDING_STYLES / BUILDING_TIERS): 6 styles x 4 height
 * tiers authored at real floor heights so instance Y-scale
 * stays near 1 and windows keep their shape. */
export const BUILDING_STYLES = 6;
export const BUILDING_TIERS: [number, number][] = [
  [3, 14.8],
  [6, 24.4],
  [10, 37.2],
  [15, 53.2],
];
export function buildingTierForHeight(height: number): number {
  if (height < 19) return 0;
  if (height < 30) return 1;
  if (height < 44.5) return 2;
  return 3;
}
export function buildingAuthoredHeight(tier: number): number {
  return BUILDING_TIERS[Math.min(3, Math.max(0, tier))][1];
}
export function buildingModelName(style: number, tier: number): string {
  return `building-${style % BUILDING_STYLES}-${Math.min(3, tier)}.glb`;
}

// ------------------------------------------------------------------
// Rigid-body physics + world streaming (2026-12-26, engine 0.9.0).
//
// Physics simulation itself is native (src/rigid.rs in
// sevyn-gamed): these are the developer-facing types that
// describe bodies/colliders/joints/raycasts on the wire and in
// scene JSON, mirroring the Rust API 1:1. Streaming policy is
// pure math, so StreamingWorld below is a real implementation
// of the same policy as src/streaming.rs (budget, priority,
// hysteresis, prefetch) for RN-side scene management; the
// native side runs the identical rules for daemon scenes.

export type BodyKind = "static" | "dynamic" | "kinematic";

export type ColliderShape =
  | { kind: "sphere"; radius: number }
  | { kind: "box"; halfExtents: Vec3 }
  | { kind: "capsule"; radius: number; halfHeight: number }
  | {
      kind: "compound";
      children: { shape: Exclude<ColliderShape, { kind: "compound" }>; offset: Vec3 }[];
    };

export interface Collider {
  shape: ColliderShape;
  friction: number;
  restitution: number;
  isTrigger?: boolean;
  /** Collision filtering bitmasks (default all). */
  groups?: number;
  mask?: number;
}

export interface RigidBody {
  id: number;
  kind: BodyKind;
  position: Vec3;
  /** Quaternion [x, y, z, w]. */
  orientation: [number, number, number, number];
  velocity: Vec3;
  angularVelocity: Vec3;
  mass: number;
  collider: Collider;
  linearDamping?: number;
  angularDamping?: number;
  gravityScale?: number;
  /** Swept-AABB continuous collision for fast bodies. */
  ccd?: boolean;
  canSleep?: boolean;
  sleeping?: boolean;
  userData?: number;
}

export type Joint =
  | {
      kind: "distance";
      a: number;
      b: number;
      anchorA: Vec3;
      anchorB: Vec3;
      rest: number;
      min?: number;
      max?: number;
    }
  | { kind: "ball"; a: number; b: number; anchorA: Vec3; anchorB: Vec3 }
  | {
      kind: "hinge";
      a: number;
      b: number;
      anchorA: Vec3;
      anchorB: Vec3;
      axisA: Vec3;
      axisB: Vec3;
      minAngle?: number;
      maxAngle?: number;
      motorSpeed?: number;
      motorMaxImpulse?: number;
    };

export interface PhysicsEvent {
  kind: "contactBegin" | "contactEnd" | "triggerBegin" | "triggerEnd";
  a: number;
  b: number;
  point: Vec3;
  normal: Vec3;
  impulse: number;
}

export interface RaycastHit {
  body: number;
  distance: number;
  point: Vec3;
  normal: Vec3;
}

export const PHYSICS_FIXED_DT = 1 / 60;
export const PHYSICS_SUBSTEPS = 4;
export const PHYSICS_GRAVITY: Vec3 = { x: 0, y: -9.81, z: 0 };

/** Analytic ray vs sphere (mirrors rigid.rs prim_raycast). */
export function raycastSphere(
  origin: Vec3,
  dir: Vec3,
  center: Vec3,
  radius: number,
  maxDist: number,
): { distance: number; normal: Vec3 } | null {
  const len = Math.hypot(dir.x, dir.y, dir.z);
  if (len < 1e-9) return null;
  const d = { x: dir.x / len, y: dir.y / len, z: dir.z / len };
  const oc = { x: origin.x - center.x, y: origin.y - center.y, z: origin.z - center.z };
  const b = oc.x * d.x + oc.y * d.y + oc.z * d.z;
  const c = oc.x * oc.x + oc.y * oc.y + oc.z * oc.z - radius * radius;
  const disc = b * b - c;
  if (disc < 0) return null;
  let t = -b - Math.sqrt(disc);
  if (t < 0) t = -b + Math.sqrt(disc);
  if (t < 0 || t > maxDist) return null;
  const p = { x: origin.x + d.x * t, y: origin.y + d.y * t, z: origin.z + d.z * t };
  const n = { x: p.x - center.x, y: p.y - center.y, z: p.z - center.z };
  const nl = Math.hypot(n.x, n.y, n.z) || 1;
  return { distance: t, normal: { x: n.x / nl, y: n.y / nl, z: n.z / nl } };
}

/** Analytic ray vs axis-aligned box (slab method). */
export function raycastBox(
  origin: Vec3,
  dir: Vec3,
  center: Vec3,
  halfExtents: Vec3,
  maxDist: number,
): { distance: number; normal: Vec3 } | null {
  const len = Math.hypot(dir.x, dir.y, dir.z);
  if (len < 1e-9) return null;
  const d = [dir.x / len, dir.y / len, dir.z / len];
  const o = [origin.x - center.x, origin.y - center.y, origin.z - center.z];
  const half = [halfExtents.x, halfExtents.y, halfExtents.z];
  let tEnter = 0;
  let tExit = maxDist;
  let axis = 0;
  let sign = -1;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]) < 1e-12) {
      if (Math.abs(o[i]) > half[i]) return null;
      continue;
    }
    let t1 = (-half[i] - o[i]) / d[i];
    let t2 = (half[i] - o[i]) / d[i];
    let s = -1;
    if (t1 > t2) {
      [t1, t2] = [t2, t1];
      s = 1;
    }
    if (t1 > tEnter) {
      tEnter = t1;
      axis = i;
      sign = s;
    }
    tExit = Math.min(tExit, t2);
    if (tEnter > tExit) return null;
  }
  if (tEnter > maxDist) return null;
  const normal = { x: 0, y: 0, z: 0 };
  if (axis === 0) normal.x = sign;
  else if (axis === 1) normal.y = sign;
  else normal.z = sign;
  return { distance: tEnter, normal };
}

// ---- Streaming ----

export interface CellCoord {
  x: number;
  z: number;
}
export type CellState = "unloaded" | "queued" | "loading" | "resident" | "unloading";

export interface StreamingCell {
  coord: CellCoord;
  bytes: number;
  lodBytes?: number[];
  itemCount?: number;
  pinned?: boolean;
  state: CellState;
  lod: number;
  priority: number;
}

export interface StreamingConfig {
  cellSize: number;
  budgetBytes: number;
  maxResidentCells: number;
  loadRadius: number;
  unloadRadius: number;
  prefetchTime: number;
  prefetchRadius: number;
  maxConcurrentLoads: number;
  maxLoadsPerUpdate: number;
  maxUnloadsPerUpdate: number;
  autoComplete: boolean;
  lodDistances: number[];
  lodHysteresis: number;
}

export const DEFAULT_STREAMING_CONFIG: StreamingConfig = {
  cellSize: 64,
  budgetBytes: 256 * 1024 * 1024,
  maxResidentCells: 128,
  loadRadius: 256,
  unloadRadius: 320,
  prefetchTime: 2,
  prefetchRadius: 128,
  maxConcurrentLoads: 4,
  maxLoadsPerUpdate: 4,
  maxUnloadsPerUpdate: 8,
  autoComplete: false,
  lodDistances: [80, 160, 320],
  lodHysteresis: 0.1,
};

export interface StreamingUpdate {
  toLoad: CellCoord[];
  toUnload: CellCoord[];
  resident: CellCoord[];
  queued: CellCoord[];
  residentBytes: number;
  budgetDeferred: number;
  overBudget: boolean;
}

export interface StreamingStats {
  registeredCells: number;
  residentCells: number;
  residentBytes: number;
  loadingCells: number;
  queuedCells: number;
  loadsStarted: number;
  loadsCompleted: number;
  unloadsStarted: number;
  evictions: number;
  thrashReloads: number;
  updates: number;
}

export function selectLod(lodDistances: number[], distance: number): number {
  for (let i = 0; i < lodDistances.length; i++) {
    if (distance < lodDistances[i]) return i;
  }
  return lodDistances.length;
}

export function selectLodWithHysteresis(
  lodDistances: number[],
  current: number,
  distance: number,
  hysteresis: number,
): number {
  const raw = selectLod(lodDistances, distance);
  if (raw === current) return current;
  if (raw > current) {
    if (current < lodDistances.length && distance < lodDistances[current] * (1 + hysteresis)) {
      return current;
    }
  } else if (raw < lodDistances.length && distance > lodDistances[raw] * (1 - hysteresis)) {
    return current;
  }
  return raw;
}

/** Six-plane frustum; plane [nx, ny, nz, d], inside n·p+d >= 0. */
export interface Frustum {
  planes: [number, number, number, number][];
}

export function frustumFromCamera(
  position: Vec3,
  forward: Vec3,
  up: Vec3,
  fovY: number,
  aspect: number,
  near: number,
  far: number,
): Frustum {
  const norm = (v: Vec3): Vec3 => {
    const l = Math.hypot(v.x, v.y, v.z) || 1;
    return { x: v.x / l, y: v.y / l, z: v.z / l };
  };
  const cross = (a: Vec3, b: Vec3): Vec3 => ({
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  });
  const add = (a: Vec3, b: Vec3): Vec3 => ({ x: a.x + b.x, y: a.y + b.y, z: a.z + b.z });
  const scale = (a: Vec3, s: number): Vec3 => ({ x: a.x * s, y: a.y * s, z: a.z * s });
  const f = norm(forward);
  const right = norm(cross(f, up));
  const trueUp = cross(right, f);
  const tanY = Math.tan(fovY / 2);
  const tanX = tanY * aspect;
  const plane = (normal: Vec3, point: Vec3): [number, number, number, number] => {
    const n = norm(normal);
    return [n.x, n.y, n.z, -(n.x * point.x + n.y * point.y + n.z * point.z)];
  };
  return {
    planes: [
      plane(f, add(position, scale(f, near))),
      plane(scale(f, -1), add(position, scale(f, far))),
      plane(add(right, scale(f, tanX)), position),
      plane(add(scale(right, -1), scale(f, tanX)), position),
      plane(add(trueUp, scale(f, tanY)), position),
      plane(add(scale(trueUp, -1), scale(f, tanY)), position),
    ],
  };
}

export function frustumIntersectsSphere(
  frustum: Frustum,
  center: Vec3,
  radius: number,
): boolean {
  return frustum.planes.every(
    (pl) => pl[0] * center.x + pl[1] * center.y + pl[2] * center.z + pl[3] >= -radius,
  );
}

export interface InstancedProp {
  model: number;
  lod: number;
  position: Vec3;
  rotationY: number;
  scale: number;
}
export interface InstanceBatch {
  model: number;
  lod: number;
  /** [x, y, z, rotationY, scale] per instance. */
  transforms: [number, number, number, number, number][];
}

export function batchInstances(props: InstancedProp[]): InstanceBatch[] {
  const groups = new Map<string, InstanceBatch>();
  for (const prop of props) {
    const key = `${prop.model}:${prop.lod}`;
    let batch = groups.get(key);
    if (!batch) {
      batch = { model: prop.model, lod: prop.lod, transforms: [] };
      groups.set(key, batch);
    }
    batch.transforms.push([
      prop.position.x,
      prop.position.y,
      prop.position.z,
      prop.rotationY,
      prop.scale,
    ]);
  }
  return [...groups.values()].sort((a, b) => a.model - b.model || a.lod - b.lod);
}

/**
 * Streaming policy mirror of src/streaming.rs: same wanted /
 * retained / priority / budget / eviction rules. The caller
 * does the real asset work for toLoad/toUnload and reports
 * completion with markLoaded/markUnloaded (or autoComplete).
 */
export class StreamingWorld {
  readonly config: StreamingConfig;
  private cells = new Map<string, StreamingCell & { lastUnloadedTick: number | null }>();
  private tick = 0;
  private loadsStarted = 0;
  private loadsCompleted = 0;
  private unloadsStarted = 0;
  private evictions = 0;
  private thrashReloads = 0;

  constructor(config: Partial<StreamingConfig> = {}) {
    this.config = { ...DEFAULT_STREAMING_CONFIG, ...config };
    if (this.config.unloadRadius <= this.config.loadRadius) {
      this.config.unloadRadius = this.config.loadRadius * 1.25;
    }
  }

  private key(coord: CellCoord): string {
    return `${coord.x},${coord.z}`;
  }
  register(cell: Omit<StreamingCell, "state" | "lod" | "priority">): void {
    this.cells.set(this.key(cell.coord), {
      ...cell,
      state: "unloaded",
      lod: 0,
      priority: Infinity,
      lastUnloadedTick: null,
    });
  }
  cell(coord: CellCoord): StreamingCell | undefined {
    return this.cells.get(this.key(coord));
  }
  coordForPosition(pos: Vec3): CellCoord {
    return {
      x: Math.floor(pos.x / this.config.cellSize),
      z: Math.floor(pos.z / this.config.cellSize),
    };
  }
  markLoaded(coord: CellCoord): void {
    const cell = this.cells.get(this.key(coord));
    if (cell && cell.state === "loading") {
      cell.state = "resident";
      this.loadsCompleted++;
    }
  }
  markUnloaded(coord: CellCoord): void {
    const cell = this.cells.get(this.key(coord));
    if (cell && cell.state === "unloading") {
      cell.state = "unloaded";
      cell.lastUnloadedTick = this.tick;
    }
  }
  private distanceToCell(pos: Vec3, coord: CellCoord): number {
    const s = this.config.cellSize;
    const minX = coord.x * s;
    const minZ = coord.z * s;
    const dx = Math.max(minX - pos.x, pos.x - (minX + s), 0);
    const dz = Math.max(minZ - pos.z, pos.z - (minZ + s), 0);
    return Math.hypot(dx, dz);
  }
  private cost(cell: StreamingCell): number {
    if (!cell.lodBytes || cell.lodBytes.length === 0) return cell.bytes;
    return cell.lodBytes[Math.min(cell.lod, cell.lodBytes.length - 1)];
  }
  private residentBytes(): number {
    let total = 0;
    for (const cell of this.cells.values()) {
      if (cell.state === "resident" || cell.state === "loading") total += this.cost(cell);
    }
    return total;
  }
  private residentCount(): number {
    let total = 0;
    for (const cell of this.cells.values()) {
      if (cell.state === "resident" || cell.state === "loading") total++;
    }
    return total;
  }

  update(viewer: Vec3, viewerVelocity: Vec3, frustum?: Frustum): StreamingUpdate {
    this.tick++;
    if (this.config.autoComplete) {
      for (const cell of this.cells.values()) {
        this.markLoaded(cell.coord);
        this.markUnloaded(cell.coord);
      }
    }
    const lookahead: Vec3 = {
      x: viewer.x + viewerVelocity.x * this.config.prefetchTime,
      y: viewer.y,
      z: viewer.z + viewerVelocity.z * this.config.prefetchTime,
    };
    interface Scored {
      cell: StreamingCell & { lastUnloadedTick: number | null };
      priority: number;
      distance: number;
      wanted: boolean;
      retained: boolean;
    }
    const scored: Scored[] = [];
    for (const cell of this.cells.values()) {
      const dist = this.distanceToCell(viewer, cell.coord);
      const distLook = this.distanceToCell(lookahead, cell.coord);
      const center: Vec3 = {
        x: (cell.coord.x + 0.5) * this.config.cellSize,
        y: 0,
        z: (cell.coord.z + 0.5) * this.config.cellSize,
      };
      const inFrustum = !frustum || frustumIntersectsSphere(frustum, center, this.config.cellSize);
      const wanted =
        !!cell.pinned || dist <= this.config.loadRadius || distLook <= this.config.prefetchRadius;
      const retained = !!cell.pinned || dist <= this.config.unloadRadius || wanted;
      let priority = Math.min(dist, distLook + this.config.cellSize * 0.5);
      if (!inFrustum) priority += this.config.cellSize;
      if (cell.pinned) priority -= 1e6;
      cell.priority = priority;
      cell.lod = selectLodWithHysteresis(
        this.config.lodDistances,
        cell.lod,
        dist,
        this.config.lodHysteresis,
      );
      scored.push({ cell, priority, distance: dist, wanted, retained });
    }
    const result: StreamingUpdate = {
      toLoad: [],
      toUnload: [],
      resident: [],
      queued: [],
      residentBytes: 0,
      budgetDeferred: 0,
      overBudget: false,
    };
    const byCoord = (a: Scored, b: Scored) =>
      a.cell.coord.x - b.cell.coord.x || a.cell.coord.z - b.cell.coord.z;
    const unloadCandidates = scored
      .filter((s) => !s.retained && (s.cell.state === "resident" || s.cell.state === "loading"))
      .sort((a, b) => b.distance - a.distance || byCoord(a, b));
    for (const s of unloadCandidates.slice(0, this.config.maxUnloadsPerUpdate)) {
      s.cell.state = "unloading";
      this.unloadsStarted++;
      result.toUnload.push(s.cell.coord);
    }
    const loadCandidates = scored
      .filter((s) => s.wanted && (s.cell.state === "unloaded" || s.cell.state === "queued"))
      .sort((a, b) => a.priority - b.priority || byCoord(a, b));
    let loadingNow = [...this.cells.values()].filter((c) => c.state === "loading").length;
    for (const s of loadCandidates) {
      const cost = this.cost(s.cell);
      const fits =
        this.residentBytes() + cost <= this.config.budgetBytes &&
        this.residentCount() + 1 <= this.config.maxResidentCells;
      if (!fits && !s.cell.pinned) {
        const evictable = scored
          .filter((e) => !e.wanted && !e.cell.pinned && e.cell.state === "resident")
          .sort((a, b) => b.distance - a.distance || byCoord(a, b));
        let freed = false;
        for (const e of evictable) {
          if (result.toUnload.length >= this.config.maxUnloadsPerUpdate) break;
          e.cell.state = "unloading";
          this.unloadsStarted++;
          this.evictions++;
          result.toUnload.push(e.cell.coord);
          if (
            this.residentBytes() + cost <= this.config.budgetBytes &&
            this.residentCount() + 1 <= this.config.maxResidentCells
          ) {
            freed = true;
            break;
          }
        }
        if (!freed) {
          s.cell.state = "queued";
          result.budgetDeferred++;
          continue;
        }
      }
      if (
        loadingNow >= this.config.maxConcurrentLoads ||
        result.toLoad.length >= this.config.maxLoadsPerUpdate
      ) {
        s.cell.state = "queued";
        continue;
      }
      if (s.cell.lastUnloadedTick !== null && this.tick - s.cell.lastUnloadedTick <= 120) {
        this.thrashReloads++;
      }
      s.cell.state = "loading";
      loadingNow++;
      this.loadsStarted++;
      result.toLoad.push(s.cell.coord);
    }
    for (const s of scored) {
      if (!s.wanted && s.cell.state === "queued") s.cell.state = "unloaded";
    }
    for (const cell of this.cells.values()) {
      if (cell.state === "resident") result.resident.push(cell.coord);
      if (cell.state === "queued") result.queued.push(cell.coord);
    }
    result.residentBytes = this.residentBytes();
    result.overBudget = result.residentBytes > this.config.budgetBytes;
    return result;
  }

  stats(): StreamingStats {
    const stats: StreamingStats = {
      registeredCells: this.cells.size,
      residentCells: 0,
      residentBytes: 0,
      loadingCells: 0,
      queuedCells: 0,
      loadsStarted: this.loadsStarted,
      loadsCompleted: this.loadsCompleted,
      unloadsStarted: this.unloadsStarted,
      evictions: this.evictions,
      thrashReloads: this.thrashReloads,
      updates: this.tick,
    };
    for (const cell of this.cells.values()) {
      if (cell.state === "resident") {
        stats.residentCells++;
        stats.residentBytes += this.cost(cell);
      } else if (cell.state === "loading") stats.loadingCells++;
      else if (cell.state === "queued") stats.queuedCells++;
    }
    return stats;
  }
}

// ------------------------------------------------------------------
// Increment 2 systems (v0.12.0): animation graph, nav/AI,
// spatial audio — TS shapes mirroring the Rust modules
// (anim_graph.rs / ik.rs / nav.rs / spatial_audio.rs).
// The native daemon owns simulation; these types + pure
// helpers let RN code author graphs/worlds and predict
// parameters identically.
// ------------------------------------------------------------------

/** One weighted clip sample from the animation graph
 * (StateMachine.update / blend spaces in anim_graph.rs). */
export interface AnimSample {
  clip: number;
  /** Clip-local seconds (loop-wrapped by the graph). */
  time: number;
  weight: number;
}

export type AnimCondition =
  | { kind: "bool"; name: string; value: boolean }
  | { kind: "floatGreater"; name: string; value: number }
  | { kind: "floatLess"; name: string; value: number }
  | { kind: "trigger"; name: string };

export interface AnimTransition {
  /** Source state index, or -1 for ANY state. */
  from: number;
  to: number;
  conditions: AnimCondition[];
  /** Crossfade seconds. */
  fadeSeconds: number;
  /** Normalized exit time 0..1, or null = immediate. */
  exitTime: number | null;
  priority: number;
}

export interface AnimStateDef {
  name: string;
  clip: number;
  /** Clip duration seconds (graph clock). */
  duration: number;
  looping: boolean;
  speed: number;
}

/** 1D blend-space weights (anim_graph.rs BlendSpace1D
 * mirror): points sorted by param, linear between
 * neighbours, clamped at the ends. */
export function blendSpace1DWeights(
  points: { param: number; clip: number }[],
  param: number,
): { clip: number; weight: number }[] {
  if (points.length === 0) return [];
  const sorted = [...points].sort((a, b) => a.param - b.param);
  if (param <= sorted[0].param) return [{ clip: sorted[0].clip, weight: 1 }];
  const last = sorted[sorted.length - 1];
  if (param >= last.param) return [{ clip: last.clip, weight: 1 }];
  for (let i = 0; i + 1 < sorted.length; i++) {
    const a = sorted[i];
    const b = sorted[i + 1];
    if (param >= a.param && param <= b.param) {
      const t = (param - a.param) / Math.max(b.param - a.param, 1e-6);
      return [
        { clip: a.clip, weight: 1 - t },
        { clip: b.clip, weight: t },
      ].filter((w) => w.weight > 0);
    }
  }
  return [{ clip: last.clip, weight: 1 }];
}

/** Navmesh polygon (navmesh.rs): convex verts in XZ plane
 * as [x, z] pairs; adjacency derives from shared edges. */
export interface NavPolygonDef {
  verts: [number, number][];
}

export interface AgentDef {
  pos: [number, number];
  radius: number;
  maxSpeed: number;
  goal?: [number, number];
}

/** Behavior-tree node (behavior.rs mirror; leaves are
 * named actions/conditions the game resolves). */
export type BehaviorNode =
  | { kind: "sequence"; children: BehaviorNode[] }
  | { kind: "reactiveSequence"; children: BehaviorNode[] }
  | { kind: "selector"; children: BehaviorNode[] }
  | { kind: "parallel"; children: BehaviorNode[]; successThreshold: number; failureThreshold: number }
  | { kind: "inverter"; child: BehaviorNode }
  | { kind: "succeeder"; child: BehaviorNode }
  | { kind: "repeater"; child: BehaviorNode; count: number | null }
  | { kind: "blackboardGate"; key: string; child: BehaviorNode }
  | { kind: "action"; name: string }
  | { kind: "condition"; name: string };

export interface SpatialAudioSource {
  /** Sound name (audio.rs Sound). */
  sound: string;
  pos: [number, number, number];
  velocity?: [number, number, number];
  volume?: number;
  /** Raycast blockers (thickness m, absorption 0..1). */
  blockers?: { thickness: number; absorption: number }[];
}

export interface SpatialAudioParams {
  distance: number;
  azimuthRad: number;
  leftGain: number;
  rightGain: number;
  /** Inverse-distance attenuation (ref 1 m). */
  attenuation: number;
}

/** Spatialization parameters (spatial_audio.rs spatialize
 * + inverse attenuation mirror): equal-power pan, ILD
 * head-shadow half-applied, rear damping. ITD/occlusion/
 * doppler resolve in the native renderer. */
export function spatialAudioParams(
  listenerPos: [number, number, number],
  listenerForward: [number, number, number],
  sourcePos: [number, number, number],
): SpatialAudioParams {
  const to: [number, number, number] = [
    sourcePos[0] - listenerPos[0],
    sourcePos[1] - listenerPos[1],
    sourcePos[2] - listenerPos[2],
  ];
  const distance = Math.hypot(to[0], to[1], to[2]);
  const fl = Math.hypot(...listenerForward) || 1;
  const fwd: [number, number, number] = [
    listenerForward[0] / fl,
    listenerForward[1] / fl,
    listenerForward[2] / fl,
  ];
  // right = forward x up(0,1,0)
  const right: [number, number, number] = [-fwd[2], 0, fwd[0]];
  const dir: [number, number, number] =
    distance < 1e-6 ? fwd : [to[0] / distance, to[1] / distance, to[2] / distance];
  const f = dir[0] * fwd[0] + dir[1] * fwd[1] + dir[2] * fwd[2];
  const r = dir[0] * right[0] + dir[1] * right[1] + dir[2] * right[2];
  const azimuth = Math.atan2(r, f);
  const pan = Math.sin(azimuth);
  const angle = ((pan + 1) * Math.PI) / 4;
  let left = Math.cos(angle);
  let rightGain = Math.sin(angle);
  const ildDb = 14 * Math.sin(Math.max(-Math.PI / 2, Math.min(Math.PI / 2, azimuth)));
  const shadow = Math.pow(10, (-Math.abs(ildDb) * 0.5) / 20);
  if (azimuth > 0) left *= shadow;
  else rightGain *= shadow;
  const rearDamping = 1 - 0.35 * Math.max(0, Math.min(1, -f));
  const dc = Math.max(1, Math.min(distance, 200));
  return {
    distance,
    azimuthRad: azimuth,
    leftGain: left * rearDamping,
    rightGain: rightGain * rearDamping,
    attenuation: 1 / dc,
  };
}

/** Clustered-forward caps (light.rs mirror). */
export const MAX_CLUSTER_LIGHTS = 256;
export const MAX_SPOT_SHADOWS = 8;
// --- World protocol (v0.15.0): daemon-rendered v0.13/v0.14 systems ---
//
// Append to ts/engine.ts (expects frameJson/Quad/MeshInstance/
// Camera3d/SceneLights/StaticSceneUpload in scope). The daemon
// (sevyn-gamed, world.rs) expands the "world" object into
// procedural meshes from the real terrain/water-sky/vegetation/
// crowd-traffic/character/ragdoll/cloth modules. An old daemon
// (pre-v0.15 pin) ignores the unknown key and renders none of
// it — worldLabel() keeps that honest instead of letting a knob
// mirror pose as daemon rendering.

export interface WorldTerrain {
  seed?: number;
  size?: number;
  amplitude?: number;
  center?: [number, number];
  chunks?: number;
}
export interface WorldWater {
  level?: number;
  size?: number;
  center?: [number, number];
  waves?: number;
}
export interface WorldSky {
  timeHours?: number;
  latitude?: number;
  dayOfYear?: number;
  driveLights?: boolean;
}
export interface WorldVegetation {
  density?: number;
  seed?: number;
  maxInstances?: number;
  windSpeed?: number;
}
export interface WorldCrowd {
  pedestrians?: number;
  vehicles?: number;
  seed?: number;
  area?: number;
  center?: [number, number];
}
export interface WorldActor {
  /** Stable sync id (v0.16); absent = stateless actor. */
  id?: string;
  /** Monotonic per-actor sequence; stale updates rejected. */
  seq?: number;
  /** Velocity m/s for daemon dead-reckoning. */
  vel?: [number, number, number];
  kind: "character" | "ragdoll" | "cloth" | "vehicle";
  pos: [number, number, number];
  rotY?: number;
  color?: [number, number, number];
  blend?: number;
  impulse?: [number, number, number];
  simSeconds?: number;
  width?: number;
  height?: number;
  wind?: [number, number, number];
  /** Vehicle (v0.18.0): heading radians, forward =
   * (sin, cos) in xz. Falls back to rotY on the daemon. */
  heading?: number;
  /** Driver input for the daemon stateless re-sim
   * (simSeconds > 0); ignored at simSeconds 0, which
   * renders exactly at the synced pose. */
  steer?: number;
  throttle?: number;
  brake?: number;
  handbrake?: boolean;
  nitro?: boolean;
  /** Suspension attitude (pitch nose-up +, roll
   * right-down +, radians) + render wheel state for
   * the synced-pose path. */
  pitch?: number;
  roll?: number;
  steerAngle?: number;
  wheelSpin?: number;
}

/** Build a vehicle world actor from Underground vehicle
 * state (v0.18.0 sync kind). `seq` must increase per id;
 * the daemon rejects stale seqs and dead-reckons by vel.
 * simSeconds 0 (default) = sender simulated, daemon
 * renders the synced pose; >0 = daemon re-sims with the
 * driver input for that long from the synced pose. */
export function vehicleActor(opts: {
  id: string;
  seq: number;
  pos: [number, number, number];
  heading: number;
  vel: [number, number, number];
  color?: [number, number, number];
  steer?: number;
  throttle?: number;
  brake?: number;
  handbrake?: boolean;
  nitro?: boolean;
  pitch?: number;
  roll?: number;
  steerAngle?: number;
  wheelSpin?: number;
  simSeconds?: number;
}): WorldActor {
  return {
    id: opts.id,
    seq: opts.seq,
    kind: "vehicle",
    pos: opts.pos,
    heading: opts.heading,
    vel: opts.vel,
    color: opts.color,
    steer: opts.steer,
    throttle: opts.throttle,
    brake: opts.brake,
    handbrake: opts.handbrake,
    nitro: opts.nitro,
    pitch: opts.pitch,
    roll: opts.roll,
    steerAngle: opts.steerAngle,
    wheelSpin: opts.wheelSpin,
    simSeconds: opts.simSeconds ?? 0,
  };
}
export interface WorldStreaming {
  cellSize?: number;
  hlod?: boolean;
  virtualGeometry?: boolean;
  virtualTexture?: boolean;
  gpuVirtual?: boolean;
  textureBudgetMb?: number;
  /** Residency planning (v0.16). */
  focus?: [number, number];
  radius?: number;
  budgetMb?: number;
  cells?: WorldStreamCell[];
}
export interface WorldRequest {
  v?: 1;
  tier?: 0 | 1 | 2;
  time?: number;
  terrain?: WorldTerrain;
  water?: WorldWater;
  sky?: WorldSky;
  vegetation?: WorldVegetation;
  crowd?: WorldCrowd;
  actors?: WorldActor[];
  streaming?: WorldStreaming;
  cinematic?: WorldCinematic;
}

export interface WorldStreamCell {
  id: number;
  center: [number, number];
  bytes: number;
  tris?: number;
}

export interface WorldCinematic {
  t: number;
  prevT?: number;
  duration: number;
  blendIn?: number;
  blendOut?: number;
  camera?: Array<{ t: number; pos: [number,number,number]; lookAt?: [number,number,number]; fov?: number; roll?: number; easing?: string }>;
  subtitles?: Array<{ start: number; end: number; speaker?: string; text: string }>;
  events?: Array<{ t: number; name: string; actor?: string }>;
  audio?: Array<{ t: number; clip: string; volume?: number; actor?: string }>;
  anim?: Array<{ actor: string; clip: number; start: number; duration: number; blend?: number; rate?: number }>;
}

/** Tier tables mirroring the Rust knobs (terrain/water-sky/
 * vegetation/crowd-traffic/streaming for_tier). Tested against
 * the same numbers the daemon enforces. */
export interface WorldQuality {
  tier: 0 | 1 | 2;
  terrainResolution: number;
  terrainLodScale: number;
  waterGerstnerWaves: number;
  waterDetailWaves: number;
  vegetationDensityFactor: number;
  vegetationMaxInstances: number;
  crowdMaxPedestrians: number;
  crowdMaxVehicles: number;
  streamingTextureBudgetMb: number;
  hlodErrorThresholdPx: number;
}
export function worldQualityForTier(tier: number): WorldQuality {
  const t = (Math.max(0, Math.min(2, Math.round(tier))) || 0) as 0 | 1 | 2;
  const table: WorldQuality[] = [
    {
      tier: 0, terrainResolution: 33, terrainLodScale: 0.6,
      waterGerstnerWaves: 2, waterDetailWaves: 2,
      vegetationDensityFactor: 0.35, vegetationMaxInstances: 20000,
      crowdMaxPedestrians: 20, crowdMaxVehicles: 12,
      streamingTextureBudgetMb: 128, hlodErrorThresholdPx: 4,
    },
    {
      tier: 1, terrainResolution: 65, terrainLodScale: 1.0,
      waterGerstnerWaves: 4, waterDetailWaves: 4,
      vegetationDensityFactor: 0.65, vegetationMaxInstances: 60000,
      crowdMaxPedestrians: 68, crowdMaxVehicles: 36,
      streamingTextureBudgetMb: 384, hlodErrorThresholdPx: 2,
    },
    {
      tier: 2, terrainResolution: 129, terrainLodScale: 1.5,
      waterGerstnerWaves: 8, waterDetailWaves: 8,
      vegetationDensityFactor: 1.0, vegetationMaxInstances: 150000,
      crowdMaxPedestrians: 180, crowdMaxVehicles: 96,
      streamingTextureBudgetMb: 1024, hlodErrorThresholdPx: 1,
    },
  ];
  return table[t];
}

/** Underground preset: Hartford-county outskirts world around
 * the city meshes — terrain/water/sky/vegetation/crowd +
 * streaming knobs at the adaptive tier. */
export function undergroundWorld(opts: {
  tier: number;
  time: number;
  center?: [number, number];
  timeHours?: number;
  pedestrians?: number;
  vehicles?: number;
  /** Synced actors (v0.18.0: player + traffic vehicle
   * actors via vehicleActor). */
  actors?: WorldActor[];
}): WorldRequest {
  const center = opts.center ?? [0, -80];
  return {
    v: 1,
    tier: worldQualityForTier(opts.tier).tier,
    time: opts.time,
    terrain: { seed: 7, size: 600, amplitude: 42, center, chunks: 2 },
    water: { level: 0, size: 600, center, waves: 4 },
    sky: { timeHours: opts.timeHours ?? 17.4, latitude: 41.76, dayOfYear: 200, driveLights: true },
    vegetation: { density: 0.02, seed: 3, maxInstances: 800, windSpeed: 3 },
    crowd: {
      pedestrians: opts.pedestrians ?? 40,
      vehicles: opts.vehicles ?? 12,
      seed: 5, area: 140, center: [center[0], center[1] + 40],
    },
    actors: opts.actors,
    streaming: { cellSize: 100, hlod: true, virtualGeometry: true, virtualTexture: true, gpuVirtual: true },
  };
}

/** Hero preset: character + ragdoll + cloth actors on a small
 * terrain/sky stage. `blend`/`simSeconds` come from gameplay
 * (hit reaction, cape wind) — the daemon re-sims statelessly. */
export function heroWorld(opts: {
  tier: number;
  time: number;
  heroPos: [number, number, number];
  ragdollBlend?: number;
  ragdollImpulse?: [number, number, number];
  clothWind?: [number, number, number];
  timeHours?: number;
}): WorldRequest {
  const [x, y, z] = opts.heroPos;
  return {
    v: 1,
    tier: worldQualityForTier(opts.tier).tier,
    time: opts.time,
    terrain: { seed: 11, size: 240, amplitude: 16, center: [x, z - 40], chunks: 2 },
    sky: { timeHours: opts.timeHours ?? 16.5, latitude: 41.76, dayOfYear: 200, driveLights: true },
    actors: [
      { kind: "character", pos: [x, y, z] },
      {
        kind: "ragdoll", pos: [x + 3, y, z - 2],
        blend: opts.ragdollBlend ?? 0.8,
        impulse: opts.ragdollImpulse ?? [60, 40, 0],
        simSeconds: 0.6,
      },
      {
        kind: "cloth", pos: [x - 3, y, z - 4],
        width: 1.2, height: 1.6,
        wind: opts.clothWind ?? [3, 0, 1],
        simSeconds: 0.8,
      },
    ],
    streaming: { cellSize: 60, hlod: true, virtualGeometry: true, virtualTexture: true, gpuVirtual: true },
  };
}

/** frameJson + world. World requires a camera (daemon errors
 * otherwise, same as meshes). */
export function frameJsonWithWorld(
  quads: Quad[],
  width: number,
  height: number,
  meshes: MeshInstance[],
  camera: Camera3d,
  world: WorldRequest,
  lights?: SceneLights,
  staticScene?: StaticSceneUpload,
  useStatic?: string,
): string {
  if (!camera) throw new Error("frameJsonWithWorld: world requires a camera3d");
  const payload = JSON.parse(
    frameJson(quads, width, height, meshes, camera, lights, staticScene, useStatic),
  ) as Record<string, unknown>;
  // frameJson omits camera3d when there are no meshes; world
  // needs it regardless.
  if (!payload.camera3d) {
    const r3 = (v: number): number => Math.round(v * 1000) / 1000;
    payload.camera3d = {
      eye: camera.eye.map(r3),
      target: camera.target.map(r3),
      fov: Math.round(camera.fov * 10) / 10,
    };
    payload.meshes = meshes;
  }
  payload.world = world;
  return JSON.stringify(payload);
}

export interface WorldReplyStats {
  v: number;
  tier: number;
  terrainTris?: number;
  waterVerts?: number;
  vegetationInstances?: number;
  crowdPedestrians?: number;
  crowdVehicles?: number;
  actorsCharacter?: number;
  actorsRagdoll?: number;
  actorsCloth?: number;
  actorsVehicle?: number;
  streamingCells?: number;
  streamingDegraded?: boolean;
  actorSyncAccepted?: number;
  actorSyncStale?: number;
  actorsTracked?: number;
  residentCells?: number;
  residentBytes?: number;
  residencyEvicted?: number;
  residencyRejected?: number;
  cinematicWeight?: number;
  cinematicEvents?: string[];
  cinematicAudio?: string[];
  cinematicSubtitle?: string | null;
  cinematicAnim?: number;
  labels?: string[];
}

/** Honest surface label for the HUD/inspector. Three states,
 * never upgraded: daemon-rendered (stats in reply), requested
 * but ignored (old pin — knob-mirror fallback), or no daemon
 * at all (RN Views fallback, caller's existing label). */
export function worldLabel(reply: {
  ok?: boolean;
  software?: boolean;
  world?: WorldReplyStats;
} | null | undefined): string {
  if (!reply || reply.ok === false) return "world: RN fallback (no daemon frame)";
  const w = reply.world;
  if (!w) return "world requested, daemon ignored it (pre-v0.15 pin) — knob-mirror fallback";
  const parts: string[] = [];
  if (w.terrainTris) parts.push(`terrain ${w.terrainTris} tris`);
  if (w.waterVerts) parts.push("water");
  if (w.vegetationInstances) parts.push(`vegetation ${w.vegetationInstances}`);
  if (w.crowdPedestrians || w.crowdVehicles)
    parts.push(`crowd ${w.crowdPedestrians ?? 0}p/${w.crowdVehicles ?? 0}v`);
  const actors = (w.actorsCharacter ?? 0) + (w.actorsRagdoll ?? 0) + (w.actorsCloth ?? 0) + (w.actorsVehicle ?? 0);
  if (actors) parts.push(`actors ${actors}`);
  const soft = reply.software ? ", software GL" : "";
  if (w.residentCells) parts.push(`resident ${w.residentCells} cells`);
  if (w.cinematicWeight) parts.push(`cinematic ${Math.round(w.cinematicWeight * 100)}%`);
  const degraded = w.streamingDegraded ? ", streaming degraded" : "";
  return `daemon world tier ${w.tier}: ${parts.join(" + ") || "empty"}${soft}${degraded}`;
}
