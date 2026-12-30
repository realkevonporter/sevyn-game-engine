//! Vehicle physics (Sevyn Underground slice, 2026-12-26): the
//! engine's arcade-real car model — the street-racer counterpart
//! to physics.rs (Runner lanes) and runner.rs (endless sim).
//!
//! Model: a bicycle-geometry heading integrator over a velocity
//! decomposed into forward/lateral components in the car frame.
//! Lateral velocity is killed by a tire-grip rate (the friction
//! circle, simplified to one rate per axle state): high grip =
//! the car goes where it points; handbrake cuts rear grip so the
//! velocity direction lags the heading — a real drift with a
//! measurable slip angle, counter-steer recovery, and a drift
//! score feed. Engine: 6-speed gearbox with per-gear top speeds,
//! an RPM/torque curve, auto or manual shifts, rev limiter.
//! Nitro: stored boost with drift/near-miss refill. Suspension:
//! four-corner spring/damper over a ground-height function
//! (ramps launch the car; pitch/roll/heave are simulated, not
//! faked from input), body attitude feeds the renderer.
//! Collision: two-circle car footprint vs world AABBs and other
//! cars, push-out + restitution + tangential friction, substepped
//! so 75 m/s cannot tunnel through a building face.
//!
//! Conventions (shared with ts/engine.ts and the model authoring
//! in underground_models.rs): metres, seconds, x east, z south,
//! y up. Heading theta: forward = (sin theta, cos theta) in xz,
//! matching mat_instance rotY for a model authored nose +Z.
//! Pure and dependency-free; every system below is unit-tested
//! and mirrored in ts/engine.ts with identical constants.

/// Fixed simulation step the game loop accumulates to.
pub const VEHICLE_FIXED_DT: f32 = 1.0 / 60.0;
/// Gravity for airborne arcs off ramps.
pub const VEHICLE_GRAVITY: f32 = 22.0;
/// Gear top speeds (m/s), index 0 = reverse, 1..=6 forward.
/// 75 m/s = 270 km/h in top gear before nitro.
pub const GEAR_TOP_SPEEDS: [f32; 7] = [11.0, 15.0, 23.0, 33.0, 45.0, 59.0, 75.0];
pub const IDLE_RPM: f32 = 900.0;
pub const REDLINE_RPM: f32 = 7600.0;
/// Slip angle (radians) past which the car counts as drifting.
pub const DRIFT_SLIP_RAD: f32 = 0.21;
/// Minimum forward speed (m/s) for a scored drift.
pub const DRIFT_MIN_SPEED: f32 = 11.0;

/// Tunable car specification. Garage upgrades scale these fields;
/// the three stock cars differ here, not in code paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VehicleSpec {
    /// Peak engine acceleration at the torque peak, gear 1 (m/s^2).
    pub engine_accel: f32,
    /// Lateral grip rate (1/s): how fast lateral velocity dies.
    pub grip: f32,
    /// Top-speed multiplier applied to GEAR_TOP_SPEEDS.
    pub top_speed_scale: f32,
    /// Brake deceleration (m/s^2).
    pub brake_accel: f32,
    /// Nitro acceleration bonus (m/s^2) and top-speed headroom.
    pub nitro_accel: f32,
    /// Nitro tank capacity (seconds of boost).
    pub nitro_capacity: f32,
    /// Wheelbase (m) for the bicycle steering geometry.
    pub wheelbase: f32,
    /// Collision footprint: two circles at +/- this offset (m)
    /// along the heading, each with this radius.
    pub footprint_offset: f32,
    pub footprint_radius: f32,
    /// Mass proxy for car-vs-car push (heavier wins).
    pub mass: f32,
}

impl VehicleSpec {
    pub const fn stock() -> Self {
        VehicleSpec {
            engine_accel: 16.5,
            grip: 7.5,
            top_speed_scale: 1.0,
            brake_accel: 24.0,
            nitro_accel: 9.0,
            nitro_capacity: 5.0,
            wheelbase: 2.65,
            footprint_offset: 1.25,
            footprint_radius: 0.98,
            mass: 1.0,
        }
    }
}

/// One fixed step of driver input. Analog where the hardware is
/// analog (DualSense triggers/stick); keyboard fills 0/1 and the
/// steering smoothing in the step makes digital steer drivable.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput {
    /// -1 (left) .. 1 (right). Right input must yaw the car
    /// toward screen-right from the chase camera: forward is
    /// (sin, cos) in xz, so facing +z screen-right is -x and a
    /// right turn DECREASES heading.
    pub steer: f32,
    /// 0..1.
    pub throttle: f32,
    /// 0..1 (brake, then reverse at a stop).
    pub brake: f32,
    pub handbrake: bool,
    pub nitro: bool,
    /// Manual shift requests (edge-triggered by the caller).
    pub shift_up: bool,
    pub shift_down: bool,
}

/// Full vehicle state. `x/z` is the centre of the footprint;
/// `y` is the body origin height above the ground plane datum
/// (suspension rest height included).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vehicle {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// World velocity (m/s). Vertical only while airborne.
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    /// Heading radians; forward = (sin, cos) in xz.
    pub heading: f32,
    /// Current front-wheel steer angle (radians, smoothed).
    pub steer_angle: f32,
    /// 0 = reverse, 1..=6 forward.
    pub gear: u8,
    pub rpm: f32,
    pub manual_shift: bool,
    /// Nitro remaining (seconds of boost).
    pub nitro: f32,
    pub nitro_active: bool,
    /// Suspension attitude: pitch (nose up +), roll (right down
    /// +), heave offset from rest height. Simulated springs.
    pub pitch: f32,
    pub pitch_vel: f32,
    pub roll: f32,
    pub roll_vel: f32,
    pub heave: f32,
    pub heave_vel: f32,
    pub grounded: bool,
    /// Wheel spin angle (radians) + front steer for rendering.
    pub wheel_spin: f32,
    /// Slip angle this step (radians, signed) and drift flag.
    pub slip_angle: f32,
    pub drifting: bool,
    /// Events raised by the last step (caller consumes).
    pub shifted: bool,
    pub landed: bool,
    pub airtime: f32,
    /// Previous step ground average (ramp-lip launch detect).
    pub prev_ground_y: f32,
    /// Previous step ground vertical velocity (crest launch).
    pub ground_vel: f32,
}

impl Vehicle {
    pub fn new(x: f32, z: f32, heading: f32, spec: &VehicleSpec) -> Self {
        Vehicle {
            x,
            y: REST_HEIGHT,
            z,
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            heading,
            steer_angle: 0.0,
            gear: 1,
            rpm: IDLE_RPM,
            manual_shift: false,
            nitro: spec.nitro_capacity * 0.5,
            nitro_active: false,
            pitch: 0.0,
            pitch_vel: 0.0,
            roll: 0.0,
            roll_vel: 0.0,
            heave: 0.0,
            heave_vel: 0.0,
            grounded: true,
            wheel_spin: 0.0,
            slip_angle: 0.0,
            drifting: false,
            shifted: false,
            landed: false,
            airtime: 0.0,
            prev_ground_y: 0.0,
            ground_vel: 0.0,
        }
    }

    pub fn forward(&self) -> (f32, f32) {
        (self.heading.sin(), self.heading.cos())
    }
    /// Right vector in xz.
    pub fn right(&self) -> (f32, f32) {
        (self.heading.cos(), -self.heading.sin())
    }
    /// Velocity in the car frame: (forward, lateral-right).
    pub fn local_velocity(&self) -> (f32, f32) {
        let (fx, fz) = self.forward();
        let (rx, rz) = self.right();
        (self.vx * fx + self.vz * fz, self.vx * rx + self.vz * rz)
    }
    pub fn speed(&self) -> f32 {
        (self.vx * self.vx + self.vz * self.vz).sqrt()
    }
    pub fn speed_kmh(&self) -> f32 {
        self.speed() * 3.6
    }
}

/// Body origin height at suspension rest.
pub const REST_HEIGHT: f32 = 0.42;
/// Wheel radius (m) — spin rate + model authoring share it.
pub const WHEEL_RADIUS: f32 = 0.34;

fn clamp(v: f32, lo: f32, hi: f32) -> f32 {
    v.max(lo).min(hi)
}

/// Engine torque curve: fraction of peak by rpm fraction.
/// Soft bottom, fat middle, falls off past the peak — shifting
/// at redline is right, short-shifting costs real acceleration.
pub fn torque_curve(rpm_frac: f32) -> f32 {
    let t = clamp(rpm_frac, 0.0, 1.0);
    // Piecewise: 0.55 at idle, 1.0 at 0.72, 0.78 at redline.
    if t < 0.72 {
        0.55 + 0.45 * (t / 0.72)
    } else {
        1.0 - 0.22 * ((t - 0.72) / 0.28)
    }
}

/// RPM for a forward speed in a gear (clutch engaged model):
/// linear in speed between the gear's floor and top, floored at
/// idle so a stopped car idles instead of stalling.
pub fn rpm_for_speed(spec: &VehicleSpec, gear: u8, forward_speed: f32) -> f32 {
    let top = GEAR_TOP_SPEEDS[gear.min(6) as usize] * spec.top_speed_scale;
    let floor_speed = if gear <= 1 {
        0.0
    } else {
        GEAR_TOP_SPEEDS[(gear - 1) as usize] * spec.top_speed_scale * 0.62
    };
    let frac = if top > floor_speed {
        clamp(
            (forward_speed.abs() - floor_speed) / (top - floor_speed),
            0.0,
            1.0,
        )
    } else {
        1.0
    };
    IDLE_RPM + frac * (REDLINE_RPM - IDLE_RPM)
}

/// Advance one fixed step. `ground_height(x, z)` returns the
/// drivable surface height (0 on flat city, ramp profile on
/// ramps); suspension corners sample it. Collision is separate
/// (`collide_aabbs` / `collide_vehicle`) so the caller controls
/// the broadphase.
pub fn step_vehicle(
    v: &mut Vehicle,
    spec: &VehicleSpec,
    input: &VehicleInput,
    ground_height: &dyn Fn(f32, f32) -> f32,
    dt: f32,
) {
    v.shifted = false;
    v.landed = false;
    let (mut vf, vl) = v.local_velocity();
    let speed = v.speed();

    // --- Steering: speed-sensitive lock, smoothed approach. ---
    // Full lock 0.62 rad parked, 0.16 rad at top speed — the
    // same curve keyboard and pad share.
    let lock = 0.62 - 0.46 * clamp(speed / 70.0, 0.0, 1.0);
    // Sign: steer_angle is added to heading for the wheel
    // visual (rotY = heading + steer_angle), and heading
    // increase rotates forward (sin, cos) toward +x, which
    // is screen-LEFT from a chase camera facing +z. So a
    // right input (+1) needs a negative steer_angle.
    let target_steer = -clamp(input.steer, -1.0, 1.0) * lock;
    let steer_rate = if target_steer.abs() > v.steer_angle.abs() {
        5.2 // turn-in
    } else {
        7.5 // self-centre faster
    };
    let delta = target_steer - v.steer_angle;
    let max_delta = steer_rate * dt;
    v.steer_angle += clamp(delta, -max_delta, max_delta);

    // --- Gearbox. ---
    let top_here = GEAR_TOP_SPEEDS[v.gear.min(6) as usize] * spec.top_speed_scale;
    if v.manual_shift {
        if input.shift_up && v.gear < 6 {
            v.gear += 1;
            v.shifted = true;
        }
        if input.shift_down && v.gear > 1 {
            v.gear -= 1;
            v.shifted = true;
        }
    } else if v.gear >= 1 {
        if v.gear < 6 && vf > top_here * 0.985 {
            v.gear += 1;
            v.shifted = true;
        } else if v.gear > 1 {
            let floor_speed = GEAR_TOP_SPEEDS[(v.gear - 1) as usize] * spec.top_speed_scale * 0.55;
            if vf < floor_speed {
                v.gear -= 1;
                v.shifted = true;
            }
        }
    }
    // Reverse engages only from (near) a stop with brake held —
    // the arcade contract; throttle from reverse returns to 1st.
    if v.gear >= 1 && vf.abs() < 0.6 && input.brake > 0.1 && input.throttle < 0.1 {
        v.gear = 0;
    } else if v.gear == 0 && input.throttle > 0.1 && vf > -0.6 {
        v.gear = 1;
    }
    v.rpm = rpm_for_speed(spec, v.gear, vf);
    // Free-rev in neutral moments (launch): throttle blips rpm.
    if speed < 1.0 && input.throttle > 0.1 && v.gear >= 1 {
        v.rpm = v
            .rpm
            .max(IDLE_RPM + input.throttle * (REDLINE_RPM - IDLE_RPM) * 0.85);
    }

    // --- Longitudinal forces. ---
    let mut accel = 0.0f32;
    let throttle = clamp(input.throttle, 0.0, 1.0);
    let brake = clamp(input.brake, 0.0, 1.0);
    if v.grounded {
        if v.gear >= 1 {
            // Gear leverage: lower gears pull harder.
            let leverage = (GEAR_TOP_SPEEDS[1] / GEAR_TOP_SPEEDS[v.gear as usize]).powf(0.55);
            let rpm_frac = (v.rpm - IDLE_RPM) / (REDLINE_RPM - IDLE_RPM);
            let at_limiter = vf >= top_here * 1.0 && !v.nitro_active;
            if throttle > 0.0 && !at_limiter {
                accel += spec.engine_accel * leverage * torque_curve(rpm_frac) * throttle;
            }
        } else if brake > 0.0 && vf > -GEAR_TOP_SPEEDS[0] {
            accel -= spec.engine_accel * 0.55 * brake;
        }
        if v.gear == 0 && throttle > 0.0 && vf < 0.0 {
            // Throttle while reversing brakes to a stop first
            // (then the gearbox logic above engages 1st).
            accel += spec.brake_accel * 0.75 * throttle;
        }
        if brake > 0.0 && vf > 0.4 {
            accel -= spec.brake_accel * brake;
        }
        if input.handbrake {
            // Rear wheels locked: strong longitudinal drag.
            accel -= vf.signum() * 7.0 * clamp(vf.abs() / 8.0, 0.0, 1.0);
        }
    }
    // Nitro: boost regardless of gear (not in reverse), drains
    // the tank, raises the effective top speed while active.
    v.nitro_active = input.nitro && v.nitro > 0.0 && v.gear >= 1 && throttle > 0.05;
    if v.nitro_active {
        v.nitro = (v.nitro - dt).max(0.0);
        accel += spec.nitro_accel;
    }
    // Aero drag + rolling resistance (always, even airborne).
    accel -= vf * vf.abs() * 0.0006;
    if v.grounded {
        accel -= vf * 0.03;
        // Slope gravity: hills cost speed, descents gain it
        // (pitch tracks ground pitch; mirror of engine.ts).
        accel -= 9.81 * v.pitch.sin();
    }
    // Integrate velocity in WORLD space: forces apply along the
    // car's axes, but the velocity vector itself is never rotated
    // with the heading — that lag is what tire grip fights, and
    // what a handbrake releases into a drift.
    let (fx0, fz0) = v.forward();
    let (rx0, rz0) = v.right();
    let prev_vf = vf;
    vf += accel * dt;
    let cap = if v.gear == 0 {
        GEAR_TOP_SPEEDS[0]
    } else {
        GEAR_TOP_SPEEDS[6] * spec.top_speed_scale + if v.nitro_active { 9.0 } else { 0.0 }
    };
    if v.gear >= 1 {
        vf = vf.min(cap);
    } else {
        vf = vf.max(-cap);
    }
    if brake > 0.0 && prev_vf > 0.0 && vf < 0.0 && v.gear >= 1 {
        vf = 0.0;
    }
    // Lateral grip: kill lateral velocity at the grip rate.
    // Handbrake cuts it (rear locked); a sustained slip angle
    // under throttle keeps it low so drifts hold.
    let slip_before = vl.atan2(vf.abs().max(0.001));
    let mut grip_rate = spec.grip;
    if input.handbrake {
        grip_rate *= 0.15;
    } else if slip_before.abs() > DRIFT_SLIP_RAD && throttle > 0.25 {
        grip_rate *= 0.32;
    }
    if !v.grounded {
        grip_rate = 0.0;
    }
    let vl_after = vl * (-grip_rate * dt).exp();
    // Drift scrub bleeds forward speed.
    if slip_before.abs() > DRIFT_SLIP_RAD {
        vf -= vf * 0.5 * slip_before.abs() * dt;
    }
    if throttle == 0.0 && brake == 0.0 && vf.abs() < 0.25 && vl_after.abs() < 0.25 {
        vf = 0.0;
    }
    v.vx = fx0 * vf + rx0 * vl_after;
    v.vz = fz0 * vf + rz0 * vl_after;
    let _ = vl_after;

    // --- Heading (bicycle geometry). ---
    if v.grounded && vf.abs() > 0.05 {
        let mut yaw_rate = vf / spec.wheelbase * v.steer_angle.tan();
        let yaw_cap = 2.6 - 1.5 * clamp(speed / 70.0, 0.0, 1.0);
        if input.handbrake || slip_before.abs() > DRIFT_SLIP_RAD {
            yaw_rate *= 1.5;
        }
        yaw_rate = clamp(yaw_rate, -yaw_cap, yaw_cap);
        v.heading += yaw_rate * dt;
        while v.heading > std::f32::consts::PI {
            v.heading -= std::f32::consts::TAU;
        }
        while v.heading <= -std::f32::consts::PI {
            v.heading += std::f32::consts::TAU;
        }
    }
    // Slip measured against the NEW heading (velocity lag).
    let (vf_now, vl_now) = v.local_velocity();
    v.slip_angle = vl_now.atan2(vf_now.abs().max(0.001)) * if vf_now < 0.0 { -1.0 } else { 1.0 };
    v.drifting = v.grounded && vf_now > DRIFT_MIN_SPEED && v.slip_angle.abs() > DRIFT_SLIP_RAD;
    if v.drifting {
        v.nitro = (v.nitro + dt * 0.55 * clamp(v.slip_angle.abs() / 0.6, 0.3, 1.6))
            .min(spec.nitro_capacity);
    }
    let (fx, fz) = v.forward();
    let (rx, rz) = v.right();

    // --- Suspension + vertical. ---
    // Four corners sample the ground; the average sets heave
    // target, front/rear and left/right deltas set pitch/roll
    // targets. Springs integrate toward them; longitudinal and
    // lateral acceleration add squat/dive/body-roll. Airborne:
    // gravity integrates y until a corner touches again.
    let half_wb = spec.wheelbase / 2.0;
    let half_track = 0.82;
    // Corners clamped to centre ±1.2 m (deck-edge wheel must
    // not false-launch; mirror of engine.ts).
    let g_centre = ground_height(v.x, v.z);
    let corner = |along: f32, side: f32| {
        clamp(
            ground_height(v.x + fx * along + rx * side, v.z + fz * along + rz * side),
            g_centre - 1.2,
            g_centre + 1.2,
        )
    };
    let g_fl = corner(half_wb, -half_track);
    let g_fr = corner(half_wb, half_track);
    let g_rl = corner(-half_wb, -half_track);
    let g_rr = corner(-half_wb, half_track);
    let ground_avg = (g_fl + g_fr + g_rl + g_rr) / 4.0;
    let ground_pitch = ((g_fl + g_fr) / 2.0 - (g_rl + g_rr) / 2.0).atan2(spec.wheelbase);
    let ground_roll = ((g_fr + g_rr) / 2.0 - (g_fl + g_rl) / 2.0).atan2(half_track * 2.0);
    let rest_y = ground_avg + REST_HEIGHT;
    let ground_vel = if dt > 0.0 {
        (ground_avg - v.prev_ground_y) / dt
    } else {
        0.0
    };
    if v.grounded {
        // Launch: crest (ground rising, then falling away
        // faster than gravity), deck/ramp edge (ground drops
        // out, flat lip included), or ramp lip at speed —
        // leave with the slope's vertical velocity instead of
        // being dragged down the back face / snapped down.
        let ground_drop = v.prev_ground_y - ground_avg;
        let crest = vf > 7.0
            && v.ground_vel > 1.2
            && ground_vel < v.ground_vel - 9.81 * dt;
        let edge = ground_drop > 0.35 && vf > 3.0;
        let lip = ground_drop > 0.22 && vf > 7.0 && v.pitch > 0.03;
        if crest || edge || lip {
            v.grounded = false;
            v.vy = if crest {
                v.ground_vel
            } else {
                v.ground_vel.max(if v.pitch > 0.03 {
                    (v.pitch.sin() * vf * 0.92).max(2.2)
                } else {
                    0.0
                })
            };
            v.airtime = 0.0;
        } else {
            v.y = rest_y + v.heave;
            v.vy = 0.0;
        }
    }
    v.prev_ground_y = ground_avg;
    v.ground_vel = if v.grounded && ground_vel.abs() < 30.0 {
        ground_vel
    } else {
        0.0
    };
    if !v.grounded {
        v.airtime += dt;
        v.vy -= VEHICLE_GRAVITY * dt;
        v.y += v.vy * dt;
        if v.y <= rest_y && v.vy <= 0.0 {
            v.y = rest_y;
            v.grounded = true;
            v.landed = true;
            // Landing compresses the suspension + small nitro
            // reward for real air (caller reads airtime).
            v.heave_vel = v.vy * 0.35;
            v.vy = 0.0;
            if v.airtime > 0.45 {
                v.nitro = (v.nitro + 0.8).min(spec.nitro_capacity);
            }
        }
    }
    // Attitude springs (critically-damped-ish, honest overshoot).
    let lat_accel = if dt > 0.0 {
        // Lateral g proxy from yaw: vf * yaw_rate approx.
        vf * (vf / spec.wheelbase * v.steer_angle.tan())
    } else {
        0.0
    };
    // pitch: nose-up positive (renderer rotX = -pitch);
    // roll: right-side-down positive (renderer rotZ = -roll).
    let pitch_target = if v.grounded {
        ground_pitch + clamp(accel, -24.0, 16.0) * 0.0035
    } else {
        v.pitch * 0.98
    };
    let roll_target = if v.grounded {
        -ground_roll - clamp(lat_accel, -18.0, 18.0) * 0.0042
    } else {
        v.roll * 0.98
    };
    let spring = |pos: f32, vel: f32, target: f32, omega: f32| {
        let a = omega * omega * (target - pos) - 2.0 * 0.72 * omega * vel;
        let vel2 = vel + a * dt;
        (pos + vel2 * dt, vel2)
    };
    let (p, pv) = spring(v.pitch, v.pitch_vel, pitch_target, 7.0);
    v.pitch = clamp(p, -0.5, 0.5);
    v.pitch_vel = pv;
    let (r, rv) = spring(v.roll, v.roll_vel, roll_target, 8.0);
    v.roll = clamp(r, -0.5, 0.5);
    v.roll_vel = rv;
    let (h, hv) = spring(v.heave, v.heave_vel, 0.0, 9.0);
    v.heave = clamp(h, -0.22, 0.22);
    v.heave_vel = hv;
    if v.grounded {
        v.y = rest_y + v.heave;
    }

    // --- Integrate position (substepped by caller for speed;
    // one step moves at most ~1.4 m at top speed). ---
    v.x += v.vx * dt;
    v.z += v.vz * dt;
    v.wheel_spin += (vf / WHEEL_RADIUS) * dt;
    if v.wheel_spin.abs() > std::f32::consts::TAU * 64.0 {
        v.wheel_spin %= std::f32::consts::TAU;
    }
}

/// Result of a collision resolve: impact strength (m/s into the
/// surface) for rumble/sound/damage-free speed loss feedback.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Impact {
    pub strength: f32,
    pub normal: (f32, f32),
}

/// Shared wall response: push out along the contact normal,
/// kill/reflect the into-surface velocity (restitution 0.22 so
/// a head-on hit stops), scrub the tangent in proportion to
/// impact so a glancing scrape slides along the facade instead
/// of sticking. Returns the into-surface speed (0 = no hit).
fn resolve_wall_contact(v: &mut Vehicle, nx: f32, nz: f32, penetration: f32) -> f32 {
    v.x += nx * penetration;
    v.z += nz * penetration;
    let into = -(v.vx * nx + v.vz * nz);
    if into <= 0.0 {
        return 0.0;
    }
    let (tx, tz) = (-nz, nx);
    let tangent = v.vx * tx + v.vz * tz;
    let normal_after = into * 0.22;
    // Tangential scrub scales with impact: a wall scrape keeps
    // pace, a head-on hit does not.
    let tangent_after = tangent * (1.0 - 0.45 * clamp(into / 14.0, 0.0, 1.0));
    v.vx = nx * normal_after + tx * tangent_after;
    v.vz = nz * normal_after + tz * tangent_after;
    // Suspension thump on hard hits.
    if into > 6.0 {
        v.heave_vel -= (into * 0.012).min(0.5);
    }
    into
}

/// True when (x, z) is inside the polygon (ray cast, either
/// winding).
pub fn point_in_polygon(x: f32, z: f32, poly: &[(f32, f32)]) -> bool {
    let mut inside = false;
    let mut j = poly.len().saturating_sub(1);
    for i in 0..poly.len() {
        let (xi, zi) = poly[i];
        let (xj, zj) = poly[j];
        if (zi > z) != (zj > z) && x < (xj - xi) * (z - zi) / (zj - zi) + xi {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Signed distance to the polygon: negative inside, else the
/// distance to the nearest edge. For placement tests (parked
/// cars / props must sit clear of footprints).
pub fn polygon_distance(x: f32, z: f32, poly: &[(f32, f32)]) -> f32 {
    let mut best = f32::INFINITY;
    for i in 0..poly.len() {
        let (ax, az) = poly[i];
        let (bx, bz) = poly[(i + 1) % poly.len()];
        let (ex, ez) = (bx - ax, bz - az);
        let len_sq = ex * ex + ez * ez;
        let t = if len_sq > 1e-12 {
            clamp(((x - ax) * ex + (z - az) * ez) / len_sq, 0.0, 1.0)
        } else {
            0.0
        };
        let dx = x - (ax + ex * t);
        let dz = z - (az + ez * t);
        best = best.min(dx * dx + dz * dz);
    }
    let dist = best.sqrt();
    if point_in_polygon(x, z, poly) {
        -dist
    } else {
        dist
    }
}

/// Two-circle footprint vs footprint polygons (real building
/// outlines, rotated props/cars). An axis-aligned box around a
/// rotated footprint both swallows the street beside it
/// (invisible wall) and, once inset to compensate, lets the
/// car drive metres into the facade. The polygon is the wall
/// the player sees. A centre already inside is ejected through
/// the nearest edge; same slide/stop response as
/// `collide_aabbs`.
pub fn collide_polygons(
    v: &mut Vehicle,
    spec: &VehicleSpec,
    polys: &[&[(f32, f32)]],
) -> Impact {
    let mut strongest = Impact::default();
    let (fx, fz) = v.forward();
    let radius = spec.footprint_radius;
    for poly in polys {
        if poly.len() < 3 {
            continue;
        }
        for side in [-1.0f32, 1.0] {
            let cx = v.x + fx * spec.footprint_offset * side;
            let cz = v.z + fz * spec.footprint_offset * side;
            let (mut near_x, mut near_z, mut best_sq) = (0.0, 0.0, f32::INFINITY);
            for i in 0..poly.len() {
                let (ax, az) = poly[i];
                let (bx, bz) = poly[(i + 1) % poly.len()];
                let (ex, ez) = (bx - ax, bz - az);
                let len_sq = ex * ex + ez * ez;
                let t = if len_sq > 1e-12 {
                    clamp(((cx - ax) * ex + (cz - az) * ez) / len_sq, 0.0, 1.0)
                } else {
                    0.0
                };
                let (px, pz) = (ax + ex * t, az + ez * t);
                let dist_sq = (cx - px) * (cx - px) + (cz - pz) * (cz - pz);
                if dist_sq < best_sq {
                    best_sq = dist_sq;
                    near_x = px;
                    near_z = pz;
                }
            }
            let inside = point_in_polygon(cx, cz, poly);
            let dist = best_sq.sqrt();
            if !inside && dist >= radius {
                continue;
            }
            let (nx, nz, penetration) = if inside {
                if dist > 1e-6 {
                    ((near_x - cx) / dist, (near_z - cz) / dist, dist + radius)
                } else {
                    (-fx, -fz, dist + radius)
                }
            } else if dist > 1e-6 {
                ((cx - near_x) / dist, (cz - near_z) / dist, radius - dist)
            } else {
                continue;
            };
            let into = resolve_wall_contact(v, nx, nz, penetration);
            if into > strongest.strength {
                strongest = Impact {
                    strength: into,
                    normal: (nx, nz),
                };
            }
        }
    }
    strongest
}

/// Collide the two-circle footprint against axis-aligned boxes
/// (buildings, barriers) given as (min_x, min_z, max_x, max_z).
/// Push-out along the smallest penetration, kill/reflect the
/// into-surface velocity (restitution 0.22), scrub tangential
/// velocity. Returns the strongest impact this call.
pub fn collide_aabbs(
    v: &mut Vehicle,
    spec: &VehicleSpec,
    boxes: &[(f32, f32, f32, f32)],
) -> Impact {
    let mut strongest = Impact::default();
    let (fx, fz) = v.forward();
    for &(min_x, min_z, max_x, max_z) in boxes {
        for side in [-1.0f32, 1.0] {
            let cx = v.x + fx * spec.footprint_offset * side;
            let cz = v.z + fz * spec.footprint_offset * side;
            let near_x = clamp(cx, min_x, max_x);
            let near_z = clamp(cz, min_z, max_z);
            let dx = cx - near_x;
            let dz = cz - near_z;
            let dist_sq = dx * dx + dz * dz;
            let radius = spec.footprint_radius;
            if dist_sq >= radius * radius {
                continue;
            }
            let (nx, nz, penetration) = if dist_sq > 1e-8 {
                let dist = dist_sq.sqrt();
                (dx / dist, dz / dist, radius - dist)
            } else {
                // Centre inside the box: push out the nearest face.
                let left = cx - min_x;
                let right = max_x - cx;
                let top = cz - min_z;
                let bottom = max_z - cz;
                let m = left.min(right).min(top).min(bottom);
                if m == left {
                    (-1.0, 0.0, left + radius)
                } else if m == right {
                    (1.0, 0.0, right + radius)
                } else if m == top {
                    (0.0, -1.0, top + radius)
                } else {
                    (0.0, 1.0, bottom + radius)
                }
            };
            let into = resolve_wall_contact(v, nx, nz, penetration);
            if into > strongest.strength {
                strongest = Impact {
                    strength: into,
                    normal: (nx, nz),
                };
            }
        }
    }
    strongest
}

/// Car-vs-car on the real two-circle footprints (four circle
/// pairs). The old single centre circle (reach = radii + 0.9)
/// fired ~0.6 m before side-by-side bodies touched yet let
/// nose-to-tail bodies overlap ~1.9 m before contact — both
/// read as broken collision. Mass-weighted push-out and an
/// inelastic velocity exchange along the contact normal. Both
/// cars keep driving afterwards — arcade contact, no spin-out
/// death spiral. Returns impact strength for the first car.
pub fn collide_vehicle(
    a: &mut Vehicle,
    spec_a: &VehicleSpec,
    b: &mut Vehicle,
    spec_b: &VehicleSpec,
) -> Impact {
    let (afx, afz) = a.forward();
    let (bfx, bfz) = b.forward();
    let reach = spec_a.footprint_radius + spec_b.footprint_radius;
    let mut strongest = Impact::default();
    for side_a in [-1.0f32, 1.0] {
        for side_b in [-1.0f32, 1.0] {
            let ax = a.x + afx * spec_a.footprint_offset * side_a;
            let az = a.z + afz * spec_a.footprint_offset * side_a;
            let bx = b.x + bfx * spec_b.footprint_offset * side_b;
            let bz = b.z + bfz * spec_b.footprint_offset * side_b;
            let (dx, dz) = (bx - ax, bz - az);
            let dist_sq = dx * dx + dz * dz;
            if dist_sq >= reach * reach || dist_sq < 1e-8 {
                continue;
            }
            let dist = dist_sq.sqrt();
            let (nx, nz) = (dx / dist, dz / dist);
            let penetration = reach - dist;
            let total_mass = spec_a.mass + spec_b.mass;
            a.x -= nx * penetration * (spec_b.mass / total_mass);
            a.z -= nz * penetration * (spec_b.mass / total_mass);
            b.x += nx * penetration * (spec_a.mass / total_mass);
            b.z += nz * penetration * (spec_a.mass / total_mass);
            let rel = (b.vx - a.vx) * nx + (b.vz - a.vz) * nz;
            if rel >= 0.0 {
                continue;
            }
            let impulse = -rel * 0.72;
            a.vx -= nx * impulse * (spec_b.mass / total_mass);
            a.vz -= nz * impulse * (spec_b.mass / total_mass);
            b.vx += nx * impulse * (spec_a.mass / total_mass);
            b.vz += nz * impulse * (spec_a.mass / total_mass);
            if -rel > strongest.strength {
                strongest = Impact {
                    strength: -rel,
                    normal: (-nx, -nz),
                };
            }
        }
    }
    strongest
}

/// Near-miss test: passing a traffic car fast and close without
/// contact. Caller tracks per-car cooldown; this is the pure
/// geometry/speed predicate.
pub fn is_near_miss(
    player: &Vehicle,
    other_x: f32,
    other_z: f32,
    other_vx: f32,
    other_vz: f32,
) -> bool {
    let dx = other_x - player.x;
    let dz = other_z - player.z;
    let dist = (dx * dx + dz * dz).sqrt();
    if !(2.6..=5.2).contains(&dist) {
        return false;
    }
    let rel_speed = ((player.vx - other_vx).powi(2) + (player.vz - other_vz).powi(2)).sqrt();
    if rel_speed < 14.0 {
        return false;
    }
    // Must be alongside/ahead-ish, not already behind.
    let (fx, fz) = player.forward();
    (dx * fx + dz * fz) > -1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(_x: f32, _z: f32) -> f32 {
        0.0
    }

    fn drive(v: &mut Vehicle, spec: &VehicleSpec, input: VehicleInput, seconds: f32) {
        let steps = (seconds / VEHICLE_FIXED_DT) as usize;
        for _ in 0..steps {
            step_vehicle(v, spec, &input, &flat, VEHICLE_FIXED_DT);
        }
    }

    #[test]
    fn accelerates_through_gears_to_top_speed() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        drive(&mut v, &spec, gas, 3.0);
        let kmh_3s = v.speed_kmh();
        assert!(kmh_3s > 90.0, "0-100 pace, got {kmh_3s:.0} km/h at 3s");
        assert!(v.gear >= 3, "shifted up, gear {}", v.gear);
        drive(&mut v, &spec, gas, 25.0);
        assert_eq!(v.gear, 6);
        let top = v.speed_kmh();
        assert!(top > 240.0 && top <= 271.0, "top speed {top:.0} km/h");
        assert!(v.z > 800.0, "travelled {} m", v.z);
    }

    #[test]
    fn braking_stops_then_reverse_engages() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.vz = 30.0;
        v.gear = 3;
        let brake = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        drive(&mut v, &spec, brake, 2.5);
        assert!(
            v.speed() < 1.0 || v.gear == 0,
            "stopped/reversing: {} m/s gear {}",
            v.speed(),
            v.gear
        );
        drive(&mut v, &spec, brake, 2.0);
        assert_eq!(v.gear, 0);
        assert!(
            v.local_velocity().0 < -3.0,
            "reversing {}",
            v.local_velocity().0
        );
        // Throttle brings it back to first.
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        drive(&mut v, &spec, gas, 2.0);
        assert!(v.gear >= 1, "back in a forward gear, gear {}", v.gear);
        assert!(v.local_velocity().0 > 3.0);
    }

    #[test]
    fn steering_turns_and_grip_holds_the_line() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.vz = 22.0;
        v.gear = 3;
        let turn = VehicleInput {
            throttle: 0.6,
            steer: 1.0,
            ..Default::default()
        };
        drive(&mut v, &spec, turn, 1.2);
        assert!(v.heading < -0.5, "right input yaws right (heading decreases), heading {}", v.heading);
        assert!(v.x < -3.0, "moved toward screen-right (-x facing +z) x={}", v.x);
        assert!(
            !v.drifting,
            "grip corner is not a drift, slip {}",
            v.slip_angle
        );
    }

    #[test]
    fn handbrake_breaks_rear_loose_into_a_scored_drift() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.vz = 26.0;
        v.gear = 3;
        let nitro_before = v.nitro;
        let slide = VehicleInput {
            throttle: 1.0,
            steer: 1.0,
            handbrake: true,
            ..Default::default()
        };
        let mut saw_drift = false;
        for _ in 0..90 {
            step_vehicle(&mut v, &spec, &slide, &flat, VEHICLE_FIXED_DT);
            saw_drift |= v.drifting;
        }
        assert!(
            saw_drift,
            "handbrake + steer at speed drifts, slip {}",
            v.slip_angle
        );
        assert!(v.slip_angle.abs() > DRIFT_SLIP_RAD);
        // Counter-steer + throttle recovers grip.
        let recover = VehicleInput {
            throttle: 0.8,
            steer: -0.7,
            ..Default::default()
        };
        drive(&mut v, &spec, recover, 1.6);
        assert!(!v.drifting, "recovered, slip {}", v.slip_angle);
        assert!(v.nitro >= nitro_before, "drift refilled nitro");
    }

    #[test]
    fn nitro_boosts_past_the_limiter_and_drains() {
        let spec = VehicleSpec::stock();
        let mut plain = Vehicle::new(0.0, 0.0, 0.0, &spec);
        let mut boosted = Vehicle::new(0.0, 0.0, 0.0, &spec);
        boosted.nitro = spec.nitro_capacity;
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        let gas_nitro = VehicleInput {
            throttle: 1.0,
            nitro: true,
            ..Default::default()
        };
        drive(&mut plain, &spec, gas, 6.0);
        drive(&mut boosted, &spec, gas_nitro, 6.0);
        assert!(
            boosted.z > plain.z + 25.0,
            "nitro gains ground: {} vs {}",
            boosted.z,
            plain.z
        );
        assert!(
            boosted.nitro < spec.nitro_capacity - 3.0,
            "tank drained {}",
            boosted.nitro
        );
        assert!(boosted.speed() > plain.speed());
    }

    #[test]
    fn manual_shift_and_torque_curve() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.manual_shift = true;
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        drive(&mut v, &spec, gas, 4.0);
        assert_eq!(v.gear, 1, "manual holds gear on the limiter");
        assert!(v.speed() <= GEAR_TOP_SPEEDS[1] + 0.5);
        let up = VehicleInput {
            throttle: 1.0,
            shift_up: true,
            ..Default::default()
        };
        step_vehicle(&mut v, &spec, &up, &flat, VEHICLE_FIXED_DT);
        assert_eq!(v.gear, 2);
        assert!(v.shifted);
        assert!(torque_curve(0.72) > torque_curve(0.0));
        assert!(torque_curve(0.72) > torque_curve(1.0));
        assert!(rpm_for_speed(&spec, 1, 0.0) >= IDLE_RPM);
        assert!(rpm_for_speed(&spec, 6, 75.0) <= REDLINE_RPM);
    }

    #[test]
    fn suspension_pitches_rolls_and_launches_off_ramps() {
        let spec = VehicleSpec::stock();
        // Ramp: ground rises 0->2.2 over z 20..32, then ends.
        let ramp = |_x: f32, z: f32| {
            if (20.0..32.0).contains(&z) {
                (z - 20.0) / 12.0 * 2.2
            } else if z >= 32.0 && z < 34.0 {
                2.2
            } else {
                0.0
            }
        };
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.vz = 34.0;
        v.gear = 4;
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        let mut airborne = false;
        let mut landed = false;
        let mut max_y = 0.0f32;
        for _ in 0..300 {
            step_vehicle(&mut v, &spec, &gas, &ramp, VEHICLE_FIXED_DT);
            airborne |= !v.grounded;
            landed |= v.landed;
            max_y = max_y.max(v.y);
        }
        assert!(airborne, "ramp launched the car");
        assert!(landed, "and it landed");
        assert!(max_y > 2.6, "apex y {max_y}");
        assert!(v.grounded);
        // Body roll in a hard corner, pitch under braking.
        let mut c = Vehicle::new(0.0, 0.0, 0.0, &spec);
        c.vz = 26.0;
        c.gear = 3;
        let corner = VehicleInput {
            throttle: 0.5,
            steer: 1.0,
            ..Default::default()
        };
        drive(&mut c, &spec, corner, 0.8);
        assert!(c.roll.abs() > 0.01, "body rolls, roll {}", c.roll);
        let mut b = Vehicle::new(0.0, 0.0, 0.0, &spec);
        b.vz = 30.0;
        b.gear = 3;
        let brake = VehicleInput {
            brake: 1.0,
            ..Default::default()
        };
        drive(&mut b, &spec, brake, 0.5);
        assert!(
            b.pitch < -0.005,
            "nose dives under braking, pitch {}",
            b.pitch
        );
    }

    #[test]
    fn slope_gravity_crest_and_deck_edge() {
        let spec = VehicleSpec::stock();
        // Coast: uphill bleeds speed, downhill gains (mirror
        // of the TS underground-test).
        let coast = |grade: f32| {
            let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
            v.vz = 20.0;
            for _ in 0..180 {
                step_vehicle(
                    &mut v,
                    &spec,
                    &VehicleInput::default(),
                    &|_x: f32, z: f32| z * grade,
                    VEHICLE_FIXED_DT,
                );
            }
            v.speed()
        };
        assert!(coast(0.10) < coast(0.0) - 2.0, "uphill costs");
        assert!(coast(-0.10) > coast(0.0) + 1.0, "downhill gains");
        // Crest at speed launches.
        let mut v = Vehicle::new(0.0, -60.0, 0.0, &spec);
        v.vz = 26.0;
        let gas = VehicleInput {
            throttle: 1.0,
            ..Default::default()
        };
        let mut airborne = false;
        for _ in 0..360 {
            step_vehicle(
                &mut v,
                &spec,
                &gas,
                &|_x: f32, z: f32| (12.0 - 0.012 * z * z).max(0.0),
                VEHICLE_FIXED_DT,
            );
            airborne |= !v.grounded;
        }
        assert!(airborne, "crest launched the car");
        // Flat deck edge: falls airborne, lands on the street.
        let mut d = Vehicle::new(0.0, -20.0, 0.0, &spec);
        d.vz = 16.0;
        d.y = 7.42;
        d.prev_ground_y = 7.0;
        let mut fell = false;
        for _ in 0..240 {
            step_vehicle(
                &mut d,
                &spec,
                &gas,
                &|_x: f32, z: f32| if z < 0.0 { 7.0 } else { 0.0 },
                VEHICLE_FIXED_DT,
            );
            fell |= !d.grounded && d.y > 2.0;
        }
        assert!(fell, "deck edge: airborne fall, not a snap");
        assert!((d.y - REST_HEIGHT).abs() < 0.3, "landed y {}", d.y);
    }

    #[test]
    fn building_collision_pushes_out_and_kills_speed() {
        let spec = VehicleSpec::stock();
        let mut v = Vehicle::new(0.0, 0.0, 0.0, &spec);
        v.vz = 28.0;
        // Wall across the path at z=10..14.
        let boxes = [(-20.0, 10.0, 20.0, 14.0)];
        let mut strongest = 0.0f32;
        for _ in 0..60 {
            step_vehicle(
                &mut v,
                &spec,
                &VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &flat,
                VEHICLE_FIXED_DT,
            );
            let hit = collide_aabbs(&mut v, &spec, &boxes);
            strongest = strongest.max(hit.strength);
        }
        assert!(strongest > 10.0, "real impact {strongest}");
        assert!(v.z < 10.0, "never inside the wall, z {}", v.z);
        assert!(v.speed() < 12.0, "speed killed, {}", v.speed());
        // Glancing scrape along a wall keeps most speed.
        let mut g = Vehicle::new(0.0, 0.0, 0.12, &spec);
        g.vx = 3.0;
        g.vz = 30.0;
        let side_wall = [(2.2, -50.0, 8.0, 50.0)];
        let mut scrape = 0.0f32;
        for _ in 0..30 {
            step_vehicle(
                &mut g,
                &spec,
                &VehicleInput {
                    throttle: 0.7,
                    ..Default::default()
                },
                &flat,
                VEHICLE_FIXED_DT,
            );
            scrape = scrape.max(collide_aabbs(&mut g, &spec, &side_wall).strength);
        }
        assert!(g.speed() > 18.0, "scrape keeps pace {}", g.speed());
        assert!(scrape < 8.0, "glancing impact {scrape}");
    }

    #[test]
    fn car_vs_car_and_near_miss() {
        let spec = VehicleSpec::stock();
        let mut a = Vehicle::new(0.0, 0.0, 0.0, &spec);
        a.vz = 30.0;
        let mut b = Vehicle::new(0.4, 6.0, 0.0, &spec);
        b.vz = 10.0;
        assert!(is_near_miss(&a, 3.4, 3.0, 0.0, 8.0));
        assert!(!is_near_miss(&a, 30.0, 3.0, 0.0, 8.0));
        let mut hit = Impact::default();
        for _ in 0..40 {
            step_vehicle(
                &mut a,
                &spec,
                &VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &flat,
                VEHICLE_FIXED_DT,
            );
            step_vehicle(
                &mut b,
                &spec,
                &VehicleInput::default(),
                &flat,
                VEHICLE_FIXED_DT,
            );
            let h = collide_vehicle(&mut a, &spec, &mut b, &spec);
            if h.strength > hit.strength {
                hit = h;
            }
        }
        assert!(hit.strength > 5.0, "contact happened {}", hit.strength);
        assert!(b.vz > 10.0, "struck car pushed forward {}", b.vz);
        assert!(a.speed() < 34.0);
    }

    #[test]
    fn polygon_collision_matches_the_visible_wall() {
        let spec = VehicleSpec::stock();
        // L-shaped footprint: the notch (x>10, z>30) is open
        // street inside the AABB. Driving into the notch must
        // not hit; driving at a face must stop at the face.
        let ell: [(f32, f32); 6] = [
            (0.0, 20.0),
            (20.0, 20.0),
            (20.0, 30.0),
            (10.0, 30.0),
            (10.0, 40.0),
            (0.0, 40.0),
        ];
        assert!(polygon_distance(15.0, 35.0, &ell) > 0.0, "notch is street");
        assert!(polygon_distance(5.0, 30.0, &ell) < 0.0, "centre is inside");
        // Notch pass: southbound at x=15 from z=52, contact
        // only at the notch floor (z=30), never in the notch.
        let mut v = Vehicle::new(15.0, 52.0, std::f32::consts::PI, &spec);
        v.vz = -25.0;
        let mut hit_in_notch = 0.0f32;
        for _ in 0..45 {
            step_vehicle(&mut v, &spec, &VehicleInput { throttle: 0.6, ..Default::default() }, &flat, VEHICLE_FIXED_DT);
            if v.z > 34.0 {
                hit_in_notch = hit_in_notch.max(collide_polygons(&mut v, &spec, &[&ell]).strength);
            } else {
                collide_polygons(&mut v, &spec, &[&ell]);
            }
        }
        assert_eq!(hit_in_notch, 0.0, "no invisible AABB-corner wall");
        assert!(v.z < 40.0, "drove into the notch, z {}", v.z);
        // Face hit: stops outside the footprint, speed killed.
        let mut w = Vehicle::new(5.0, 0.0, 0.0, &spec);
        w.vz = 28.0;
        let mut strongest = 0.0f32;
        for _ in 0..90 {
            step_vehicle(&mut w, &spec, &VehicleInput { throttle: 1.0, ..Default::default() }, &flat, VEHICLE_FIXED_DT);
            strongest = strongest.max(collide_polygons(&mut w, &spec, &[&ell]).strength);
            assert!(
                polygon_distance(w.x, w.z, &ell) > -0.01,
                "never embedded, ({}, {})",
                w.x, w.z
            );
        }
        assert!(strongest > 10.0, "real impact {strongest}");
        assert!(w.z < 20.0, "stopped at the face, z {}", w.z);
    }

    #[test]
    fn car_vs_car_contacts_at_the_body_not_before() {
        let spec = VehicleSpec::stock();
        // Side-by-side with a 0.4 m body gap: no contact.
        let mut a = Vehicle::new(0.0, 0.0, 0.0, &spec);
        let mut b = Vehicle::new(2.65, 0.0, 0.0, &spec);
        a.vz = 20.0;
        b.vz = 20.0;
        assert_eq!(collide_vehicle(&mut a, &spec, &mut b, &spec).strength, 0.0);
        // Nose-to-tail: contact before bodies overlap (centre
        // gap 4.4 m < body length 4.74 m would already overlap
        // visually; footprint circles touch at ~4.46 m).
        let mut c = Vehicle::new(0.0, 0.0, 0.0, &spec);
        let mut d = Vehicle::new(0.0, 4.4, 0.0, &spec);
        c.vz = 25.0;
        d.vz = 5.0;
        let hit = collide_vehicle(&mut c, &spec, &mut d, &spec);
        assert!(hit.strength > 5.0, "rear-end contact {}", hit.strength);
        assert!(d.vz > 5.0, "struck car pushed {}", d.vz);
    }

    #[test]
    fn deterministic_replay() {
        let spec = VehicleSpec::stock();
        let run = || {
            let mut v = Vehicle::new(1.0, 2.0, 0.3, &spec);
            for i in 0..600 {
                let input = VehicleInput {
                    throttle: 1.0,
                    steer: ((i as f32) * 0.02).sin() * 0.8,
                    handbrake: i % 200 > 170,
                    nitro: i % 300 > 240,
                    ..Default::default()
                };
                step_vehicle(&mut v, &spec, &input, &flat, VEHICLE_FIXED_DT);
            }
            (v.x, v.z, v.heading, v.gear)
        };
        assert_eq!(run(), run());
    }
}
