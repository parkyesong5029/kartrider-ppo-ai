// Pure headless KartSim vehicle simulation instance with deterministic execution,
// multi-direction wall raycasts, and local-frame centerline waypoints.
import { readFileSync } from "node:fs";
import * as driving from "../../third_party/KartSim/client/src/generated/driving.js";
import { NormalRaceCoordinator } from "../../third_party/KartSim/client/src/vehicle/normal-race-coordinator";
import {
  DrivingAction,
  DrivingInputAccumulator,
} from "../../third_party/KartSim/client/src/input/driving-input";
import { bundledVehicleSpecCatalog } from "../../third_party/KartSim/client/src/physics/bundled";
import { vehiclePhysicsParameters } from "../../third_party/KartSim/client/src/driving/physics-parameters";
import {
  defaultCnSpeedType,
  speedBaseline,
} from "../../third_party/KartSim/client/src/physics/speed-baseline";
import { placeAtStart, snapStartToGround } from "../../third_party/KartSim/client/src/timeattack/start-grid";
import { sampleRoute } from "../../third_party/KartSim/client/src/world/route";
import type { LoadedTrack } from "./track_loader";

const PRE_START_TICKS = 30;

const D: any = driving;

// Observation and telemetry dimensions
export const RAY_ANGLES_DEG = [
  -105, -90, -75, -60, -45, -35, -25, -15, -7, 0, 7, 15, 25, 35, 45, 60, 75, 90, 105,
] as const;
export const CLIFF_ANGLES_DEG = [-90, -65, -45, -28, -14, 0, 14, 28, 45, 65, 90] as const;
export const WAYPOINT_DISTANCES = [6, 14, 24, 36, 52, 72, 96, 125] as const;
export const NUM_PHYSICS_OBS = 34; // 19 physics + 5 prev_input + 10 pro telemetry/phase
export const NUM_RAYS = RAY_ANGLES_DEG.length; // 19
export const NUM_CLIFF_RAYS = CLIFF_ANGLES_DEG.length; // 11
export const NUM_WAYPOINTS = WAYPOINT_DISTANCES.length; // 8
export const OBS_DIM = NUM_PHYSICS_OBS + NUM_RAYS + NUM_CLIFF_RAYS + NUM_WAYPOINTS * 3; // 34 + 19 + 11 + 24 = 88
export const INFO_DIM = 16;

const MAX_RAY_DIST = 80.0;
const RAY_COS = new Float64Array(NUM_RAYS);
const RAY_SIN = new Float64Array(NUM_RAYS);
for (let i = 0; i < NUM_RAYS; i++) {
  const rad = (RAY_ANGLES_DEG[i]! * Math.PI) / 180;
  RAY_COS[i] = Math.cos(rad);
  RAY_SIN[i] = Math.sin(rad);
}
const CLIFF_COS = new Float64Array(NUM_CLIFF_RAYS);
const CLIFF_SIN = new Float64Array(NUM_CLIFF_RAYS);
for (let i = 0; i < NUM_CLIFF_RAYS; i++) {
  const rad = (CLIFF_ANGLES_DEG[i]! * Math.PI) / 180;
  CLIFF_COS[i] = Math.cos(rad);
  CLIFF_SIN[i] = Math.sin(rad);
}

// Action bitmask: [Up(1), Down(2), Left(4), Right(8), Drift(16), Boost(32), Exceed(64)]
const BIT_TO_ACTION: ReadonlyArray<[number, number]> = [
  [1, DrivingAction.Forward],
  [2, DrivingAction.Reverse],
  [4, DrivingAction.SteerLeft],
  [8, DrivingAction.SteerRight],
  [16, DrivingAction.Drift],
  [32, DrivingAction.UseItemOrBooster],
  [64, DrivingAction.GaugeState],
];

// Status flag bits packed in info[14]
export const FLAG_WALL_HIT = 1;
export const FLAG_DRIFTING = 2;
export const FLAG_BOOSTING = 4;
export const FLAG_INSTANT_BOOST_READY = 8;
export const FLAG_RESCUED = 16;
export const FLAG_STUCK = 32;
export const FLAG_FELL = 64;
export const FLAG_FINISHED = 128;
export const FLAG_MINI_BOOST = 256;

const SPEED_TYPE_FIELDS = [
  "mass", "airFriction", "dragFactor", "forwardAccel", "backwardAccel", "gripBrake", "slipBrake",
  "maxSteerDeg", "steerConstraint", "frontGripFactor", "rearGripFactor", "driftTrigFactor",
  "driftTrigTime", "driftSlipFactor", "driftEscapeForce", "cornerDrawFactor", "driftMaxGauge",
  "transAccelFactor", "boostAccelFactor", "steerLeanFactor", "normalBoosterTime", "teamBoosterTime",
] as const;

function applySpeedTier<T extends Record<string, any>>(
  spec: T,
  version: string,
  speedGrade: number,
): T {
  const fields: any = speedBaseline(version as any, speedGrade);
  const result: Record<string, any> = { ...spec };
  for (const name of SPEED_TYPE_FIELDS) {
    if (name === "driftMaxGauge" && fields.driftMaxGauge === 1) {
      result[name] = 1;
      continue;
    }
    if ((name === "normalBoosterTime" || name === "teamBoosterTime") && fields[name] === 2_000_000) {
      result[name] = 2_000_000;
      continue;
    }
    const delta = fields[name] - (defaultCnSpeedType as any)[name];
    if (delta !== 0) result[name] = Math.fround(result[name] + delta);
  }
  return result as T;
}

const NEXT_ANIM_STATE: Record<number, number> = { 1: 2, 6: 2, 3: 0, 4: 5 };

/** Pure-TS replica of KartSim's transform-booster animation slot state machine (no Three.js). */
class HeadlessKartAnimation {
  state = 0;
  private enteredAt = 0;
  private override = 0;

  constructor(private readonly clips: Record<number, number>) {}

  private enter(state: number, time: number, duration: number): void {
    if (!(state in this.clips)) return;
    this.state = state;
    this.enteredAt = time;
    this.override = duration > 0 ? duration : 0;
  }

  update(
    time: number,
    charging: boolean,
    transformTime: number,
    dualMode: number,
    physicsState: number,
  ): number {
    if (dualMode === 1 || dualMode === 2) {
      if (charging && this.state === 2) this.enter(4, time, transformTime);
    } else if (physicsState !== 10 && (this.state === 4 || this.state === 5)) {
      this.enter(6, time, 0);
    }
    if (charging && (this.state === 0 || this.state === 3)) {
      this.enter(1, time, transformTime);
    } else if (!charging && (this.state === 1 || this.state === 2)) {
      this.enter(3, time, 0);
    }
    if (this.enteredAt === 0) this.enteredAt = time;
    const next = NEXT_ANIM_STATE[this.state];
    if (
      this.state in this.clips &&
      next !== undefined &&
      time - this.enteredAt >= (this.override > 0 ? this.override : this.clips[this.state]!)
    ) {
      this.enter(next, time, 0);
    }
    return this.state;
  }

  enterDualUse(): number {
    if (this.state < 4) this.enter(4, 0, 1);
    return this.state;
  }
}

export interface KartProfileData {
  itemId: number;
  internalId: string;
  systemKey?: string;
  engineGrade: number;
  body: Record<string, string>;
  visual: {
    autoChargeLowSpeed: number;
    driftGaugeReset: boolean;
    wheelPosition: number;
    transformTime: number;
    isTransformAutoCharge: boolean;
  };
  box: {
    rawHalfWidth: number;
    rawHalfLength: number;
    scaleX: number;
    scaleY: number;
    rawHeight: number;
  };
  clipMs: Record<number, number>;
}

export function loadKartProfile(profilesPath: string, kartId: number): KartProfileData {
  const data = JSON.parse(readFileSync(profilesPath, "utf8"));
  const profile = data.profiles[String(kartId)];
  if (!profile) {
    throw new Error(`Kart profile ${kartId} not found in ${profilesPath}`);
  }
  return profile;
}

function mulberry32(seed: number): () => number {
  let state = (seed * 2654435761) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

const ROUTE_REWIND_M = 20;

export class HeadlessRaceInstance {
  readonly track: LoadedTrack;
  readonly profile: KartProfileData;
  readonly dualBoostMode: "keys" | "auto";
  readonly speedGrade: number;
  private readonly vehicleArgs: [unknown, unknown];

  v: any;
  coord!: NormalRaceCoordinator;
  acc!: DrivingInputAccumulator;
  private animation!: HeadlessKartAnimation;
  private lastPhysicsState = 0;

  nowMs = 0;
  startAtMs = 0;
  heldMask = 0;
  done = false;
  finished = false;
  fell = false;
  stuck = false;
  rescuedThisStep = false;
  wallHitThisStep = false;
  raceMs = 0;
  lastLap = 0;
  lowSpeedStartedAt = 0;

  constructor(
    track: LoadedTrack,
    profile: KartProfileData,
    dualBoostMode: "keys" | "auto" = "keys",
    speedGrade = 7,
  ) {
    this.track = track;
    this.profile = profile;
    this.dualBoostMode = dualBoostMode;
    this.speedGrade = speedGrade;

    const identity = { itemId: profile.itemId, systemKey: profile.systemKey };
    const spec = bundledVehicleSpecCatalog().createVehicleParameters(
      identity,
      speedGrade,
      profile.body,
      "国服" as any,
    );
    const tuned = applySpeedTier(spec.spec as any, "国服", speedGrade);
    this.vehicleArgs = [
      vehiclePhysicsParameters(tuned as any, profile.visual, profile.engineGrade),
      { ...profile.box },
    ];
  }

  private createVehicle(): any {
    const v: any = new D.AL(this.vehicleArgs[0], this.vehicleArgs[1], false, this.speedGrade === 4);
    if (this.dualBoostMode !== "auto") {
      v.setDualBoostAuto(false, this.profile.itemId);
    }
    this.v = v;
    return v;
  }

  reset(
    seed = 0,
    startMode = 0, // 0 = official start grid, 1 = random section, 2 = specific section
    sectionId = 0,
    tickMs = 16,
  ): void {
    const rng = mulberry32(seed);
    const v = this.createVehicle();

    this.heldMask = 0;
    this.done = false;
    this.finished = false;
    this.fell = false;
    this.stuck = false;
    this.rescuedThisStep = false;
    this.wallHitThisStep = false;
    this.raceMs = 0;
    this.lowSpeedStartedAt = 0;
    this.animation = new HeadlessKartAnimation(this.profile.clipMs);
    this.lastPhysicsState = 0;

    if (startMode === 0) {
      const stage: any = {
        host: {
          getPhysics: () => v,
          getTrack: () => this.track.world,
          currentPlayerSlot: 0,
          session: { ghosts: [] },
        },
        traceGround: (origin: any, direction: any) => {
          const hit = this.track.world.rayQuery(origin, direction, false);
          return hit ? { ...hit.point } : undefined;
        },
        snapStartToGround: (point: any) => snapStartToGround(stage, point),
        seedGhostStart() {},
      };
      placeAtStart(stage, { slotOffset: () => 0 });
      v.setRaceMotionLocked(true);
      this.coord = new NormalRaceCoordinator("solo", this.track.world, v, () => {}, {
        isSoloMode: () => true,
        isMultiplayerMode: () => false,
      });
      this.acc = new DrivingInputAccumulator();
      this.nowMs = 10_000;
      const preStartTicks = PRE_START_TICKS;
      this.startAtMs = this.nowMs + preStartTicks * tickMs;
      for (let i = 0; i < preStartTicks; i++) {
        this.nowMs += tickMs;
        this.coord.run(this.nowMs, this.acc.snapshot());
      }
      v.setRaceMotionLocked(false);
      v.synchronizeClock(this.nowMs);
      this.lastLap = this.track.world.getRouteState(v).lap;
    } else {
      const sections = this.track.road.sections;
      let spawn: { section: number; position: any; forward: any; up: any } | undefined;
      if (startMode === 2) {
        const targetSec = clamp(sectionId, 0, sections.length - 1);
        const candidates = this.track.safeSpawnsBySection[targetSec] ?? [];
        if (candidates.length > 0) {
          spawn = candidates[Math.floor(rng() * candidates.length)]!;
        } else {
          // Walk backwards to nearest section with a safe grounded road spawn
          for (let back = 1; back < sections.length; back++) {
            const altSec = (targetSec - back + sections.length) % sections.length;
            const alt = this.track.safeSpawnsBySection[altSec] ?? [];
            if (alt.length > 0) {
              spawn = alt[Math.floor(rng() * alt.length)]!;
              break;
            }
          }
        }
      } else if (this.track.allSafeSpawns.length > 0) {
        spawn = this.track.allSafeSpawns[Math.floor(rng() * this.track.allSafeSpawns.length)]!;
      }

      const targetSec = spawn ? spawn.section : clamp(sectionId, 0, sections.length - 1);
      const fallbackFrame = sections[targetSec]!.frames[0]!;
      const frame = spawn ?? {
        position: fallbackFrame.position,
        forward: fallbackFrame.forward,
        up: fallbackFrame.up,
      };
      v.resetFromRouteFrame({
        ...this.track.world.getStart(),
        position: frame.position,
        forward: frame.forward,
        up: frame.up,
      });
      this.track.world.resetRouteState(v, v.body.position);
      this.track.world.warpRouteToSection(v, targetSec);
      const curRoute = this.track.world.getRouteState(v);
      const cumBase = this.track.sectionCumDist[targetSec] ?? 0;
      this.track.world.routeStates.set(v, {
        ...curRoute,
        lap: 1,
        completedDistance: cumBase,
        distance: Math.fround(cumBase + curRoute.localDistance),
      });
      v.state.trackProgress = this.track.world.getRouteState(v).distance;
      v.setRaceMotionLocked(true);
      this.coord = new NormalRaceCoordinator("solo", this.track.world, v, () => {}, {
        isSoloMode: () => true,
        isMultiplayerMode: () => false,
      });
      this.acc = new DrivingInputAccumulator();
      this.nowMs = 10_000;
      for (let i = 0; i < 5; i++) {
        this.nowMs += tickMs;
        v.updateLockedIngameClock(this.nowMs);
      }
      this.startAtMs = this.nowMs - 60_000;
      v.setRaceMotionLocked(false);
      v.synchronizeClock(this.nowMs);
      // Flying start for practice spawns: match real mid-race speed, gauge, and nitro inventory
      const flySpeed = (140 + rng() * 130) / 3.6;
      v.body.linearVelocity.x = frame.forward.x * flySpeed;
      v.body.linearVelocity.y = 0;
      v.body.linearVelocity.z = frame.forward.z * flySpeed;
      v.runtime.committedGauge = Math.fround(rng() * 0.95 * Math.max(v.tuning.driftMaxGauge, 1));
      const numNitros = Math.floor(rng() * 3);
      for (let k = 0; k < numNitros; k++) {
        const empty = v.runtime.speedSlots.indexOf(-1);
        if (empty >= 0) v.runtime.speedSlots[empty] = 6;
      }
      v.state.boostGauge = v.mainGaugeRatio();
      v.state.nitro = v.runtime.speedSlots.filter((slot: number) => slot === 6 || slot === 14).length;
      this.lastLap = 1;
    }
  }

  private routeCommand(effect: any): void {
    const v = this.v;
    const snapshot = this.acc.snapshot();
    switch (effect.kind) {
      case "drift-start":
      case "drift-stop":
      case "reverse-down":
      case "reverse-up":
      case "use-item-or-booster":
        v.handleDrivingCommand(effect, snapshot);
        return;
      case "forward-down":
      case "forward-up":
        v.handleDrivingCommand(effect, snapshot);
        if (Math.abs(this.nowMs - this.startAtMs) <= 100) v.startRaceBooster();
        return;
      case "instant-acceleration":
        if (!v.runtime.raceMotionLocked) v.handleDrivingCommand(effect, snapshot);
        return;
    }
  }

  private applyActionMask(mask: number): void {
    const diff = mask ^ this.heldMask;
    if (diff === 0) return;
    const events: Array<{ action: number; down: boolean }> = [];
    for (let i = 0; i < BIT_TO_ACTION.length; i++) {
      const [bit, action] = BIT_TO_ACTION[i]!;
      if ((diff & bit) !== 0) {
        events.push({ action, down: (mask & bit) !== 0 });
      }
    }
    this.heldMask = mask;
    if (events.length > 0) {
      this.acc.dispatch(events, (effect) => this.routeCommand(effect));
    }
  }

  step(actionMask: number, dtMs = 16, repeat = 1): boolean {
    this.wallHitThisStep = false;
    this.rescuedThisStep = false;
    if (this.done) return true;

    for (let r = 0; r < repeat; r++) {
      if (this.done) break;
      this.stepOnce(actionMask, dtMs);
    }
    return this.done;
  }

  private stepOnce(actionMask: number, dtMs: number): void {
    const v = this.v;
    this.nowMs += dtMs;
    this.applyActionMask(actionMask);

    const routeBefore = this.track.world.getRouteState(v);
    const posBeforeX = v.body.position.x;
    const posBeforeY = v.body.position.y;
    const posBeforeZ = v.body.position.z;

    this.coord.run(this.nowMs, this.acc.snapshot());
    v.updateModeInventory();

    // Update headless transform animation state machine (drives transAccelFactor)
    const animIn = v.consumeKartAnimationInput();
    if (animIn) {
      const charging =
        (this.profile.visual.isTransformAutoCharge &&
          animIn.displaySpeedKmh > this.profile.visual.autoChargeLowSpeed) ||
        (animIn.physicsState > 2 && animIn.physicsState < 12);
      v.setAnimationSlot(
        this.animation.update(
          this.nowMs,
          charging,
          this.profile.visual.transformTime,
          animIn.dualMode,
          animIn.physicsState,
        ),
      );
    }
    const physicsState = v.runtime.physicsState;
    if (physicsState !== this.lastPhysicsState) {
      this.lastPhysicsState = physicsState;
      if (physicsState === 10 && v.runtime.dualBoosterMode === 3) {
        v.setAnimationSlot(this.animation.enterDualUse());
      }
    }

    if (v.runtime.collisionMotionHit) {
      this.wallHitThisStep = true;
    }

    const route = this.track.world.getRouteState(v);
    if (route.lap !== this.lastLap) {
      this.lastLap = route.lap;
      if (route.lap > this.track.laps) {
        this.finished = true;
        this.done = true;
        this.raceMs = Math.max(0, this.nowMs - this.startAtMs);
      }
    }

    // Check fall / off-track reset planes / NaN / stuck
    if (!this.done && (!Number.isFinite(v.body.position.x) || v.body.position.y < -5)) {
      this.fell = true;
      this.done = true;
    }
    if (!this.done && v.consumeRailResetRequest()) {
      this.fell = true;
      this.rescuedThisStep = true;
      this.done = true;
    }
    if (!this.done && v.consumeAutomaticResetRequest()) {
      this.stuck = true;
      this.done = true;
    }
    if (!this.done) {
      const vel = v.body.linearVelocity;
      const lowSpeed =
        (this.heldMask & 3) !== 0 && vel.x * vel.x + vel.y * vel.y + vel.z * vel.z <= 1;
      if (!lowSpeed) {
        this.lowSpeedStartedAt = 0;
      } else if (this.lowSpeedStartedAt === 0) {
        this.lowSpeedStartedAt = this.nowMs;
      } else if (this.nowMs - this.lowSpeedStartedAt > 2000) {
        this.lowSpeedStartedAt = 0;
        this.stuck = true;
      }
    }

    // Guard against overlapping-gate false backward section jumps
    if (!this.done) {
      const after = this.track.world.getRouteState(v);
      if (after.lap === routeBefore.lap && routeBefore.distance - after.distance > ROUTE_REWIND_M) {
        const sec = this.track.world.sections[routeBefore.section];
        if (sec) {
          const sample = sampleRoute(this.track.world.sections, routeBefore, 0, 0);
          if (sample.sampled) {
            const dx = v.body.position.x - posBeforeX;
            const dy = v.body.position.y - posBeforeY;
            const dz = v.body.position.z - posBeforeZ;
            const moved = Math.hypot(dx, dy, dz);
            const along = dx * sample.direction.x + dy * sample.direction.y + dz * sample.direction.z;
            const lost = routeBefore.distance - after.distance;
            if (lost > moved + 5 && along > 0) {
              const localDistance = Math.min(sec.length, routeBefore.localDistance + along);
              const restored = {
                ...routeBefore,
                localDistance,
                distance: Math.fround(routeBefore.completedDistance + localDistance),
              };
              this.track.world.routeStates.set(v, restored);
              v.state.trackProgress = restored.distance;
            }
          }
        }
      }
    }

    if (!this.finished) {
      this.raceMs = Math.max(0, this.nowMs - this.startAtMs);
    }
  }

  /** Write 59 normalized float32 observations and 16 float64 telemetry fields. */
  writeObservation(obsOut: Float32Array, obsOffset: number, infoOut: Float64Array, infoOffset: number): void {
    const v = this.v;
    const body = v.body;
    const rt = v.runtime;
    const st = v.state;
    const pos = body.position;
    const fwd = body.forward;
    const right = body.right;
    const up = body.up;
    const vel = body.linearVelocity;
    const route = this.track.world.getRouteState(v);

    // Current centerline sample
    let curCenterX = pos.x;
    let curCenterZ = pos.z;
    let curDirX = fwd.x;
    let curDirY = fwd.y;
    let curDirZ = fwd.z;
    try {
      const s0 = sampleRoute(this.track.world.sections, route, 0, 0);
      if (s0.sampled) {
        curCenterX = s0.point.x;
        curCenterZ = s0.point.z;
        curDirX = s0.direction.x;
        curDirY = s0.direction.y;
        curDirZ = s0.direction.z;
      }
    } catch {
      // fallback to vehicle forward
    }

    // Horizontal forward unit vector for heading error & raycast fan
    const fLen = Math.hypot(fwd.x, fwd.z) || 1;
    const fx = fwd.x / fLen;
    const fz = fwd.z / fLen;
    // Right unit vector in horizontal XZ plane (consistent with KartSim right = body.right)
    const rLen = Math.hypot(right.x, right.z) || 1;
    const rx = right.x / rLen;
    const rz = right.z / rLen;

    const dLen = Math.hypot(curDirX, curDirZ) || 1;
    const tdx = curDirX / dLen;
    const tdz = curDirZ / dLen;

    const headingCos = clamp(fx * tdx + fz * tdz, -1, 1);
    const headingSin = clamp(rx * tdx + rz * tdz, -1, 1);

    // Signed lateral offset from track centerline (right of track tangent)
    const trackRightX = -tdz;
    const trackRightZ = tdx;
    const latOffset = (pos.x - curCenterX) * trackRightX + (pos.z - curCenterZ) * trackRightZ;

    const kmh = v.displaySpeedKmh();
    const maxGauge = Math.max(v.tuning.driftMaxGauge, 1);
    const gaugeRatio = clamp((rt.committedGauge + (rt.pendingGauge ?? 0)) / maxGauge, 0, 1);
    const drifting = rt.activeDrift || rt.driftDecay > 0 ? 1 : 0;
    const instantBoostReady = rt.driftLifecycleB50 > 0 ? 1 : 0;
    const boostTime = st.boostTime ?? 0;
    const exceedCap = Math.max(v.tuning.instAccelGaugeLength ?? 0, 1);
    const exceedGaugeRatio =
      (v.tuning.instAccelGaugeLength ?? 0) > 0
        ? clamp((rt.instantGauge ?? 0) / exceedCap, 0, 1)
        : 0;
    const exceeding = rt.instantAccelerationActive ? 1 : 0;
    const dualBoosting = rt.physicsState === 10 ? 1 : 0;

    let o = obsOffset;
    obsOut[o++] = clamp(kmh / 300.0, -0.5, 1.5);
    obsOut[o++] = clamp((rt.localForwardSpeed ?? 0) / 90.0, -1.0, 1.5);
    obsOut[o++] = clamp((rt.localRightSpeed ?? 0) / 50.0, -1.5, 1.5);
    obsOut[o++] = clamp(vel.y / 30.0, -1.5, 1.5);
    obsOut[o++] = clamp(body.angularVelocity.y / 5.0, -2.0, 2.0);
    obsOut[o++] = headingSin;
    obsOut[o++] = headingCos;
    obsOut[o++] = clamp(latOffset / 20.0, -2.0, 2.0);
    obsOut[o++] = drifting;
    obsOut[o++] = clamp(st.driftDirection ?? 0, -1, 1);
    obsOut[o++] = gaugeRatio;
    obsOut[o++] = clamp((st.nitro ?? 0) / 2.0, 0, 1);
    obsOut[o++] = clamp(boostTime / 4.0, 0, 1);
    obsOut[o++] = instantBoostReady;
    obsOut[o++] = v.wheels.grounded ? 1 : 0;
    obsOut[o++] = this.wallHitThisStep ? 1 : 0;
    obsOut[o++] = exceedGaugeRatio;
    obsOut[o++] = exceeding;
    obsOut[o++] = dualBoosting;
    // Previous tick held keys: [steer(-1/0/+1), accel(+1/0/-1), drift, boost, exceed]
    obsOut[o++] = (this.heldMask & 4) ? -1 : (this.heldMask & 8) ? 1 : 0;
    obsOut[o++] = (this.heldMask & 1) ? 1 : (this.heldMask & 2) ? -1 : 0;
    obsOut[o++] = (this.heldMask & 16) ? 1 : 0;
    obsOut[o++] = (this.heldMask & 32) ? 1 : 0;
    obsOut[o++] = (this.heldMask & 64) ? 1 : 0;
    // Pro KartRider telemetry + periodic lap phase + finish-awareness
    const lapPhase = (2 * Math.PI * (route.distance ?? 0)) / Math.max(this.track.lapLength, 1);
    const animSlot = rt.animationSlot ?? 0;
    obsOut[o++] = clamp(fwd.y * 2.0, -1.5, 1.5);
    obsOut[o++] = clamp(right.y * 2.0, -1.5, 1.5);
    obsOut[o++] = clamp((st.steering ?? 0) * 5.0, -2.0, 2.0);
    obsOut[o++] = clamp((st.driftTime ?? 0) / 2.0, 0.0, 1.5);
    obsOut[o++] = clamp(st.slipAngle ?? 0, -1.5, 1.5);
    obsOut[o++] = rt.physicsState === 2 ? 1 : 0;
    obsOut[o++] = animSlot === 2 || animSlot === 4 || animSlot === 5 || animSlot === 6 ? 1 : 0;
    obsOut[o++] = Math.sin(lapPhase);
    obsOut[o++] = Math.cos(lapPhase);
    obsOut[o++] = route.lap >= this.track.laps ? 1 : 0;

    // 19 wall raycasts around vehicle forward vector at height y + 0.6 m
    const ox = pos.x;
    const oy = pos.y + 0.6;
    const oz = pos.z;
    const rayGrid = this.track.rayGrid;
    // Slight pitch component from forward.y so slopes don't falsely hit floor/ceiling
    const fPitch = clamp(fwd.y, -0.35, 0.35);
    for (let i = 0; i < NUM_RAYS; i++) {
      const c = RAY_COS[i]!;
      const s = RAY_SIN[i]!;
      const dirX = fx * c + rx * s;
      const dirZ = fz * c + rz * s;
      const dirY = fPitch * c;
      const frac = rayGrid.castWallFraction(
        ox,
        oy,
        oz,
        dirX * MAX_RAY_DIST,
        dirY * MAX_RAY_DIST,
        dirZ * MAX_RAY_DIST,
      );
      obsOut[o++] = frac;
    }

    // 11 cliff / road-edge floor-dropoff rays (essential for open-cliff tracks like ice_I01)
    for (let i = 0; i < NUM_CLIFF_RAYS; i++) {
      const c = CLIFF_COS[i]!;
      const s = CLIFF_SIN[i]!;
      const dirX = fx * c + rx * s;
      const dirZ = fz * c + rz * s;
      obsOut[o++] = rayGrid.castCliffFraction(pos.x, pos.y, pos.z, dirX, fPitch * c, dirZ);
    }

    // K = 8 upcoming waypoints in vehicle local frame + signed curvature
    const sections = this.track.world.sections;
    for (let k = 0; k < NUM_WAYPOINTS; k++) {
      const dist = WAYPOINT_DISTANCES[k]!;
      let relRight = 0;
      let relFwd = dist / 125.0;
      let curvSin = 0;
      try {
        const s = sampleRoute(sections, route, dist, 0);
        if (s.sampled) {
          const vx = s.point.x - pos.x;
          const vy = s.point.y - pos.y;
          const vz = s.point.z - pos.z;
          relRight = clamp((vx * right.x + vy * right.y + vz * right.z) / 40.0, -2.5, 2.5);
          relFwd = clamp((vx * fwd.x + vy * fwd.y + vz * fwd.z) / 125.0, -1.5, 1.5);
          const sLen = Math.hypot(s.direction.x, s.direction.z) || 1;
          const sx = s.direction.x / sLen;
          const sz = s.direction.z / sLen;
          curvSin = clamp(rx * sx + rz * sz, -1, 1);
        }
      } catch {
        // leave default forward
      }
      obsOut[o++] = relRight;
      obsOut[o++] = relFwd;
      obsOut[o++] = curvSin;
    }

    // Sanitize any unexpected non-finite values in obs
    for (let i = obsOffset; i < obsOffset + OBS_DIM; i++) {
      if (!Number.isFinite(obsOut[i]!)) obsOut[i] = 0;
    }

    // Raw float64 telemetry for exact bit-level verification and Python reward shaping
    const flags =
      (this.wallHitThisStep ? FLAG_WALL_HIT : 0) |
      (drifting ? FLAG_DRIFTING : 0) |
      (boostTime > 0 ? FLAG_BOOSTING : 0) |
      (instantBoostReady ? FLAG_INSTANT_BOOST_READY : 0) |
      (this.rescuedThisStep ? FLAG_RESCUED : 0) |
      (this.stuck ? FLAG_STUCK : 0) |
      (this.fell ? FLAG_FELL : 0) |
      (this.finished ? FLAG_FINISHED : 0) |
      (rt.physicsState === 2 ? FLAG_MINI_BOOST : 0);

    let io = infoOffset;
    infoOut[io++] = pos.x;
    infoOut[io++] = pos.y;
    infoOut[io++] = pos.z;
    infoOut[io++] = vel.x;
    infoOut[io++] = vel.y;
    infoOut[io++] = vel.z;
    infoOut[io++] = kmh;
    infoOut[io++] = gaugeRatio;
    infoOut[io++] = st.nitro ?? 0;
    infoOut[io++] = boostTime;
    infoOut[io++] = route.distance;
    infoOut[io++] = route.lap;
    infoOut[io++] = route.section;
    infoOut[io++] = this.raceMs;
    infoOut[io++] = flags;
    infoOut[io++] = this.track.lapLength;
  }
}
