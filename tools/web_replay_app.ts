// Browser 3D WebGL Replay & Parity Verifier running KartSim's actual physics,
// parseAIInput, DrivingInputAccumulator, TrackWorld, and Three.js renderer.
import * as THREE from "three";
import { inflate } from "pako";

import * as formats from "../third_party/KartSim/client/src/generated/formats.js";
import * as driving from "../third_party/KartSim/client/src/generated/driving.js";
import { RhoReader } from "../third_party/KartSim/client/src/codecs/rho";
import { Rho5Reader } from "../third_party/KartSim/client/src/codecs/rho5";
import { extractTrackRoute } from "../third_party/KartSim/client/src/resources/track-model-admission";
import { createTrackWorld } from "../third_party/KartSim/client/src/world/create-track-world";
import { installWorldOverrides } from "../third_party/KartSim/client/src/world/install";
import { StaticTrackSurface } from "../third_party/KartSim/client/src/world/static-track-surface";
import { NormalRaceCoordinator } from "../third_party/KartSim/client/src/vehicle/normal-race-coordinator";
import {
  DrivingAction,
  DrivingInputAccumulator,
  type DrivingInputEvent,
} from "../third_party/KartSim/client/src/input/driving-input";
import { parseAIInput } from "../third_party/KartSim/client/src/timeattack/ai-input-file";
import { bundledVehicleSpecCatalog } from "../third_party/KartSim/client/src/physics/bundled";
import { vehiclePhysicsParameters } from "../third_party/KartSim/client/src/driving/physics-parameters";
import {
  defaultCnSpeedType,
  speedBaseline,
} from "../third_party/KartSim/client/src/physics/speed-baseline";
import { placeAtStart, snapStartToGround } from "../third_party/KartSim/client/src/timeattack/start-grid";

const F: any = formats;
const D: any = driving;

class ReplayTrackWorld {}
installWorldOverrides(ReplayTrackWorld as any);

const SPEED_TYPE_FIELDS = [
  "mass", "airFriction", "dragFactor", "forwardAccel", "backwardAccel", "gripBrake", "slipBrake",
  "maxSteerDeg", "steerConstraint", "frontGripFactor", "rearGripFactor", "driftTrigFactor",
  "driftTrigTime", "driftSlipFactor", "driftEscapeForce", "cornerDrawFactor", "driftMaxGauge",
  "transAccelFactor", "boostAccelFactor", "steerLeanFactor", "normalBoosterTime", "teamBoosterTime",
] as const;

function applySpeedTier<T extends Record<string, any>>(spec: T, version: string, speedGrade: number): T {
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
class ReplayKartAnimation {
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
  update(time: number, charging: boolean, transformTime: number, dualMode: number, physicsState: number): number {
    if (dualMode === 1 || dualMode === 2) {
      if (charging && this.state === 2) this.enter(4, time, transformTime);
    } else if (physicsState !== 10 && (this.state === 4 || this.state === 5)) {
      this.enter(6, time, 0);
    }
    if (charging && (this.state === 0 || this.state === 3)) this.enter(1, time, transformTime);
    else if (!charging && (this.state === 1 || this.state === 2)) this.enter(3, time, 0);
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

async function fetchTrackBytes(trackId: string): Promise<Uint8Array> {
  const idxResp = await fetch("/__p3553/archive-index");
  if (!idxResp.ok) throw new Error(`Failed to fetch archive-index: ${idxResp.status}`);
  const idxBuf = new Uint8Array(await idxResp.arrayBuffer());
  const index = JSON.parse(new TextDecoder("utf-8").decode(inflate(idxBuf)));

  const reverse = /_rvs$/i.test(trackId);
  const sourceTrackId = reverse ? trackId.replace(/_rvs$/i, "") : trackId;
  const targetFile = reverse ? "track_rvs.1s" : "track.1s";

  const rhoEntry = (index.rho as any[]).find(
    (r) => r.name.toLowerCase() === `track_${sourceTrackId}.rho`.toLowerCase(),
  );
  if (rhoEntry) {
    const resp = await fetch(`/p3553/${rhoEntry.name}`);
    if (!resp.ok) throw new Error(`Failed to fetch ${rhoEntry.name}: ${resp.status}`);
    const full = new Uint8Array(await resp.arrayBuffer());
    const source = {
      name: rhoEntry.name,
      size: full.length,
      arrayBuffer: async () => full.buffer,
      slice: (start = 0, end = full.length) => ({
        arrayBuffer: async () => full.slice(start, end).buffer,
      }),
    };
    return new Uint8Array(await new RhoReader(source as any, rhoEntry).read(targetFile));
  }

  const trackPath = `track_/${sourceTrackId}/${targetFile}`;
  const rho5Entry = (index.rho5 ?? []).find((pack: any) =>
    pack.files.some((f: any) => f.path.toLowerCase() === trackPath.toLowerCase()),
  );
  if (!rho5Entry) throw new Error(`Track ${trackId} not found in mirror p3553`);

  const fetchPart = async (name: string) => {
    const resp = await fetch(`/p3553/${name}`);
    const full = new Uint8Array(await resp.arrayBuffer());
    return {
      name,
      size: full.length,
      arrayBuffer: async () => full.buffer,
      slice: (start = 0, end = full.length) => ({
        arrayBuffer: async () => full.slice(start, end).buffer,
      }),
    };
  };
  const parts = await Promise.all(
    [...rho5Entry.parts].sort((a: any, b: any) => a.id - b.id).map((p: any) => fetchPart(p.name)),
  );
  return new Uint8Array(await new Rho5Reader(rho5Entry, parts as any).read(trackPath));
}

function buildTrackMeshes(road: any): THREE.Group {
  const group = new THREE.Group();
  const roadPos: number[] = [];
  const roadNorm: number[] = [];
  const wallPos: number[] = [];
  const wallNorm: number[] = [];

  for (const t of road.collisionTriangles) {
    const isFloor = Math.abs(t.normal.y) >= 0.65;
    const pos = isFloor ? roadPos : wallPos;
    const norm = isFloor ? roadNorm : wallNorm;
    pos.push(t.a.x, t.a.y, t.a.z, t.b.x, t.b.y, t.b.z, t.c.x, t.c.y, t.c.z);
    norm.push(
      t.normal.x, t.normal.y, t.normal.z,
      t.normal.x, t.normal.y, t.normal.z,
      t.normal.x, t.normal.y, t.normal.z,
    );
  }

  const roadGeo = new THREE.BufferGeometry();
  roadGeo.setAttribute("position", new THREE.Float32BufferAttribute(roadPos, 3));
  roadGeo.setAttribute("normal", new THREE.Float32BufferAttribute(roadNorm, 3));
  const roadMat = new THREE.MeshStandardMaterial({
    color: 0x3b4252,
    roughness: 0.85,
    metalness: 0.05,
    side: THREE.DoubleSide,
  });
  group.add(new THREE.Mesh(roadGeo, roadMat));

  const wallGeo = new THREE.BufferGeometry();
  wallGeo.setAttribute("position", new THREE.Float32BufferAttribute(wallPos, 3));
  wallGeo.setAttribute("normal", new THREE.Float32BufferAttribute(wallNorm, 3));
  const wallMat = new THREE.MeshStandardMaterial({
    color: 0xd8dee9,
    roughness: 0.6,
    metalness: 0.1,
    side: THREE.DoubleSide,
  });
  group.add(new THREE.Mesh(wallGeo, wallMat));

  // Centerline guide ribbon
  const centerPts: THREE.Vector3[] = [];
  for (const sec of road.sections) {
    for (const f of sec.frames) {
      centerPts.push(new THREE.Vector3(f.position.x, f.position.y + 0.15, f.position.z));
    }
  }
  if (centerPts.length > 1) {
    const lineGeo = new THREE.BufferGeometry().setFromPoints(centerPts);
    const lineMat = new THREE.LineBasicMaterial({ color: 0x88c0d0, transparent: true, opacity: 0.7 });
    group.add(new THREE.Line(lineGeo, lineMat));
  }

  return group;
}

function buildKartMesh(): { root: THREE.Group; flame: THREE.Mesh } {
  const root = new THREE.Group();
  const bodyGeo = new THREE.BoxGeometry(1.3, 0.55, 2.2);
  const bodyMat = new THREE.MeshStandardMaterial({ color: 0xe63946, roughness: 0.35, metalness: 0.4 });
  const body = new THREE.Mesh(bodyGeo, bodyMat);
  body.position.y = 0.45;
  root.add(body);

  const cabinGeo = new THREE.BoxGeometry(0.85, 0.45, 0.9);
  const cabinMat = new THREE.MeshStandardMaterial({ color: 0xf1faee, roughness: 0.3 });
  const cabin = new THREE.Mesh(cabinGeo, cabinMat);
  cabin.position.set(0, 0.85, -0.1);
  root.add(cabin);

  const wheelGeo = new THREE.CylinderGeometry(0.32, 0.32, 0.24, 14);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x1d1d1f, roughness: 0.9 });
  for (const [wx, wz] of [[-0.72, 0.72], [0.72, 0.72], [-0.72, -0.72], [0.72, -0.72]]) {
    const w = new THREE.Mesh(wheelGeo, wheelMat);
    w.position.set(wx, 0.32, wz);
    root.add(w);
  }

  const flameGeo = new THREE.ConeGeometry(0.28, 1.3, 10);
  flameGeo.rotateX(-Math.PI / 2);
  const flameMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 });
  const flame = new THREE.Mesh(flameGeo, flameMat);
  flame.position.set(0, 0.48, -1.65);
  flame.visible = false;
  root.add(flame);

  return { root, flame };
}

function setStatus(msg: string): void {
  const el = document.getElementById("status");
  if (el) el.textContent = msg;
}

async function main(): Promise<void> {
  const params = new URLSearchParams(window.location.search);
  const verifyMode = params.get("verify") === "1";

  setStatus("Loading replay JSON & kart profiles...");
  const [replayResp, profilesResp] = await Promise.all([
    fetch("/replay-data.json"),
    fetch("/kart-profiles.json"),
  ]);
  if (!replayResp.ok) throw new Error(`Failed to fetch /replay-data.json: ${replayResp.status}`);
  if (!profilesResp.ok) throw new Error(`Failed to fetch /kart-profiles.json: ${profilesResp.status}`);

  const replayBytes = new Uint8Array(await replayResp.arrayBuffer());
  const rawJson = JSON.parse(new TextDecoder("utf-8").decode(replayBytes));
  const aiInput = parseAIInput(replayBytes);
  const profilesJson = await profilesResp.json();
  const profile = profilesJson.profiles[String(aiInput.kartId)];
  if (!profile) throw new Error(`Kart profile ${aiInput.kartId} not found.`);

  setStatus(`Loading track ${aiInput.trackId} from local p3553 archive...`);
  const trackBytes = await fetchTrackBytes(aiInput.trackId);
  const parsed = F.y9(trackBytes);
  const road = extractTrackRoute(parsed, "time-attack", {});

  const dummyGroup = () => ({
    name: "",
    matrixAutoUpdate: false,
    matrixWorldNeedsUpdate: false,
    add() { return undefined; },
  });
  const world = createTrackWorld(
    ReplayTrackWorld as any,
    {
      resourceVersion: "p3553",
      trackId: aiInput.trackId,
      sections: road.sections,
      firstSection: road.firstSection,
      lastSection: road.lastSection,
      roadIssues: [],
      deferredRoadTriangles: [],
      runtimeIssues: [],
      collisionTriangles: road.collisionTriangles,
      start: road.start,
      lapTarget: aiInput.laps,
      railCaptureDistance: 4,
    } as any,
    dummyGroup(),
    undefined,
    undefined,
    undefined,
    {
      makeGroup: dummyGroup,
      p3553ObbQuery: D.Oo,
      legacyObbQuery: D.Oo,
      isRailDescriptor: (d: unknown) => !!F.Ri(d),
      movingDescriptorIssue: F.Fl,
      makeStaticSurface: (tris: any, query: any) =>
        new StaticTrackSurface(tris, query, {
          p3553ObbQuery: D.Oo,
          p3553ObbBounds: D.di0,
          roadDescriptorIssue: F.Vm,
        }),
      makeMovingSurface: () => { throw new Error("moving road unsupported"); },
      makeObstacleSurface: () => { throw new Error("obstacle unsupported"); },
    } as any,
  );

  // Setup Three.js WebGL scene
  const canvas = document.getElementById("viewport") as HTMLCanvasElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x87ceeb);
  scene.fog = new THREE.Fog(0x87ceeb, 180, 950);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x3b4252, 1.0));
  const sun = new THREE.DirectionalLight(0xfff4e0, 1.2);
  sun.position.set(120, 260, 80);
  scene.add(sun);

  scene.add(buildTrackMeshes(road));
  const { root: kartMesh, flame: boostFlame } = buildKartMesh();
  scene.add(kartMesh);

  const camera = new THREE.PerspectiveCamera(65, window.innerWidth / window.innerHeight, 0.5, 1600);
  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Prepare KartSim AL vehicle args matching headless_sim.ts
  const identity = { itemId: profile.itemId, systemKey: profile.systemKey };
  const spec = bundledVehicleSpecCatalog().createVehicleParameters(
    identity,
    aiInput.speed,
    profile.body,
    "国服" as any,
  );
  const tuned = applySpeedTier(spec.spec as any, "国服", aiInput.speed);
  const vehicleArgs = [
    vehiclePhysicsParameters(tuned as any, profile.visual, profile.engineGrade),
    { ...profile.box },
  ];

  let v: any;
  let coord: NormalRaceCoordinator;
  let acc: DrivingInputAccumulator;
  let anim: ReplayKartAnimation;
  let nowMs = 10_000;
  let startAtMs = 10_000;
  let tickCursor = 0;
  let lastLap = 0;
  let lastPhysicsState = 0;
  let finished = false;
  let webRaceMs = 0;
  let maxKmh = 0;
  let wallHits = 0;
  let paused = false;
  let playbackRate = 1;
  let topDown = false;
  const heldKeys = new Set<number>();
  const basisMat = new THREE.Matrix4();

  function routeCommand(effect: any): void {
    const snap = acc.snapshot();
    switch (effect.kind) {
      case "drift-start":
      case "drift-stop":
      case "reverse-down":
      case "reverse-up":
      case "use-item-or-booster":
        v.handleDrivingCommand(effect, snap);
        return;
      case "forward-down":
      case "forward-up":
        v.handleDrivingCommand(effect, snap);
        if (Math.abs(nowMs - startAtMs) <= 100) v.startRaceBooster();
        return;
      case "instant-acceleration":
        if (!v.runtime.raceMotionLocked) v.handleDrivingCommand(effect, snap);
        return;
    }
  }

  function resetReplay(): void {
    v = new D.AL(vehicleArgs[0], vehicleArgs[1], false, aiInput.speed === 4);
    if (!rawJson.race?.dualBoostAuto) v.setDualBoostAuto(false, aiInput.kartId);

    const stage: any = {
      host: { getPhysics: () => v, getTrack: () => world, currentPlayerSlot: 0, session: { ghosts: [] } },
      traceGround: (origin: any, direction: any) => {
        const hit = world.rayQuery(origin, direction, false);
        return hit ? { ...hit.point } : undefined;
      },
      snapStartToGround: (point: any) => snapStartToGround(stage, point),
      seedGhostStart() {},
    };
    placeAtStart(stage, { slotOffset: () => 0 });
    v.setRaceMotionLocked(true);
    coord = new NormalRaceCoordinator("solo", world, v, () => {}, {
      isSoloMode: () => true,
      isMultiplayerMode: () => false,
    });
    acc = new DrivingInputAccumulator();
    anim = new ReplayKartAnimation(profile.clipMs);
    nowMs = 10_000;
    const preStartTicks = 30;
    startAtMs = nowMs + preStartTicks * 16;
    for (let i = 0; i < preStartTicks; i++) {
      nowMs += 16;
      coord.run(nowMs, acc.snapshot());
    }
    v.setRaceMotionLocked(false);
    v.synchronizeClock(nowMs);
    lastLap = world.getRouteState(v).lap;
    lastPhysicsState = 0;
    tickCursor = 0;
    finished = false;
    webRaceMs = 0;
    maxKmh = 0;
    wallHits = 0;
    heldKeys.clear();
  }

  function stepOneTick(): boolean {
    if (finished || tickCursor >= aiInput.ticks.length) return false;
    const edges: DrivingInputEvent[] = aiInput.ticks[tickCursor]!;
    tickCursor++;
    nowMs += 16;
    for (const e of edges) {
      if (e.down) heldKeys.add(e.action);
      else heldKeys.delete(e.action);
    }
    if (edges.length > 0) {
      acc.dispatch(edges, routeCommand);
    }
    coord.run(nowMs, acc.snapshot());
    v.updateModeInventory();

    const animIn = v.consumeKartAnimationInput();
    if (animIn) {
      const charging =
        (profile.visual.isTransformAutoCharge && animIn.displaySpeedKmh > profile.visual.autoChargeLowSpeed) ||
        (animIn.physicsState > 2 && animIn.physicsState < 12);
      v.setAnimationSlot(
        anim.update(nowMs, charging, profile.visual.transformTime, animIn.dualMode, animIn.physicsState),
      );
    }
    if (v.runtime.physicsState !== lastPhysicsState) {
      lastPhysicsState = v.runtime.physicsState;
      if (lastPhysicsState === 10 && v.runtime.dualBoosterMode === 3) {
        v.setAnimationSlot(anim.enterDualUse());
      }
    }
    if (v.runtime.collisionMotionHit) wallHits++;
    const kmh = v.displaySpeedKmh();
    if (kmh > maxKmh) maxKmh = kmh;

    const route = world.getRouteState(v);
    if (route.lap !== lastLap) {
      lastLap = route.lap;
      if (route.lap > aiInput.laps) {
        finished = true;
        webRaceMs = nowMs - startAtMs;
      }
    }
    if (!finished) webRaceMs = nowMs - startAtMs;
    return !finished && tickCursor < aiInput.ticks.length;
  }

  function syncSceneAndHud(): void {
    const pos = v.body.position;
    const right = v.body.right;
    const up = v.body.up;
    const fwd = v.body.forward;

    kartMesh.position.set(pos.x, pos.y, pos.z);
    basisMat.makeBasis(
      new THREE.Vector3(right.x, right.y, right.z),
      new THREE.Vector3(up.x, up.y, up.z),
      new THREE.Vector3(fwd.x, fwd.y, fwd.z),
    );
    kartMesh.quaternion.setFromRotationMatrix(basisMat);
    boostFlame.visible = (v.state.boostTime ?? 0) > 0;

    if (topDown) {
      camera.position.set(pos.x, pos.y + 55, pos.z + 18);
      camera.lookAt(pos.x, pos.y, pos.z);
    } else {
      camera.position.set(pos.x - fwd.x * 7.5, pos.y + 3.6, pos.z - fwd.z * 7.5);
      camera.lookAt(pos.x + fwd.x * 12, pos.y + 1.1, pos.z + fwd.z * 12);
    }

    const kmh = v.displaySpeedKmh();
    const maxGauge = Math.max(v.tuning.driftMaxGauge, 1);
    const gaugePct = Math.min(100, (100 * (v.runtime.committedGauge + (v.runtime.pendingGauge ?? 0))) / maxGauge);
    const route = world.getRouteState(v);
    const headlessMs = Number(rawJson.race?.raceMs ?? 0);

    const setTxt = (id: string, txt: string) => {
      const el = document.getElementById(id);
      if (el) el.textContent = txt;
    };
    setTxt("hud-speed", `${kmh.toFixed(0)} km/h`);
    setTxt("hud-time", `${(webRaceMs / 1000).toFixed(3)} s`);
    setTxt("hud-headless", `${(headlessMs / 1000).toFixed(3)} s`);
    setTxt("hud-lap", `Lap ${Math.min(route.lap, aiInput.laps)} / ${aiInput.laps}`);
    setTxt("hud-tick", `Tick ${tickCursor} / ${aiInput.ticks.length}`);
    setTxt("hud-nitro", `Nitro x${v.state.nitro ?? 0}`);
    const bar = document.getElementById("hud-gauge-fill");
    if (bar) bar.style.width = `${gaugePct.toFixed(1)}%`;

    for (const [id, code] of [
      ["key-up", DrivingAction.Forward],
      ["key-down", DrivingAction.Reverse],
      ["key-left", DrivingAction.SteerLeft],
      ["key-right", DrivingAction.SteerRight],
      ["key-drift", DrivingAction.Drift],
      ["key-boost", DrivingAction.UseItemOrBooster],
    ] as const) {
      const el = document.getElementById(id);
      if (el) el.classList.toggle("active", heldKeys.has(code));
    }

    renderer.render(scene, camera);
  }

  // Wire UI buttons
  document.getElementById("btn-pause")?.addEventListener("click", () => {
    paused = !paused;
  });
  document.getElementById("btn-restart")?.addEventListener("click", () => {
    resetReplay();
    paused = false;
  });
  document.getElementById("btn-speed")?.addEventListener("click", (ev) => {
    playbackRate = playbackRate === 1 ? 2 : playbackRate === 2 ? 4 : 1;
    (ev.target as HTMLElement).textContent = `${playbackRate}x`;
  });
  document.getElementById("btn-cam")?.addEventListener("click", () => {
    topDown = !topDown;
  });

  resetReplay();
  syncSceneAndHud();

  const headlessRaceMs = Number(rawJson.race?.raceMs ?? 0);
  const headlessFinished = rawJson.race?.state === "finished";
  const headlessFinalPos: number[] | undefined = rawJson.meta?.final_pos;

  if (verifyMode) {
    setStatus(`Verifying ${aiInput.ticks.length} ticks in WebGL renderer...`);
    // Run replay quickly in browser engine, rendering mid-race frame for visual snapshot
    const midTick = Math.floor(aiInput.ticks.length * 0.45);
    while (stepOneTick()) {
      if (tickCursor === midTick) syncSceneAndHud();
    }
    syncSceneAndHud();
    const webPos = [v.body.position.x, v.body.position.y, v.body.position.z];
    let posDiffM: number | null = null;
    if (Array.isArray(headlessFinalPos) && headlessFinalPos.length === 3) {
      posDiffM = Math.hypot(
        webPos[0] - headlessFinalPos[0]!,
        webPos[1] - headlessFinalPos[1]!,
        webPos[2] - headlessFinalPos[2]!,
      );
    }
    const diffMs = Math.abs(webRaceMs - headlessRaceMs);
    const result = {
      trackId: aiInput.trackId,
      kartId: aiInput.kartId,
      laps: aiInput.laps,
      ticksTotal: aiInput.ticks.length,
      ticksReplayed: tickCursor,
      finished,
      headlessFinished,
      webRaceMs,
      headlessRaceMs,
      diffMs,
      webFinalPos: webPos,
      headlessFinalPos: headlessFinalPos ?? null,
      posDiffM,
      maxKmh,
      wallHits,
      routeProgressM: world.getRouteState(v).distance,
    };
    (window as any).__REPLAY_RESULT__ = result;
    setStatus(
      `VERIFIED | Web=${(webRaceMs / 1000).toFixed(3)}s vs Headless=${(headlessRaceMs / 1000).toFixed(3)}s (diff=${diffMs}ms)`,
    );
    return;
  }

  setStatus(`Playing ${aiInput.trackId} (${aiInput.ticks.length} ticks @ 62.5 Hz)`);
  let lastFrame = performance.now();
  let accumMs = 0;

  function animate(now: number): void {
    const dt = Math.min(100, now - lastFrame);
    lastFrame = now;
    if (!paused) {
      accumMs += dt * playbackRate;
      while (accumMs >= 16) {
        accumMs -= 16;
        if (!stepOneTick()) {
          setStatus(
            `Replay finished | Web=${(webRaceMs / 1000).toFixed(3)}s | Headless=${(headlessRaceMs / 1000).toFixed(3)}s | diff=${Math.abs(webRaceMs - headlessRaceMs)}ms`,
          );
          break;
        }
      }
    }
    syncSceneAndHud();
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

main().catch((err) => {
  console.error(err);
  setStatus(`Error: ${err instanceof Error ? err.message : String(err)}`);
  (window as any).__REPLAY_ERROR__ = String(err);
});
