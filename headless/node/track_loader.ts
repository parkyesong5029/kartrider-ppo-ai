// Load a KartSim track directly from local p3553 mirror archives (Rho / Rho5)
// without DOM, WebGL, or audio dependencies.
import { closeSync, fstatSync, openSync, readFileSync, readSync } from "node:fs";
import path from "node:path";
import { inflateSync } from "node:zlib";

import * as formats from "../../third_party/KartSim/client/src/generated/formats.js";
import * as driving from "../../third_party/KartSim/client/src/generated/driving.js";
import { RhoReader } from "../../third_party/KartSim/client/src/codecs/rho";
import { Rho5Reader } from "../../third_party/KartSim/client/src/codecs/rho5";
import { extractTrackRoute } from "../../third_party/KartSim/client/src/resources/track-model-admission";
import { createTrackWorld } from "../../third_party/KartSim/client/src/world/create-track-world";
import { installWorldOverrides } from "../../third_party/KartSim/client/src/world/install";
import { StaticTrackSurface } from "../../third_party/KartSim/client/src/world/static-track-surface";
import { WallRayGrid } from "./ray_grid";

const F: any = formats;
const D: any = driving;

class HeadlessTrackWorld {}
installWorldOverrides(HeadlessTrackWorld as any);

export interface SafeSpawnPoint {
  section: number;
  position: { x: number; y: number; z: number };
  forward: { x: number; y: number; z: number };
  up: { x: number; y: number; z: number };
}

export interface LoadedTrack {
  trackId: string;
  laps: number;
  world: any;
  road: any;
  rayGrid: WallRayGrid;
  lapLength: number;
  numSections: number;
  sectionCumDist: Float64Array;
  safeSpawnsBySection: SafeSpawnPoint[][];
  allSafeSpawns: SafeSpawnPoint[];
}

let cachedIndex: any = null;

function loadArchiveIndex(mirrorDir: string): any {
  if (cachedIndex) return cachedIndex;
  const raw = inflateSync(readFileSync(path.join(mirrorDir, "__p3553/archive-index"))).toString(
    "utf8",
  );
  cachedIndex = JSON.parse(raw);
  return cachedIndex;
}

async function readTrackFileBytes(
  mirrorDir: string,
  trackId: string,
  fileName = "track.1s",
): Promise<Uint8Array> {
  const index = loadArchiveIndex(mirrorDir);
  const reverse = /_rvs$/i.test(trackId);
  const sourceTrackId = reverse ? trackId.replace(/_rvs$/i, "") : trackId;
  const targetFile = reverse && fileName === "track.1s" ? "track_rvs.1s" : fileName;

  const rhoEntry = (index.rho as any[]).find(
    (r) => r.name.toLowerCase() === `track_${sourceTrackId}.rho`.toLowerCase(),
  );
  if (rhoEntry) {
    const buf = readFileSync(path.join(mirrorDir, "p3553", rhoEntry.name));
    const source = {
      name: rhoEntry.name,
      size: buf.length,
      arrayBuffer: async () =>
        buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer,
      slice: (start = 0, end = buf.length) => ({
        arrayBuffer: async () => {
          const s = buf.subarray(start, end);
          return s.buffer.slice(s.byteOffset, s.byteOffset + s.byteLength) as ArrayBuffer;
        },
      }),
    };
    return new Uint8Array(await new RhoReader(source as any, rhoEntry).read(targetFile));
  }

  const trackPath = `track_/${sourceTrackId}/${targetFile}`;
  const rho5Entry = (index.rho5 ?? []).find((pack: any) =>
    pack.files.some((f: any) => f.path.toLowerCase() === trackPath.toLowerCase()),
  );
  if (!rho5Entry) {
    throw new Error(`Track '${trackId}' not found in mirror p3553 archives.`);
  }
  const makePartSource = (partName: string) => {
    const full = path.join(mirrorDir, "p3553", partName);
    const fd = openSync(full, "r");
    const size = fstatSync(fd).size;
    closeSync(fd);
    const read = (start: number, end: number): ArrayBuffer => {
      const handle = openSync(full, "r");
      try {
        const bytes = new Uint8Array(end - start);
        readSync(handle, bytes, 0, bytes.length, start);
        return bytes.buffer;
      } finally {
        closeSync(handle);
      }
    };
    return {
      name: partName,
      size,
      arrayBuffer: async () => read(0, size),
      slice: (start = 0, end = size) => ({
        arrayBuffer: async () => read(start, end),
      }),
    };
  };
  const parts = [...rho5Entry.parts]
    .sort((a: any, b: any) => a.id - b.id)
    .map((p: any) => makePartSource(p.name));
  return new Uint8Array(await new Rho5Reader(rho5Entry, parts as any).read(trackPath));
}

function computeLapLengthAndCumDist(sections: readonly any[], firstSection: number): {
  lapLength: number;
  sectionCumDist: Float64Array;
} {
  const n = sections.length;
  const cumDist = new Float64Array(n).fill(-1);
  // BFS / shortest forward distance from firstSection along outgoing edges
  const queue: number[] = [firstSection];
  cumDist[firstSection] = 0;
  let lapLength = 0;

  while (queue.length > 0) {
    const idx = queue.shift()!;
    const sec = sections[idx]!;
    const endDist = cumDist[idx]! + sec.length;
    for (const edge of sec.outgoing ?? []) {
      if (edge.gate?.final || edge.section === firstSection) {
        if (lapLength === 0 || endDist < lapLength) {
          lapLength = endDist;
        }
        continue;
      }
      if (cumDist[edge.section]! < 0 || endDist < cumDist[edge.section]!) {
        cumDist[edge.section] = endDist;
        queue.push(edge.section);
      }
    }
  }
  if (lapLength <= 0) {
    lapLength = sections.reduce((acc, s) => acc + (s.length || 0), 0);
  }
  for (let i = 0; i < n; i++) {
    if (cumDist[i]! < 0) cumDist[i] = 0;
  }
  return { lapLength, sectionCumDist: cumDist };
}

export async function loadHeadlessTrack(
  mirrorDir: string,
  trackId: string,
  laps = 2,
): Promise<LoadedTrack> {
  const trackBytes = await readTrackFileBytes(mirrorDir, trackId, "track.1s");
  const parsed: any = F.y9(trackBytes);
  const road: any = extractTrackRoute(parsed, "time-attack", {});

  // Filter out non-blocking visual dummy issues while validating static surface readiness
  const dummyGroup = () => ({
    name: "",
    matrixAutoUpdate: false,
    matrixWorldNeedsUpdate: false,
    add() {
      return undefined;
    },
  });

  const world = createTrackWorld(
    HeadlessTrackWorld as any,
    {
      resourceVersion: "p3553",
      trackId,
      sections: road.sections,
      firstSection: road.firstSection,
      lastSection: road.lastSection,
      roadIssues: [],
      deferredRoadTriangles: [],
      runtimeIssues: [],
      collisionTriangles: road.collisionTriangles,
      start: road.start,
      lapTarget: laps,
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
      isRailDescriptor: (descriptor: unknown) => !!F.Ri(descriptor),
      movingDescriptorIssue: F.Fl,
      makeStaticSurface: (triangles: any, query: any) =>
        new StaticTrackSurface(triangles, query, {
          p3553ObbQuery: D.Oo,
          p3553ObbBounds: D.di0,
          roadDescriptorIssue: F.Vm,
        }),
      makeMovingSurface: () => {
        throw new Error("Moving road surfaces are not enabled in headless mode.");
      },
      makeObstacleSurface: () => {
        throw new Error("Dynamic obstacle surfaces are not enabled in headless mode.");
      },
    } as any,
  );

  const rayGrid = new WallRayGrid(world.surface);
  const { lapLength, sectionCumDist } = computeLapLengthAndCumDist(
    road.sections,
    road.firstSection,
  );

  // Precompute guaranteed grounded, non-reset spawn points for every section
  // (avoids chasm/crack centerlines like ice_I01 sec[21]).
  const safeSpawnsBySection: SafeSpawnPoint[][] = [];
  const allSafeSpawns: SafeSpawnPoint[] = [];
  const lateralOffsets = [0, -4, 4, -8, 8, -12, 12];
  for (let secIdx = 0; secIdx < road.sections.length; secIdx++) {
    const sec = road.sections[secIdx]!;
    const list: SafeSpawnPoint[] = [];
    for (let fIdx = 0; fIdx < sec.frames.length; fIdx++) {
      const fr = sec.frames[fIdx]!;
      const fLen = Math.hypot(fr.forward.x, fr.forward.z) || 1;
      const rx = -fr.forward.z / fLen;
      const rz = fr.forward.x / fLen;
      for (const lat of lateralOffsets) {
        const px = fr.position.x + rx * lat;
        const pz = fr.position.z + rz * lat;
        const py = fr.position.y;
        const hit = world.rayQuery({ x: px, y: py + 6, z: pz }, { x: 0, y: -25, z: 0 }, false);
        if (!hit) continue;
        const surf = hit.roadDescriptor?.road?.attributes?.find((a: any) => a.name === "surface")?.value;
        if (surf === "리셋" || surf === "reset") continue;
        // Also ensure solid non-reset road 4m ahead so the spawn isn't right on a cliff lip
        const aheadHit = world.rayQuery(
          { x: px + (fr.forward.x / fLen) * 4, y: hit.point.y + 4, z: pz + (fr.forward.z / fLen) * 4 },
          { x: 0, y: -12, z: 0 },
          false,
        );
        if (!aheadHit) continue;
        const aheadSurf = aheadHit.roadDescriptor?.road?.attributes?.find((a: any) => a.name === "surface")?.value;
        if (aheadSurf === "리셋" || aheadSurf === "reset") continue;
        const sp: SafeSpawnPoint = {
          section: secIdx,
          position: { x: hit.point.x, y: hit.point.y + 0.15, z: hit.point.z },
          forward: fr.forward,
          up: fr.up,
        };
        list.push(sp);
        allSafeSpawns.push(sp);
        break;
      }
    }
    safeSpawnsBySection.push(list);
  }

  return {
    trackId,
    laps,
    world,
    road,
    rayGrid,
    lapLength,
    numSections: road.sections.length,
    sectionCumDist,
    safeSpawnsBySection,
    allSafeSpawns,
  };
}
