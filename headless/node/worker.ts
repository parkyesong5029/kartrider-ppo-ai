// High-throughput binary IPC worker hosting N headless KartSim instances on one shared track.
// Protocol (little-endian):
//   Startup -> 24-byte header: "KHS1", int32 numEnvs, int32 obsDim, int32 infoDim, float32 lapLen, int32 numSections
//   Cmd 0x52 ('R'): reset masked envs
//     req: [0x52] + uint32[N] seeds + uint8[N] startModes + int32[N] sectionIds + uint8[N] resetMask + uint16 dtMs
//     res: float32[N * obsDim] + float64[N * infoDim]
//   Cmd 0x53 ('S'): step all N envs
//     req: [0x53] + uint8[N] actionMasks + uint16 dtMs + uint8 repeat
//     res: float32[N * obsDim] + float64[N * infoDim] + uint8[N] doneFlags
//   Cmd 0x51 ('Q'): quit cleanly
import { readSync, writeSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadHeadlessTrack } from "./track_loader";
import {
  HeadlessRaceInstance,
  INFO_DIM,
  loadKartProfile,
  OBS_DIM,
} from "./headless_sim";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../../..");
const mirrorDir = path.join(repoRoot, "third_party/KartSim/mirror");
const profilesPath = path.join(repoRoot, "headless/assets/kart_profiles.json");

const trackId = process.argv[2] ?? "village_R01";
const numEnvs = Math.max(1, Number(process.argv[3] ?? 1));
const laps = Math.max(1, Number(process.argv[4] ?? 2));
const kartId = Number(process.argv[5] ?? 0);
const dualBoost = (process.argv[6] === "auto" ? "auto" : "keys") as "keys" | "auto";
const benchSteps = Number(process.argv[7] ?? 0);

const track = await loadHeadlessTrack(mirrorDir, trackId, laps);
const profile = loadKartProfile(profilesPath, kartId);
const envs = Array.from(
  { length: numEnvs },
  () => new HeadlessRaceInstance(track, profile, dualBoost, 7),
);

const obsBuf = new Float32Array(numEnvs * OBS_DIM);
const infoBuf = new Float64Array(numEnvs * INFO_DIM);
const doneBuf = new Uint8Array(numEnvs);

// Optional built-in pure-V8 speed benchmark mode (benchSteps > 0)
if (benchSteps > 0) {
  for (let i = 0; i < numEnvs; i++) envs[i]!.reset(i + 1, 0, 0, 16);
  const t0 = performance.now();
  let totalSteps = 0;
  for (let s = 0; s < benchSteps; s++) {
    for (let i = 0; i < numEnvs; i++) {
      const e = envs[i]!;
      const mask = 1 | (s % 40 < 10 ? 4 : s % 40 < 20 ? 8 : 0);
      const done = e.step(mask, 16, 1);
      e.writeObservation(obsBuf, i * OBS_DIM, infoBuf, i * INFO_DIM);
      if (done) e.reset(s + i, 0, 0, 16);
      totalSteps++;
    }
  }
  const elapsedSec = (performance.now() - t0) / 1000;
  console.log(
    JSON.stringify({
      trackId,
      numEnvs,
      totalSteps,
      elapsedSec,
      sps: totalSteps / elapsedSec,
    }),
  );
  process.exit(0);
}

function readExact(n: number): Buffer | null {
  const buf = Buffer.allocUnsafe(n);
  let off = 0;
  while (off < n) {
    let got = 0;
    try {
      got = readSync(0, buf, off, n - off, null);
    } catch (err: any) {
      if (err?.code === "EAGAIN") continue;
      if (err?.code === "EOF") return null;
      throw err;
    }
    if (got === 0) return null;
    off += got;
  }
  return buf;
}

function writeAll(bytes: Uint8Array): void {
  let off = 0;
  while (off < bytes.length) {
    try {
      off += writeSync(1, bytes, off, bytes.length - off);
    } catch (err: any) {
      if (err?.code !== "EAGAIN") throw err;
    }
  }
}

// Send 24-byte handshake header
const header = Buffer.alloc(24);
header.write("KHS1", 0, "latin1");
header.writeInt32LE(numEnvs, 4);
header.writeInt32LE(OBS_DIM, 8);
header.writeInt32LE(INFO_DIM, 12);
header.writeFloatLE(track.lapLength, 16);
header.writeInt32LE(track.numSections, 20);
writeAll(header);

const obsBytes = new Uint8Array(obsBuf.buffer, obsBuf.byteOffset, obsBuf.byteLength);
const infoBytes = new Uint8Array(infoBuf.buffer, infoBuf.byteOffset, infoBuf.byteLength);
const resetOutBuf = Buffer.allocUnsafe(obsBytes.length + infoBytes.length);
const stepOutBuf = Buffer.allocUnsafe(obsBytes.length + infoBytes.length + doneBuf.length);

const resetPayloadBytes = numEnvs * (4 + 1 + 4 + 1) + 2;
const stepPayloadBytes = numEnvs + 3;

for (;;) {
  const cmdBuf = readExact(1);
  if (!cmdBuf || cmdBuf[0] === 0x51) break;
  const cmd = cmdBuf[0]!;

  if (cmd === 0x52) {
    const payload = readExact(resetPayloadBytes);
    if (!payload) break;
    const seedsOff = 0;
    const modesOff = numEnvs * 4;
    const secsOff = modesOff + numEnvs;
    const maskOff = secsOff + numEnvs * 4;
    const dtMs = payload.readUInt16LE(maskOff + numEnvs);

    for (let i = 0; i < numEnvs; i++) {
      if (payload[maskOff + i] === 1) {
        const seed = payload.readUInt32LE(seedsOff + i * 4);
        const startMode = payload[modesOff + i]!;
        const sectionId = payload.readInt32LE(secsOff + i * 4);
        envs[i]!.reset(seed, startMode, sectionId, dtMs);
      }
      envs[i]!.writeObservation(obsBuf, i * OBS_DIM, infoBuf, i * INFO_DIM);
    }
    resetOutBuf.set(obsBytes, 0);
    resetOutBuf.set(infoBytes, obsBytes.length);
    writeAll(resetOutBuf);
  } else if (cmd === 0x53) {
    const payload = readExact(stepPayloadBytes);
    if (!payload) break;
    const dtMs = payload.readUInt16LE(numEnvs);
    const repeat = payload[numEnvs + 2]!;

    for (let i = 0; i < numEnvs; i++) {
      const done = envs[i]!.step(payload[i]!, dtMs, repeat);
      envs[i]!.writeObservation(obsBuf, i * OBS_DIM, infoBuf, i * INFO_DIM);
      doneBuf[i] = done ? 1 : 0;
    }
    stepOutBuf.set(obsBytes, 0);
    stepOutBuf.set(infoBytes, obsBytes.length);
    stepOutBuf.set(doneBuf, obsBytes.length + infoBytes.length);
    writeAll(stepOutBuf);
  }
}
