// Extract stock kart profiles (BodyParam, model bounds, animation clip lengths)
// directly from local KartSim p3553 mirror resources without browser/WebGL.
import { closeSync, mkdirSync, openSync, readFileSync, readSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { inflateSync } from "node:zlib";

// Minimal stub so library.js module-level feature check does not touch a real DOM.
(globalThis as any).document ??= {
  createElement: () => ({ relList: { supports: () => true } }),
};

const { Sw, el, v90, xa } = (await import(
  "../../third_party/KartSim/client/src/generated/library.js"
)) as any;
const { t3, J5, yw, L6 } = (await import(
  "../../third_party/KartSim/client/src/generated/formats.js"
)) as any;
const { cv } = (await import(
  "../../third_party/KartSim/client/src/generated/vehicle.js"
)) as any;
const { ModelBinaryCursor } = await import(
  "../../third_party/KartSim/client/src/resources/model-binary-cursor"
);
const { ModelObjectReader } = await import(
  "../../third_party/KartSim/client/src/resources/model-object-reader"
);
const { createModelRecordDecoders } = await import(
  "../../third_party/KartSim/client/src/resources/model-record-decoders"
);
const { bundledVehicleSpecCatalog } = await import(
  "../../third_party/KartSim/client/src/physics/bundled"
);

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../../..");
const mirror = path.join(repoRoot, "third_party/KartSim/mirror");

const requestedIds = new Set(
  (process.argv.slice(2).length > 0 ? process.argv.slice(2) : ["0", "1587"]).map((v) =>
    Number(v),
  ),
);

const index = JSON.parse(
  inflateSync(readFileSync(path.join(mirror, "__p3553/archive-index"))).toString("utf8"),
  (_key, value) => (value?.$u8 ? Uint8Array.from(Buffer.from(value.$u8, "base64")) : value),
);
const manifest = JSON.parse(readFileSync(path.join(mirror, "__p3553/resources"), "utf8"));

function source(name: string, size: number) {
  const fullPath = path.join(mirror, "p3553", name);
  const read = (start: number, end: number) => {
    const bytes = new Uint8Array(end - start);
    const fd = openSync(fullPath, "r");
    try {
      for (let cursor = 0; cursor < bytes.length; ) {
        const count = readSync(fd, bytes, cursor, bytes.length - cursor, start + cursor);
        if (!count) throw new Error(`${name}: incomplete read`);
        cursor += count;
      }
    } finally {
      closeSync(fd);
    }
    return bytes.buffer;
  };
  return {
    name,
    size,
    arrayBuffer: async () => read(0, size),
    slice: (start = 0, end = size) => ({
      arrayBuffer: async () => read(start, end),
    }),
  };
}

const library = await Sw.load(
  manifest.files.map((file: any) => source(file.name, file.size)),
  undefined,
  index,
);
if (library.errors.length) throw new Error(library.errors.join("\n"));

const definitions = (await library.itemTableGarageDefinitions()).filter(
  (item: any) =>
    item.kind === "kart" &&
    ((item.itemId > 0 && requestedIds.has(item.itemId)) ||
      (requestedIds.has(0) && item.systemKey === "practiceKart")),
);

const catalog = bundledVehicleSpecCatalog();
const profiles: Record<string, any> = {};
const clipCache = new Map<string, number>();

async function clipLength(asset: any): Promise<number> {
  const cached = clipCache.get(asset.virtualPath);
  if (cached !== undefined) return cached;
  const cursor = new ModelBinaryCursor(await asset.bytes());
  const sequence: any = new ModelObjectReader(createModelRecordDecoders(L6)).readObject(cursor)
    .value;
  let maximum = 0;
  for (const channel of sequence.channels) {
    const prs = channel.prs.value;
    for (const [key, offset] of [
      ["position", 0],
      ["rotation", 2],
      ["scale", 4],
    ] as const) {
      if (prs[key]) maximum = Math.max(maximum, prs.firstLastCache[offset + 1]);
    }
    const visibility = channel.visibility.value.visibility.value;
    if (visibility.kind === "fixed" && visibility.records.length > 1) {
      const last = visibility.records.at(-1);
      maximum = Math.max(
        maximum,
        new DataView(last.buffer, last.byteOffset, last.byteLength).getUint32(0, true),
      );
    }
  }
  clipCache.set(asset.virtualPath, maximum);
  return maximum;
}

for (const item of definitions) {
  const id = String(item.itemId);
  const modelPath = `kart_/${item.internalId}/model.1s`;
  const resources = await t3(library, modelPath, item.systemKey);
  const spec = catalog.createVehicleParameters(item, 7, resources.parameter.value);
  const model = resources.find(["model.1s"]);
  if (!model) throw new Error(`${modelPath}: model.1s missing`);
  const bounds = J5(xa(await model.bytes())).rootBounds;
  const visual = cv(resources.parameter.value);
  const clipMs: Record<string, number> = {};
  const animations = yw(resources, library);
  for (let state = 0; state < animations.length; state++) {
    if (animations[state]) clipMs[state] = await clipLength(animations[state]);
  }
  profiles[id] = {
    itemId: item.itemId,
    internalId: item.internalId,
    systemKey: item.systemKey,
    engineGrade: item.engineGrade,
    modelPath,
    parameterPath: resources.parameter.entry.virtualPath,
    body: Object.fromEntries(
      resources.parameter.value.body.attributes.map((attr: any) => [attr.name, attr.value]),
    ),
    visual: {
      autoChargeLowSpeed: visual.autoChargeLowSpeed,
      driftGaugeReset: visual.driftGaugeReset,
      wheelPosition: visual.wheelPosition,
      transformTime: visual.transformTime,
      isTransformAutoCharge: visual.isTransformAutoCharge,
    },
    box: v90(el(bounds, spec.spec.footprintExtent0, spec.spec.footprintExtent1), {
      scaleX: 1,
      scaleY: 1,
      height: 1,
    }),
    clipMs,
  };
  console.log(`Extracted kart ${id} (${item.internalId}, engineGrade=${item.engineGrade})`);
}

const outDir = path.join(repoRoot, "headless/assets");
mkdirSync(outDir, { recursive: true });
const outPath = path.join(outDir, "kart_profiles.json");
writeFileSync(outPath, JSON.stringify({ version: 1, revision: manifest.revision, profiles }, null, 2));
console.log(`Saved ${Object.keys(profiles).length} kart profiles -> ${outPath}`);
