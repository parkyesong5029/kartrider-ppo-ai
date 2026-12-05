// Bundle headless Node.js TypeScript entry points with esbuild from KartSim client.
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "../..");
const clientRoot = path.resolve(repoRoot, "third_party/KartSim/client");
const esbuildEntry = pathToFileURL(
  path.join(clientRoot, "node_modules/esbuild/lib/main.js"),
).href;
const { build } = await import(esbuildEntry);

const rawPlugin = {
  name: "vite-raw",
  setup(b) {
    b.onResolve({ filter: /\?(raw|url)$/ }, (args) => ({
      path: path.resolve(args.resolveDir || ".", args.path.replace(/\?(raw|url)$/, "")),
      namespace: "vite-raw",
    }));
    b.onLoad({ filter: /.*/, namespace: "vite-raw" }, (args) => ({
      contents: `export default ${JSON.stringify(readFileSync(args.path, "utf8"))};`,
      loader: "js",
    }));
  },
};

const targets = [
  ["extract_kart_profile.ts", "dist/extract_kart_profile.mjs"],
  ["worker.ts", "dist/worker.mjs"],
];

for (const [src, out] of targets) {
  const entry = path.join(here, src);
  const outfile = path.join(here, out);
  await build({
    entryPoints: [entry],
    bundle: true,
    platform: "node",
    format: "esm",
    target: "node22",
    outfile,
    nodePaths: [path.join(clientRoot, "node_modules")],
    loader: { ".csv": "text", ".txt": "text", ".kml": "text", ".xml": "text" },
    plugins: [rawPlugin],
    logLevel: "error",
  });
  console.log(`Built ${path.relative(repoRoot, outfile)}`);
}
