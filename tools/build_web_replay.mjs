// Bundle the browser 3D WebGL replay app using KartSim's client modules and Three.js.
import { mkdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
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

const outDir = path.join(here, "web_replay_dist");
mkdirSync(outDir, { recursive: true });
const outfile = path.join(outDir, "replay_app.js");

await build({
  entryPoints: [path.join(here, "web_replay_app.ts")],
  bundle: true,
  platform: "browser",
  format: "esm",
  target: "es2022",
  outfile,
  nodePaths: [path.join(clientRoot, "node_modules")],
  loader: { ".csv": "text", ".txt": "text", ".kml": "text", ".xml": "text" },
  plugins: [rawPlugin],
  logLevel: "error",
});
console.log(`Built browser replay app -> ${path.relative(repoRoot, outfile)}`);
