// Frontend redesign §9.5. Count emitted files once, using Vite's static import
// graph. The desktop Observe budget also includes the default Timeline and
// the Trends plotting path, even if they are separate requests.
import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { gzipSync } from "node:zlib";

const dist = resolve(process.argv[2] ?? "dist");
const manifest = JSON.parse(readFileSync(resolve(dist, ".vite/manifest.json"), "utf8"));
const namedChunk = (name) => Object.keys(manifest).find((key) => manifest[key].name === name);

function requireChunk(name) {
  const key = namedChunk(name);
  if (!key) throw new Error(`${name} is missing from the production build`);
  return key;
}

function scripts(roots) {
  const visited = new Set();
  const files = new Set();
  function visit(key) {
    if (visited.has(key)) return;
    visited.add(key);
    const chunk = manifest[key];
    if (!chunk) throw new Error(`Missing Vite manifest entry ${key}`);
    if (chunk.file.endsWith(".js")) files.add(chunk.file);
    for (const imported of chunk.imports ?? []) visit(imported);
  }
  for (const root of roots) visit(root);
  return files;
}

function check(label, files, limit) {
  if (files.size === 0) throw new Error(`No files found for ${label}`);
  const bytes = [...files].reduce((total, path) => total + gzipSync(readFileSync(resolve(dist, path)), { level: 9 }).length, 0);
  console.log(`${label} · ${bytes.toLocaleString("en-US")} / ${limit.toLocaleString("en-US")} gzip bytes`);
  if (bytes > limit) process.exitCode = 1;
}

const shell = scripts(["index.html"]);
check("Shell + Overview initial JS", scripts(["index.html", requireChunk("OverviewPage")]), 200_000);

const observe = ["ObservePage", "Timeline", "Trends"].map(requireChunk);
// These components are part of the default view. If Vite emits them as
// separate chunks, include those files even if the imports are deferred.
const defaultView = ["CameraTab", "ObserveToolbar", "LiveViewStart", "WakeLockStatus"].map(namedChunk).filter(Boolean);
const observeFiles = scripts([...observe, ...defaultView]);
check("Desktop Observe + Timeline + Trends beyond shell", new Set([...observeFiles].filter((path) => !shell.has(path))), 90_000);
const styles = new Set(readdirSync(dist, { recursive: true }).filter((file) => file.endsWith(".css")));
check("Production CSS", styles, 45_000);
