// Frontend redesign §9.5. Count emitted files once, using Vite's static import
// graph. Tabs and overlays fetched on demand have their own lifecycles.
import { readFileSync, readdirSync } from "node:fs";
import { resolve } from "node:path";
import { gzipSync } from "node:zlib";

const dist = resolve(process.argv[2] ?? "dist");
const manifest = JSON.parse(readFileSync(resolve(dist, ".vite/manifest.json"), "utf8"));
const overview = Object.keys(manifest).find((key) => manifest[key].name === "OverviewPage");
if (!overview) throw new Error("OverviewPage is missing from the production build");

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

check("Shell + Overview initial JS", scripts(["index.html", overview]), 200_000);
const styles = new Set(readdirSync(dist, { recursive: true }).filter((file) => file.endsWith(".css")));
check("Production CSS", styles, 45_000);
