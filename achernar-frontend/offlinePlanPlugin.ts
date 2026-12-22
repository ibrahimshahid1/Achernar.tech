import { createHash } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import type { Plugin } from "vite";

// Build the precache from the emitted dependency graph so the app shell,
// Settings and Tonight always come from the same build, including lazy imports.
export function offlinePlan(): Plugin {
  let publicDir: string;
  return {
    name: "achernar-offline-plan",
    apply: "build",
    enforce: "post",
    configResolved(config) {
      publicDir = config.publicDir;
    },
    generateBundle(_, bundle) {
      const files = new Set<string>();
      function visit(file: string) {
        if (files.has(file)) return;
        const item = bundle[file];
        if (!item) return;
        files.add(file);
        if (item.type === "chunk") {
          item.imports.forEach(visit);
          item.viteMetadata?.importedCss.forEach(visit);
          item.viteMetadata?.importedAssets.forEach(visit);
        }
      }
      const chunks = Object.values(bundle).filter((item) => item.type === "chunk");
      for (const entry of chunks.filter((item) => item.isEntry)) visit(entry.fileName);
      for (const source of [
        "/features/plan/PlanPage.tsx",
        "/shell/SettingsPage.tsx",
        "/components/instrument/NumericKeypad.tsx",
      ]) {
        const route = chunks.find((item) => item.facadeModuleId?.replaceAll("\\", "/").endsWith(source));
        if (!route) this.error(`Offline Tonight could not find the route chunk for ${source}`);
        visit(route.fileName);
      }
      const index = bundle["index.html"];
      if (!index || index.type !== "asset") this.error("Offline Tonight requires the emitted index.html");

      const publicAssets = ["favicon.svg", "manifest.webmanifest"];
      for (const directory of ["night-cursors", "icons"]) {
        for (const file of readdirSync(`${publicDir}/${directory}`)) {
          if (file.endsWith(".png")) publicAssets.push(`${directory}/${file}`);
        }
      }
      const assets = ["index.html", ...publicAssets, ...files].sort();
      const build = createHash("sha256").update(index.source).update(JSON.stringify(assets));
      for (const file of publicAssets.sort()) build.update(readFileSync(`${publicDir}/${file}`));
      const version = build.digest("hex").slice(0, 20);
      this.emitFile({ type: "asset", fileName: "offline-plan.js", source: workerScript(assets, version) });
    },
  };
}

function workerScript(assets: string[], version: string): string {
  return `
const base = new URL(self.registration.scope);
const shell = new URL("index.html", base).href;
const assets = new Set(${JSON.stringify(assets)}.map((asset) => new URL(asset, base).href));
const offlinePages = new Set(["plan", "plan/", "settings", "settings/"].map((page) => new URL(page, base).pathname));
const prefix = "achernar-offline-plan:" + base.pathname + ":";
const version = prefix + ${JSON.stringify(version)};

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(version).then((cache) =>
    cache.addAll([...assets].map((url) => new Request(url, { cache: "reload" })))
  ));
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith(prefix) && key !== version) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

async function fromCache(url) {
  const cache = await caches.open(version);
  return cache.match(url);
}

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);
  if (request.method !== "GET" || url.origin !== base.origin) return;
  if (request.mode === "navigate" && offlinePages.has(url.pathname)) {
    event.respondWith(fetch(request).catch(async () => (await fromCache(shell)) ?? Response.error()));
  } else if (assets.has(url.href)) {
    event.respondWith(fromCache(url.href).then((response) => response ?? fetch(request)));
  }
});
`;
}
