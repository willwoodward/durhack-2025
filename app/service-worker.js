// Bump when any external URL below changes.
const CACHE = "clap-collider-v1";

const TASKS_VISION = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0";
const SAMPLES = "https://raw.githubusercontent.com/tidalcycles/Dirt-Samples/master";

const ASSETS = [
  "./",
  "index.html",
  "styles.css",
  "main.js",
  "pose.js",
  "gestures.js",
  "music.js",
  "assets/favicon.png",
  "assets/monitor.png",
  "https://unpkg.com/@strudel/web@1.0.3/dist/index.js",
  `${TASKS_VISION}/vision_bundle.mjs`,
  `${TASKS_VISION}/wasm/vision_wasm_internal.js`,
  `${TASKS_VISION}/wasm/vision_wasm_internal.wasm`,
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
  "https://raw.githubusercontent.com/tidalcycles/dirt-samples/main/strudel.json",
  `${SAMPLES}/bd/BT0A0A7.wav`,
  `${SAMPLES}/sd/rytm-00-hard.wav`,
  `${SAMPLES}/hh/000_hh3closedhh.wav`,
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Own files network-first so deploys show up; external files are pinned, so cache-first.
self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  const local = new URL(event.request.url).origin === location.origin;
  event.respondWith(local ? networkFirst(event.request) : cacheFirst(event.request));
});

async function networkFirst(request) {
  const cache = await caches.open(CACHE);
  try {
    const response = await fetch(request);
    if (response.ok) cache.put(request, response.clone());
    return response;
  } catch {
    return (await cache.match(request, { ignoreSearch: true })) ?? Response.error();
  }
}

async function cacheFirst(request) {
  const cached = await caches.match(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response.ok) (await caches.open(CACHE)).put(request, response.clone());
  return response;
}
