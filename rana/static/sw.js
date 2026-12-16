const CACHE_NAME = "rana-shell-v4";
const APP_SHELL = [
  "/",
  "/manifest.webmanifest",
  "/static/styles.css",
  "/static/queue.js",
  "/static/autocrop.js",
  "/static/vendor/scanic.js",
  "/static/app.js",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL)).then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key)))
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // Never cache API calls; let offline errors propagate to the capture queue.
  if (url.pathname.startsWith("/api/")) {
    return;
  }

async function fetchWithTimeout(request, timeoutMs = 3500) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(request, { signal: controller.signal });
  } finally {
    clearTimeout(timerId);
  }
}

  // Navigation requests: network-first with lie-fi timeout, falling back to cached app shell "/".
  if (request.mode === "navigate") {
    event.respondWith(
      fetchWithTimeout(request, 3500)
        .then(async (response) => {
          if (response.ok) {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put("/", copy));
            return response;
          }
          if (response.status >= 500) {
            const cached = await caches.match("/");
            if (cached) return cached;
          }
          return response;
        })
        .catch(() => caches.match("/").then((cached) => cached || Response.error()))
    );
    return;
  }

  // Static assets (JS/CSS/HTML/icons): network-first with lie-fi timeout, falling back to cache.
  event.respondWith(
    fetchWithTimeout(request, 3500)
      .then(async (response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
          return response;
        }
        if (response.status >= 500) {
          const cached = await caches.match(request);
          if (cached) return cached;
        }
        return response;
      })
      .catch(() => caches.match(request).then((cached) => cached || Response.error()))
  );
});
