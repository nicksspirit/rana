const CACHE_NAME = "rana-shell-v23";
const APP_SHELL = [
  "/",
  "/manifest.webmanifest",
  "/static/styles.css",
  "/static/queue.js",
  "/static/autocrop.js",
  "/static/orientation.js",
  "/static/vendor/scanic.js",
  "/static/views.js",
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

async function fetchWithTimeout(request, timeoutMs = 3500) {
  const controller = new AbortController();
  const timerId = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(request, { signal: controller.signal });
  } finally {
    clearTimeout(timerId);
  }
}

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET") return;

  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;

  // Never cache API calls; let offline errors propagate to the capture queue.
  if (url.pathname.startsWith("/api/")) {
    return;
  }

  // Navigation falls back to cached app shell "/"; static assets fall back to their own request.
  const cacheKey = request.mode === "navigate" ? "/" : request;
  event.respondWith(
    fetchWithTimeout(request, 3500)
      .then(async (response) => {
        if (response.ok) {
          const copy = response.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(cacheKey, copy));
          return response;
        }
        if (response.status >= 500) {
          const cached = await caches.match(cacheKey);
          if (cached) return cached;
        }
        return response;
      })
      .catch(() => caches.match(cacheKey).then((cached) => cached || Response.error()))
  );
});
