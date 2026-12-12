"use strict";
// Service worker: caches only the page shell (HTML, CSS, JS, icons) so the installed app opens
// fast. Predictions, uploads, explanations, and the camera stream always go to the network and
// are never cached (privacy notice: nothing is stored).
const CACHE = "aumambafer-shell-v2";  // bump when the shell changes so old caches are dropped
const SHELL = ["/", "/static/style.css", "/static/app.js", "/manifest.webmanifest",
  "/static/assets/cihci.png", "/static/assets/ntust.png", "/static/assets/icon-192.png", "/static/assets/icon-512.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  const shell = e.request.method === "GET" && url.origin === location.origin &&
    (url.pathname === "/" || url.pathname === "/manifest.webmanifest" || url.pathname.startsWith("/static/"));
  if (!shell) return; // API, uploads, health, WebSocket: straight to the network
  // network first so page updates arrive at once; the cached shell is the offline fallback
  e.respondWith(fetch(e.request).then((r) => {
    if (r.ok) { const copy = r.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); }
    return r;
  }).catch(() => caches.match(e.request, { ignoreSearch: true })));
});
