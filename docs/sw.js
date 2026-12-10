// Rutzstock service worker — makes the site installable (Chrome "Install app").
// Network-first for everything; results.json is NEVER cached, so the daily
// 9:50 scan data is always fresh. The app shell is cached only as an
// offline fallback after a successful network fetch.
var CACHE = "rutzstock-v1";
var SHELL = ["./", "./index.html", "./backtest.html", "./manifest.json",
             "./icon-192.png", "./icon-512.png"];

self.addEventListener("install", function (e) {
  e.waitUntil(caches.open(CACHE).then(function (c) { return c.addAll(SHELL); })
    .then(function () { return self.skipWaiting(); }));
});

self.addEventListener("activate", function (e) {
  e.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", function (e) {
  if (e.request.method !== "GET") return;
  var url = new URL(e.request.url);
  if (url.pathname.endsWith("results.json")) {
    // Scan data: always network, never cache.
    e.respondWith(fetch(e.request));
    return;
  }
  e.respondWith(
    fetch(e.request).then(function (res) {
      var copy = res.clone();
      caches.open(CACHE).then(function (c) { c.put(e.request, copy); });
      return res;
    }).catch(function () { return caches.match(e.request); })
  );
});
