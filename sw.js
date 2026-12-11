var CACHE = 'samtul-v1'; // naikkan ke v2, v3, ... kalau best.onnx atau ort/ diganti
var FILES = [
  './best.onnx',
  './classes.json',
  './ort/ort.min.js',
  './ort/ort-wasm-simd-threaded.wasm',
  './ort/ort-wasm-simd-threaded.mjs'
];

self.addEventListener('install', function (e) {
  e.waitUntil(
    caches.open(CACHE).then(function (c) {
      // classes.json opsional, jangan sampai gagal install kalau tidak ada
      return Promise.all(FILES.map(function (f) { return c.add(f).catch(function () {}); }));
    }).then(function () { return self.skipWaiting(); })
  );
});

self.addEventListener('activate', function (e) {
  e.waitUntil(
    caches.keys().then(function (keys) {
      return Promise.all(keys.filter(function (k) { return k !== CACHE; })
        .map(function (k) { return caches.delete(k); }));
    }).then(function () { return self.clients.claim(); })
  );
});

self.addEventListener('fetch', function (e) {
  var url = new URL(e.request.url);
  if (url.origin !== location.origin) return;
  if (!/best\.onnx|classes\.json|\/ort\//.test(url.pathname)) return;
  e.respondWith(
    caches.match(e.request).then(function (hit) { return hit || fetch(e.request); })
  );
});