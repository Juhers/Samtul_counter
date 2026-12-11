var CACHE = 'samtul-v3'; // naikkan lagi kalau best.onnx atau ort/ diganti

var SHELL = ['./', './index.html', './samtul-counter.js', './icon.png'];
var HEAVY = [
  './best.onnx',
  './classes.json',
  './ort/ort.min.js',
  './ort/ort-wasm-simd-threaded.wasm',
  './ort/ort-wasm-simd-threaded.mjs'
];

self.addEventListener('install', function (e) {
  e.waitUntil(
    caches.open(CACHE).then(function (c) {
      return Promise.all(SHELL.concat(HEAVY).map(function (f) {
        return c.add(f).catch(function () {}); // classes.json opsional
      }));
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
  var req = e.request;
  if (req.method !== 'GET') return;
  var url = new URL(req.url);
  if (url.origin !== location.origin) return;

  // File berat: cache dulu, jaringan hanya kalau belum ada
  if (/best\.onnx|classes\.json|\/ort\//.test(url.pathname)) {
    e.respondWith(
      caches.match(req).then(function (hit) {
        return hit || fetch(req).then(function (res) {
          if (res.ok) { var c = res.clone(); caches.open(CACHE).then(function (cc) { cc.put(req, c); }); }
          return res;
        });
      })
    );
    return;
  }

  // Halaman dan skrip: tampilkan dari cache, perbarui diam-diam di latar belakang
  e.respondWith(
    caches.match(req, { ignoreSearch: true }).then(function (hit) {
      var net = fetch(req).then(function (res) {
        if (res.ok) { var c = res.clone(); caches.open(CACHE).then(function (cc) { cc.put(req, c); }); }
        return res;
      }).catch(function () {
        return hit || (req.mode === 'navigate' ? caches.match('./index.html') : undefined);
      });
      return hit || net;
    })
  );
});