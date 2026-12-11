/* Samtul Counter — deteksi kartu (YOLO ONNX) untuk Samtul Scorer.
   Pasang di index.html:  <script src="samtul-counter.js"></script>  (sebelum </body>)
   File yang dibutuhkan di folder yang sama: best.onnx  (opsional: classes.json) */
(function () {
  'use strict';

  var MODEL_URL = './best.onnx';
  var CLASSES_URL = './classes.json';   // opsional: ["10C","10D",...] sesuai urutan model.names
  var IMGSZ = 640, CONF = 0.7, IOU = 0.7;
  var ORT_BASE = './ort/';

  /* Urutan alfabet dataset playing cards standar (52 kelas).
     WAJIB dicek: python -c "from ultralytics import YOLO; print(list(YOLO('best.pt').names.values()))" */
  var CLASSES = (function () {
    var o = [];
    ['10', '2', '3', '4', '5', '6', '7', '8', '9', 'A', 'J', 'K', 'Q'].forEach(function (r) {
      ['C', 'D', 'H', 'S'].forEach(function (s) { o.push(r + s); });
    });
    return o;
  })();

  var RANK = { A: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 10, J: 11, Q: 12, K: 13 };
  var SEQ_COLORS = ['#ff0000', '#ffa500', '#00ffff', '#ff00ff', '#0080ff'];

  var ort = null, session = null, stream = null, busy = false, last = null;
  var $ = function (id) { return document.getElementById(id); };

  /* ---------- LOGIKA KARTU (port dari Python) ---------- */
  function parse(name) { return [name.slice(0, -1), name.slice(-1)]; }

  function calcTotal(names) {
    var t = 0;
    names.forEach(function (n) {
      var r = parse(n)[0];
      if (r === 'J' || r === 'Q' || r === 'K') t += 10;
      else if (r === 'A') t += 15;
      else { var v = parseInt(r, 10); if (!isNaN(v)) t += v; }
    });
    return t;
  }

  function findSequences(cards) {
    var groups = {}, seqs = [];
    cards.forEach(function (c) {
      var p = parse(c.name);
      if (RANK[p[0]] === undefined) return;
      (groups[p[1]] = groups[p[1]] || []).push({ r: RANK[p[0]], name: c.name, box: c.box });
    });
    Object.keys(groups).forEach(function (suit) {
      var g = groups[suit].sort(function (a, b) { return a.r - b.r; });
      var has = function (r) { return g.some(function (x) { return x.r === r; }); };
      var borrowed = has(1) && has(13) && has(12);
      var main = g.filter(function (x) { return !(borrowed && x.r === 1); });
      var i = 0;
      while (i < main.length) {
        var seq = [main[i]], j = i + 1;
        while (j < main.length && main[j].r === main[j - 1].r + 1) { seq.push(main[j]); j++; }
        if (seq.length >= 3) seqs.push(seq);
        i = j > i + 1 ? j : i + 1;
      }
      if (borrowed) {
        var f = function (r) { return g.filter(function (x) { return x.r === r; })[0]; };
        seqs.push([f(12), f(13), f(1)]);
      }
    });
    return seqs;
  }

  function isSorted(seq) {
    var a = seq.map(function (c) { return { x: c.box[0], r: c.r }; })
      .sort(function (p, q) { return p.x - q.x; })
      .map(function (c) { return c.r; });
    var asc = a.slice().sort(function (p, q) { return p - q; });
    var asc1 = a.every(function (v, i) { return v === asc[i]; });
    var desc1 = a.every(function (v, i) { return v === asc[asc.length - 1 - i]; });
    return asc1 || desc1;
  }

  /* ---------- ONNX ---------- */
  function loadScript(src) {
    return new Promise(function (res, rej) {
      var s = document.createElement('script');
      s.src = src; s.onload = res; s.onerror = function () { rej(new Error('Gagal memuat ONNX Runtime')); };
      document.head.appendChild(s);
    });
  }

  var modelPromise = null;
  function ensureModel() {
    if (modelPromise) return modelPromise;
    modelPromise = (async function () {
      if (!window.ort) await loadScript(ORT_BASE + 'ort.min.js');
      ort = window.ort;
      ort.env.wasm.wasmPaths = new URL(ORT_BASE, document.baseURI).href;
      ort.env.wasm.numThreads = 1;
      try {
        var r = await fetch(CLASSES_URL);
        if (r.ok) { var j = await r.json(); if (Array.isArray(j) && j.length) CLASSES = j; }
      } catch (e) {}
      session = await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] });
      // pemanasan
      var feeds = {};
      feeds[session.inputNames[0]] = new ort.Tensor('float32', new Float32Array(3 * IMGSZ * IMGSZ), [1, 3, IMGSZ, IMGSZ]);
      await session.run(feeds);
    })().catch(function (e) { modelPromise = null; session = null; throw e; });
    return modelPromise;
  }

  function iou(a, b) {
    var x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    var inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    var u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return u > 0 ? inter / u : 0;
  }

  async function detect(src) {
    var w = src.width, h = src.height, r = Math.min(IMGSZ / w, IMGSZ / h);
    var nw = Math.round(w * r), nh = Math.round(h * r);
    var px = Math.floor((IMGSZ - nw) / 2), py = Math.floor((IMGSZ - nh) / 2);
    var c = document.createElement('canvas');
    c.width = c.height = IMGSZ;
    var x = c.getContext('2d', { willReadFrequently: true });
    x.fillStyle = 'rgb(114,114,114)';
    x.fillRect(0, 0, IMGSZ, IMGSZ);
    x.drawImage(src, 0, 0, w, h, px, py, nw, nh);
    var d = x.getImageData(0, 0, IMGSZ, IMGSZ).data, N = IMGSZ * IMGSZ, f = new Float32Array(3 * N);
    for (var i = 0; i < N; i++) {
      f[i] = d[i * 4] / 255; f[N + i] = d[i * 4 + 1] / 255; f[2 * N + i] = d[i * 4 + 2] / 255;
    }
    var feeds = {};
    feeds[session.inputNames[0]] = new ort.Tensor('float32', f, [1, 3, IMGSZ, IMGSZ]);
    var out = await session.run(feeds);
    var o = out[session.outputNames[0]], data = o.data, dm = o.dims;
    var chFirst = dm[1] < dm[2];
    var nc = (chFirst ? dm[1] : dm[2]) - 4, n = chFirst ? dm[2] : dm[1];
    var get = chFirst ? function (ch, k) { return data[ch * n + k]; } : function (ch, k) { return data[k * (nc + 4) + ch]; };

    var boxes = [];
    for (var k = 0; k < n; k++) {
      var best = 0, bs = 0;
      for (var q = 0; q < nc; q++) { var s = get(4 + q, k); if (s > bs) { bs = s; best = q; } }
      if (bs <= CONF) continue;
      var cx = get(0, k), cy = get(1, k), bw = get(2, k), bh = get(3, k);
      boxes.push({
        cls: best, score: bs,
        x1: Math.max(0, (cx - bw / 2 - px) / r), y1: Math.max(0, (cy - bh / 2 - py) / r),
        x2: Math.min(w, (cx + bw / 2 - px) / r), y2: Math.min(h, (cy + bh / 2 - py) / r)
      });
    }
    boxes.sort(function (a, b) { return b.score - a.score; });
    var keep = [];
    boxes.forEach(function (b) {
      for (var m = 0; m < keep.length; m++) if (keep[m].cls === b.cls && iou(keep[m], b) > IOU) return;
      keep.push(b);
    });
    return keep.map(function (b) { return { name: CLASSES[b.cls] || ('?' + b.cls), box: [b.x1, b.y1, b.x2, b.y2] }; })
      .sort(function (a, b) { return a.box[0] - b.box[0]; });
  }

  /* ---------- PROSES + GAMBAR HASIL ---------- */
  function analyze(frame, dets) {
    var names = dets.map(function (d) { return d.name; });
    var total = calcTotal(names);
    var seqs = findSequences(dets);
    var k = frame.width / 960, ctx = frame.getContext('2d');
    ctx.font = 'bold ' + Math.round(18 * k) + 'px sans-serif';
    dets.forEach(function (d) {
      ctx.strokeStyle = '#00ff00'; ctx.lineWidth = 2 * k;
      ctx.strokeRect(d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]);
      ctx.fillStyle = '#fff';
      ctx.fillText(d.name, d.box[0], Math.max(14 * k, d.box[1] - 6 * k));
    });
    var flags = seqs.map(function (seq, si) {
      var col = SEQ_COLORS[si % SEQ_COLORS.length], ok = isSorted(seq);
      seq.forEach(function (c) {
        ctx.strokeStyle = col; ctx.lineWidth = 4 * k;
        ctx.strokeRect(c.box[0], c.box[1], c.box[2] - c.box[0], c.box[3] - c.box[1]);
        ctx.fillStyle = col;
        ctx.fillText((ok ? 'SEQ ' : 'BASE ') + (si + 1), c.box[0], c.box[3] + 20 * k);
      });
      return ok;
    });
    return { total: total, names: names, seqCount: seqs.length, flags: flags };
  }

  function captureFrame(video) {
    var w = video.videoWidth, h = video.videoHeight;
    var c = document.createElement('canvas');
    c.width = w; c.height = h;
    c.getContext('2d').drawImage(video, 0, 0);
    if (h > w) { // seperti skrip Python: potret diputar 90° searah jarum jam
      var r = document.createElement('canvas');
      r.width = h; r.height = w;
      var x = r.getContext('2d');
      x.translate(h, 0); x.rotate(Math.PI / 2); x.drawImage(c, 0, 0);
      c = r; w = c.width; h = c.height;
    }
    if (w > 960) {
      var s = document.createElement('canvas');
      s.width = 960; s.height = Math.round(h * 960 / w);
      s.getContext('2d').drawImage(c, 0, 0, s.width, s.height);
      c = s;
    }
    return c;
  }

  /* ---------- UI ---------- */
  var CSS =
    '#sc-open{min-height:34px;padding:6px 12px;font-size:.82rem;font-weight:800;border-radius:8px;background:#fdf8e6;color:#6c5104;border:1px solid #e0c56e}' +
    '#sc-ov{position:fixed;inset:0;z-index:200;background:#0a1a14;color:#faf7f0;display:flex;flex-direction:column;' +
    'padding:calc(10px + env(safe-area-inset-top,0px)) 10px calc(10px + env(safe-area-inset-bottom,0px))}' +
    '#sc-ov.hidden{display:none}' +
    '#sc-top{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px}' +
    '#sc-top b{font-family:var(--font-display,serif);font-size:1.15rem}' +
    '#sc-x{min-height:38px;padding:6px 14px;background:rgba(255,255,255,.1);color:#fff;border:1px solid rgba(255,255,255,.3)}' +
    '#sc-stage{flex:1;min-height:0;position:relative;background:#000;border-radius:12px;overflow:hidden}' +
    '#sc-video,#sc-res{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}' +
    '#sc-res{display:none}' +
    '#sc-ov.res #sc-video{display:none}#sc-ov.res #sc-res{display:block}' +
    '#sc-info{margin:8px 0;font-size:.85rem;color:#cbe0d7}' +
    '#sc-total{font-size:1.7rem;font-weight:800;color:#6fe39a}' +
    '#sc-cards{word-break:break-word;margin-top:2px}' +
    '#sc-badges{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}' +
    '.sc-b{border-radius:999px;padding:2px 12px;font-size:.78rem;font-weight:800}' +
    '.sc-b.ok{background:#080}.sc-b.no{background:#e53}' +
    '#sc-status{font-size:.82rem;color:#e5be46;min-height:1.2em}' +
    '#sc-bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:6px}' +
    '#sc-bar select{flex:1 1 120px;min-height:44px;border-radius:10px;border:1.5px solid #dcd4c0;padding:0 10px;font:600 16px inherit;background:#fff;color:#17221d}' +
    '#sc-bar button{flex:1 1 110px}' +
    '#sc-load{position:absolute;inset:0;display:none;align-items:center;justify-content:center;background:rgba(0,0,0,.35);pointer-events:none}' +
    '#sc-ov.loading #sc-load{display:flex}' +
    '#sc-line{position:absolute;left:0;right:0;top:0;height:100%;border-bottom:3px solid #6fe39a;box-shadow:0 6px 14px -2px rgba(111,227,154,.7);animation:sc-sweep 1.3s ease-in-out infinite alternate}' +
    '@keyframes sc-sweep{from{transform:translateY(-100%)}to{transform:translateY(0)}}' +
    '#sc-ltxt{position:relative;display:flex;align-items:center;gap:10px;padding:9px 16px;border-radius:999px;background:rgba(8,30,23,.85);border:1px solid rgba(111,227,154,.4);font-weight:700;font-size:.9rem}' +
    '#sc-ltxt i{width:14px;height:14px;border-radius:50%;border:2.5px solid rgba(111,227,154,.3);border-top-color:#6fe39a;animation:sc-spin .7s linear infinite}' +
    '@keyframes sc-spin{to{transform:rotate(360deg)}}' +
    '#sc-ov.loading #sc-total{opacity:.4}';

  function build() {
    var st = document.createElement('style');
    st.textContent = CSS;
    document.head.appendChild(st);

    var ov = document.createElement('div');
    ov.id = 'sc-ov'; ov.className = 'hidden';
    ov.innerHTML =
      '<div id="sc-top"><b>Samtul Counter</b><button id="sc-x" type="button">Selesai ✕</button></div>' +
      '<div id="sc-stage"><video id="sc-video" autoplay playsinline muted></video><canvas id="sc-res"></canvas>' +
      '<div id="sc-load"><div id="sc-line"></div><div id="sc-ltxt"><i></i><span id="sc-ltxt-t">Memindai...</span></div></div></div>' +
      '<div id="sc-info"><div id="sc-total">0</div><div id="sc-cards">Arahkan kamera ke kartu lalu SCAN</div><div id="sc-badges"></div></div>' +
      '<div id="sc-status"></div>' +
      '<div id="sc-bar"><select id="sc-player" aria-label="Pemain"></select>' +
      '<button id="sc-scan" type="button" class="primary">🔍 SCAN</button>' +
      '<button id="sc-apply" type="button" class="secondary" disabled>Isi Total Kartu</button></div>';
    document.body.appendChild(ov);

    var head = document.querySelector('#inputPanel .sheet-head');
    var btn = document.createElement('button');
    btn.id = 'sc-open'; btn.type = 'button'; btn.textContent = '📷 Samtul Counter';
    head.insertBefore(btn, $('statusBadge'));

    btn.addEventListener('click', openOv);
    $('sc-x').addEventListener('click', closeOv);
    $('sc-scan').addEventListener('click', scan);
    $('sc-apply').addEventListener('click', apply);
  }

  function status(m) { $('sc-status').textContent = m || ''; }

  function fillPlayers() {
    var sel = $('sc-player'), names = document.querySelectorAll('#rows .pname'), pick = -1;
    sel.innerHTML = '';
    names.forEach(function (n, i) {
      var o = document.createElement('option');
      o.value = i; o.textContent = n.textContent;
      sel.appendChild(o);
      var ci = $('card-' + i);
      if (pick < 0 && ci && !ci.disabled && ci.value === '') pick = i;
    });
    sel.value = pick >= 0 ? pick : 0;
  }

  async function openOv() {
    fillPlayers();
    $('sc-ov').classList.remove('hidden', 'res');
    $('sc-apply').disabled = true;
    $('sc-total').textContent = '0';
    $('sc-cards').textContent = 'Arahkan kamera ke kartu lalu SCAN';
    $('sc-badges').innerHTML = '';
    last = null;
    status('Membuka kamera...');
    try {
      if (!stream) {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } }
        });
      }
      $('sc-video').srcObject = stream;
      status('Memuat model...');
      await ensureModel();
      status('Siap. Arahkan ke kartu lalu SCAN.');
    } catch (e) {
      status('Gagal: ' + (e && e.message ? e.message : e));
    }
  }

  function closeOv() {
    $('sc-ov').classList.add('hidden');
    if (stream) { stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; }
    $('sc-video').srcObject = null;
  }

  function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  function loadText(t) { $('sc-ltxt-t').textContent = t; }

  async function scan() {
    if (busy) return;
    var ov = $('sc-ov');
    if (ov.classList.contains('res')) { // "Scan lagi"
      ov.classList.remove('res');
      $('sc-scan').textContent = '🔍 SCAN';
      $('sc-apply').disabled = true;
      status('Arahkan ke kartu lalu SCAN.');
      return;
    }
    var v = $('sc-video');
    if (!v.videoWidth) { status('Kamera belum siap.'); return; }
    if (!session) { status('Model belum siap.'); return; }

    busy = true;
    $('sc-scan').disabled = true;
    $('sc-scan').textContent = 'Memproses...';
    $('sc-apply').disabled = true;
    status('');
    try {
      var frame = captureFrame(v);
      var rc = $('sc-res');
      rc.width = frame.width; rc.height = frame.height;
      rc.getContext('2d').drawImage(frame, 0, 0); // bekukan gambar dulu
      $('sc-total').textContent = '…';
      $('sc-cards').textContent = 'Memproses...';
      $('sc-badges').innerHTML = '';
      ov.classList.add('res', 'loading');

      loadText('Mendeteksi kartu...');
      await new Promise(function (r) { requestAnimationFrame(function () { requestAnimationFrame(r); }); });
      var out = await Promise.all([detect(frame), sleep(600)]); // minimal 0,6 detik
      loadText('Menghitung skor...');
      var res = analyze(frame, out[0]);
      await sleep(150);

      rc.getContext('2d').drawImage(frame, 0, 0); // gambar dengan kotak deteksi
      last = res;
      $('sc-total').textContent = res.total;
      $('sc-cards').textContent = res.names.length ? res.names.length + ' kartu: ' + res.names.join(' | ') : 'Tidak ada kartu terdeteksi';
      var bd = $('sc-badges');
      res.flags.forEach(function (ok, i) {
        var s = document.createElement('span');
        s.className = 'sc-b ' + (ok ? 'ok' : 'no');
        s.textContent = (ok ? 'SEQ ' : 'BASE ') + (i + 1);
        bd.appendChild(s);
      });
      ov.classList.remove('loading');
      $('sc-scan').textContent = '🔍 Scan Lagi';
      $('sc-apply').disabled = false;
    } catch (e) {
      ov.classList.remove('res', 'loading');
      $('sc-scan').textContent = '🔍 SCAN';
      $('sc-total').textContent = '0';
      $('sc-cards').textContent = 'Arahkan kamera ke kartu lalu SCAN';
      status('Gagal: ' + (e && e.message ? e.message : e));
    }
    busy = false;
    $('sc-scan').disabled = false;
  }

  function apply() {
    if (!last) return;
    var i = +$('sc-player').value, el = $('card-' + i);
    var name = $('sc-player').selectedOptions[0].textContent;
    if (!el) { status('Kolom pemain tidak ditemukan.'); return; }
    if (el.disabled) { status('Total Kartu ' + name + ' terkunci (poin diisi manual). Kosongkan dulu.'); return; }
    el.value = last.total;
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('focusout', { bubbles: true }));
    status('✓ ' + name + ': ' + last.total + ' terisi. Pilih pemain berikutnya.');
    var next = i + 1, sel = $('sc-player');
    if (next < sel.options.length) sel.value = next;
    $('sc-ov').classList.remove('res');
    $('sc-scan').textContent = '🔍 SCAN';
    $('sc-apply').disabled = true;
    last = null;
  }

  window.addEventListener('load', function () {
    var go = function () { ensureModel().catch(function () {}); };
    if ('requestIdleCallback' in window) requestIdleCallback(go, { timeout: 4000 });
    else setTimeout(go, 1500);
  });

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', build);
  else build();
})();
