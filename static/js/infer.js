/* SurgiGuard - in-browser inference (used by the static GitHub Pages build).
 * Mirrors app.py /count: long side -> 1280, letterbox to IMGSZ (grey 114), YOLOv8 decode,
 * per-class NMS, boxes sorted left -> right. Returns the same JSON shape as /count.
 * Backend: WebGPU when the device has one, otherwise WASM in a background worker (page stays responsive).
 */
(() => {
  const CFG = window.SG_CFG || {};
  const IMGSZ = CFG.imgsz || 960, NMS_IOU = CFG.nms_iou || 0.6, MODEL = CFG.model || 'BEST_MODEL.onnx';
  const CLASSES = JSON.parse(document.getElementById('classes').textContent);
  let sessionP = null, backend = '', state = { phase: 'idle', pct: 0 };
  const listeners = new Set();
  const emit = (phase, pct = 0, mb) => { state = { phase, pct, mb: mb || state.mb }; listeners.forEach(f => { try { f(state); } catch (e) {} }); };

  async function download(url, mb) {
    const r = await fetch(url);
    if (!r.ok) throw new Error('Could not download the AI model (' + r.status + ')');
    const total = +r.headers.get('content-length') || 0;
    if (!r.body || !total) { emit('download', 50); return new Uint8Array(await r.arrayBuffer()); }
    const buf = new Uint8Array(total), rd = r.body.getReader(); let got = 0;
    for (;;) {
      const { done, value } = await rd.read(); if (done) break;
      if (got + value.length > buf.length) { // content-length was compressed size: fall back to concatenation
        const nb = new Uint8Array(Math.max(buf.length * 2, got + value.length)); nb.set(buf.subarray(0, got)); return finish(nb, got, value, rd);
      }
      buf.set(value, got); got += value.length; emit('download', Math.min(99, Math.round(got / total * 100)), mb);
    }
    return buf.subarray(0, got);
  }
  async function finish(nb, got, value, rd) {
    let b = nb; b.set(value, got); got += value.length;
    for (;;) {
      const { done, value: v } = await rd.read(); if (done) break;
      if (got + v.length > b.length) { const t = new Uint8Array((got + v.length) * 2); t.set(b.subarray(0, got)); b = t; }
      b.set(v, got); got += v.length;
    }
    return b.subarray(0, got);
  }

  /* the runtime normally comes from the <script> tag; if that CDN failed, retry it and then a second one */
  async function loadRuntime() {
    for (const url of ['', ...(CFG.ort || [])]) {
      if (window.ort) return;
      if (url) await new Promise(res => {
        const el = document.createElement('script'), t = setTimeout(res, 20000);
        el.onload = el.onerror = () => { clearTimeout(t); res(); }; el.src = url; document.head.appendChild(el);
      });
    }
    if (!window.ort) throw new Error('The AI engine could not be downloaded. Check the internet connection (or an ad blocker), then try again.');
  }

  async function pickBackend() {
    try {
      const a = navigator.gpu && await navigator.gpu.requestAdapter();
      if (a) return { be: 'webgpu', f16: !!(a.features && a.features.has('shader-f16')) };
    } catch (e) {}
    return { be: 'wasm', f16: false };
  }
  const MODEL16 = CFG.model_fp16;   // half-precision copy: same counts on all valid+test photos, half the size

  function getSession(onState) {
    if (onState) { listeners.add(onState); onState(state); }
    if (!sessionP) sessionP = (async () => {
      emit('download', 0);
      await loadRuntime();
      const { be, f16 } = await pickBackend();
      let s, buf, mb = 45;
      if (be === 'webgpu' && f16 && MODEL16) {
        emit('download', 0, 22);
        try {
          const b16 = await download(MODEL16, 22); emit('init', 100);
          s = await ort.InferenceSession.create(b16, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }); backend = 'webgpu-fp16';
        } catch (e) { console.warn('FP16 model failed, using FP32', e); s = null; }
      }
      if (!s) { emit('download', 0, mb); buf = await download(MODEL, mb); emit('init', 100); }
      if (!s && be === 'webgpu') {
        try { s = await ort.InferenceSession.create(buf, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' }); backend = 'webgpu'; }
        catch (e) { console.warn('WebGPU failed, using WASM', e); }
      } else if (!s) {
        ort.env.wasm.proxy = true;               // run WASM in a worker so video / UI keep playing
      }
      if (!s) {
        try { s = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }); }
        catch (e) {
          if (!ort.env.wasm.proxy) throw e;
          console.warn('WASM proxy failed, retrying on main thread', e); ort.env.wasm.proxy = false;
          s = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
        }
        backend = ort.env.wasm.proxy ? 'wasm-worker' : 'wasm';
      }
      emit('warmup', 100);                       // first run compiles GPU shaders: do it now, not on the first photo
      const z = new ort.Tensor('float32', new Float32Array(3 * IMGSZ * IMGSZ).fill(114 / 255), [1, 3, IMGSZ, IMGSZ]);
      await s.run({ [s.inputNames[0]]: z });
      emit('ready', 100);
      return s;
    })().catch(e => { sessionP = null; emit('error', 0); throw e; });
    return sessionP.finally(() => onState && listeners.delete(onState));
  }

  const c1 = document.createElement('canvas'), c2 = document.createElement('canvas');
  c2.width = c2.height = IMGSZ;
  const g2 = c2.getContext('2d', { willReadFrequently: true });
  const tensorBuf = new Float32Array(3 * IMGSZ * IMGSZ);

  function preprocess(src, w0, h0) {
    // 1) same as the server: long side 1280 (smooth downscale)
    const s = Math.min(1, 1280 / Math.max(w0, h0));
    const W = Math.round(w0 * s), H = Math.round(h0 * s);
    if (c1.width !== W || c1.height !== H) { c1.width = W; c1.height = H; }
    const g1 = c1.getContext('2d'); g1.imageSmoothingEnabled = true; g1.imageSmoothingQuality = 'high';
    g1.drawImage(src, 0, 0, W, H);
    // 2) letterbox to IMGSZ x IMGSZ, grey 114 padding, centred
    const r = Math.min(IMGSZ / W, IMGSZ / H), nw = Math.round(W * r), nh = Math.round(H * r);
    const px = (IMGSZ - nw) / 2, py = (IMGSZ - nh) / 2, x0 = Math.round(px - 0.1), y0 = Math.round(py - 0.1);
    g2.fillStyle = 'rgb(114,114,114)'; g2.fillRect(0, 0, IMGSZ, IMGSZ);
    g2.imageSmoothingEnabled = true; g2.imageSmoothingQuality = 'medium';
    g2.drawImage(c1, x0, y0, nw, nh);
    const px8 = g2.getImageData(0, 0, IMGSZ, IMGSZ).data, n = IMGSZ * IMGSZ, t = tensorBuf;
    for (let i = 0, j = 0; i < n; i++, j += 4) { t[i] = px8[j] / 255; t[n + i] = px8[j + 1] / 255; t[2 * n + i] = px8[j + 2] / 255; }
    return { W, H, r, x0, y0 };
  }

  const iou = (a, b) => {
    const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const inter = ix * iy, u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return u > 0 ? inter / u : 0;
  };

  function decode(out, dims, conf) {
    const nc = dims[1] - 4, N = dims[2], cand = [];
    for (let i = 0; i < N; i++) {
      let best = -1, bc = 0;
      for (let c = 0; c < nc; c++) { const v = out[(4 + c) * N + i]; if (v > best) { best = v; bc = c; } }
      if (best < conf) continue;
      const cx = out[i], cy = out[N + i], w = out[2 * N + i], h = out[3 * N + i];
      cand.push({ b: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], cls: bc, conf: best });
    }
    cand.sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const d of cand) {                        // per-class NMS (same as Ultralytics, agnostic=False)
      if (keep.some(k => k.cls === d.cls && iou(k.b, d.b) > NMS_IOU)) continue;
      keep.push(d); if (keep.length >= 100) break;
    }
    return keep;
  }

  /* src: a File/Blob (photo) or a <video>/<canvas> element (live frames, no JPEG round-trip) */
  async function count(src, conf, onState) {
    const sess = await getSession(onState);
    let img = src, w, h, bmp = null;
    if (src instanceof Blob) {
      try { bmp = await createImageBitmap(src, { imageOrientation: 'from-image' }); }
      catch (e) { throw new Error('This browser cannot read this image file. Please use a JPG or PNG photo (iPhone HEIC photos are not supported).'); }
      img = bmp; w = bmp.width; h = bmp.height;
    } else { w = src.videoWidth || src.naturalWidth || src.width; h = src.videoHeight || src.naturalHeight || src.height; }
    if (!w || !h) throw new Error('Empty frame');
    const t0 = performance.now();
    const p = preprocess(img, w, h); if (bmp && bmp.close) bmp.close();
    const res = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', backend === 'wasm-worker' ? tensorBuf.slice() : tensorBuf, [1, 3, IMGSZ, IMGSZ]) });
    const o = res[sess.outputNames[0]];
    const dets = decode(o.data, o.dims, conf);
    const ms = Math.round(performance.now() - t0);
    const boxes = dets.map(d => {
      const x1 = Math.max(0, Math.round((d.b[0] - p.x0) / p.r)), y1 = Math.max(0, Math.round((d.b[1] - p.y0) / p.r));
      const x2 = Math.min(p.W, Math.round((d.b[2] - p.x0) / p.r)), y2 = Math.min(p.H, Math.round((d.b[3] - p.y0) / p.r));
      const c = CLASSES[d.cls];
      return { x1: x1 / p.W, y1: y1 / p.H, x2: x2 / p.W, y2: y2 / p.H, cls: d.cls, name: c.name, conf: Math.round(d.conf * 1000) / 1000, color: c.color };
    }).sort((a, b) => a.x1 - b.x1);
    const counts = CLASSES.map(c => ({ id: c.id, name: c.name, color: c.color, n: boxes.filter(b => b.cls === c.id).length }));
    return { total: boxes.length, counts, boxes, ms, conf, size: `${p.W}x${p.H}`, backend };
  }

  window.SGLocal = { count, preload: getSession, backend: () => backend, state: () => state };
})();
