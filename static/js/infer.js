/* SurgiGard - in-browser inference (used by the static GitHub Pages build).
 * Mirrors app.py /count: long side -> 1280, letterbox to IMGSZ (grey 114), YOLOv8 decode,
 * per-class NMS, boxes sorted left -> right. Returns the same JSON shape as /count.
 */
(() => {
  const CFG = window.SG_CFG || {};
  const IMGSZ = CFG.imgsz || 960, NMS_IOU = CFG.nms_iou || 0.6, MODEL = CFG.model || 'BEST_MODEL.onnx';
  const CLASSES = JSON.parse(document.getElementById('classes').textContent);
  let sessionP = null, backend = '';

  async function getSession(onStatus) {
    if (!sessionP) sessionP = (async () => {
      onStatus && onStatus('Loading AI model (45 MB, first time only)…');
      const buf = await (await fetch(MODEL)).arrayBuffer();
      const tries = ('gpu' in navigator) ? [['webgpu'], ['wasm']] : [['wasm']];
      let lastErr;
      for (const eps of tries) {
        try {
          const s = await ort.InferenceSession.create(buf, { executionProviders: eps, graphOptimizationLevel: 'all' });
          backend = eps[0];
          return s;
        } catch (e) { lastErr = e; }
      }
      throw lastErr;
    })();
    try { return await sessionP; } catch (e) { sessionP = null; throw e; }
  }

  const c1 = document.createElement('canvas'), c2 = document.createElement('canvas');
  c2.width = c2.height = IMGSZ;

  function preprocess(src, w0, h0) {
    // 1) same as the server: long side 1280 (smooth downscale)
    const s = Math.min(1, 1280 / Math.max(w0, h0));
    const W = Math.round(w0 * s), H = Math.round(h0 * s);
    c1.width = W; c1.height = H;
    const g1 = c1.getContext('2d'); g1.imageSmoothingEnabled = true; g1.imageSmoothingQuality = 'high';
    g1.drawImage(src, 0, 0, W, H);
    // 2) letterbox to IMGSZ x IMGSZ, grey 114 padding, centred
    const r = Math.min(IMGSZ / W, IMGSZ / H), nw = Math.round(W * r), nh = Math.round(H * r);
    const px = (IMGSZ - nw) / 2, py = (IMGSZ - nh) / 2, x0 = Math.round(px - 0.1), y0 = Math.round(py - 0.1);
    const g2 = c2.getContext('2d', { willReadFrequently: true });
    g2.fillStyle = 'rgb(114,114,114)'; g2.fillRect(0, 0, IMGSZ, IMGSZ);
    g2.imageSmoothingEnabled = true; g2.imageSmoothingQuality = 'medium';
    g2.drawImage(c1, x0, y0, nw, nh);
    const px8 = g2.getImageData(0, 0, IMGSZ, IMGSZ).data, n = IMGSZ * IMGSZ, t = new Float32Array(3 * n);
    for (let i = 0, j = 0; i < n; i++, j += 4) { t[i] = px8[j] / 255; t[n + i] = px8[j + 1] / 255; t[2 * n + i] = px8[j + 2] / 255; }
    return { tensor: t, W, H, r, x0, y0 };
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

  async function count(blob, conf, onStatus) {
    const sess = await getSession(onStatus);
    onStatus && onStatus('Analysing…');
    const bmp = await createImageBitmap(blob);
    const t0 = performance.now();
    const p = preprocess(bmp, bmp.width, bmp.height); bmp.close && bmp.close();
    const feeds = { [sess.inputNames[0]]: new ort.Tensor('float32', p.tensor, [1, 3, IMGSZ, IMGSZ]) };
    const res = await sess.run(feeds), o = res[sess.outputNames[0]];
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

  window.SGLocal = { count, preload: getSession, backend: () => backend };
})();
