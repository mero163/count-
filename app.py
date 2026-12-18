# -*- coding: utf-8 -*-
"""SurgiGard - local website: upload a tray photo / video or use a camera -> the model counts the surgical tools.
Run:  python app.py   then open  http://127.0.0.1:5000
Model: BEST_MODEL.onnx (YOLOv8s @960, chosen on valid); conf / NMS IoU / imgsz read from BEST_MODEL_info.json.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MODEL_CANDIDATES = [HERE / "BEST_MODEL.pt", HERE / "BEST_MODEL.onnx"]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), None)
if MODEL_PATH is None:
    sys.exit("BEST_MODEL.pt / BEST_MODEL.onnx not found next to app.py")

IMGSZ, DEFAULT_CONF, NMS_IOU = 960, 0.6, 0.6
INFO = {}
info_p = MODEL_PATH.with_name("BEST_MODEL_info.json")
if info_p.exists():
    INFO = json.load(open(info_p, encoding="utf-8"))
    DEFAULT_CONF = float(INFO.get("conf", DEFAULT_CONF))
    NMS_IOU = float(INFO.get("nms_iou", NMS_IOU))
    IMGSZ = int(INFO.get("imgsz", IMGSZ))

NAMES = {0: "Episiotomy Scissors", 1: "Forceps", 2: "Hemostat", 3: "Mayo Scissors", 4: "Scalpel"}
ICONS = {0: "episiotomy", 1: "forceps", 2: "hemostat", 3: "mayo", 4: "scalpel"}
COLORS = {0: (56, 232, 255), 1: (255, 92, 138), 2: (77, 163, 255), 3: (255, 176, 64), 4: (167, 139, 250)}  # RGB

print(f"loading model: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH), task="detect")
print(f"imgsz={IMGSZ} conf={DEFAULT_CONF} nms_iou={NMS_IOU}")
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, verbose=False)  # warm-up
print("model ready")

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True


def draw(img_bgr, boxes):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    th = max(2, round(max(h, w) / 500))
    fs = max(0.6, max(h, w) / 1600)
    for i, (x1, y1, x2, y2, c, cf) in enumerate(boxes, 1):
        r, g, b = COLORS[c]
        col = (b, g, r)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        label = f"#{i} {NAMES[c]} {cf:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y0 = max(y1, tht + 8)
        cv2.rectangle(out, (x1, y0 - tht - 8), (x1 + tw + 6, y0), col, -1)
        cv2.putText(out, label, (x1 + 3, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (10, 20, 40), th, cv2.LINE_AA)
    return out


@app.post("/count")
def count():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="This file is not a readable image"), 400
    # same preprocessing as training/evaluation: long side 1280, INTER_AREA (camera photos are 2880x1620)
    h0, w0 = img.shape[:2]
    s = 1280 / max(h0, w0)
    if s < 1:
        img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    conf = min(max(float(request.form.get("conf", DEFAULT_CONF)), 0.05), 0.95)
    annotate = request.form.get("annotate", "1") == "1"

    t0 = time.time()
    r = model.predict(img, imgsz=IMGSZ, conf=conf, iou=NMS_IOU, max_det=100, verbose=False)[0]
    ms = (time.time() - t0) * 1000

    boxes = []
    if len(r.boxes):
        xyxy = r.boxes.xyxy.cpu().numpy().astype(int)
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cfs = r.boxes.conf.cpu().numpy()
        order = np.argsort(xyxy[:, 0])  # number tools left -> right
        boxes = [(*xyxy[i], int(cls[i]), float(cfs[i])) for i in order]
    counts = {c: 0 for c in NAMES}
    for b in boxes:
        counts[b[4]] += 1

    H, W = img.shape[:2]
    out = dict(
        total=len(boxes),
        counts=[{"id": c, "name": NAMES[c], "n": counts[c], "color": "rgb(%d,%d,%d)" % COLORS[c]} for c in NAMES],
        boxes=[{"x1": b[0] / W, "y1": b[1] / H, "x2": b[2] / W, "y2": b[3] / H, "cls": b[4], "name": NAMES[b[4]],
                "conf": round(b[5], 3), "color": "rgb(%d,%d,%d)" % COLORS[b[4]]} for b in boxes],
        ms=round(ms), conf=conf, size=f"{W}x{H}",
    )
    if annotate:
        vis = draw(img, boxes)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out["image"] = "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()
    return jsonify(out)


@app.get("/")
def index():
    test = INFO.get("test_new", {})
    return render_template(
        "index.html", conf=f"{DEFAULT_CONF:.2f}", imgsz=IMGSZ,
        classes=[{"id": c, "name": NAMES[c], "icon": ICONS[c], "color": "rgb(%d,%d,%d)" % COLORS[c]} for c in NAMES],
        acc=f"{100 * test['exact_count']:.1f}" if "exact_count" in test else None,
        acc_ci=test.get("exact_count_CI95"),
        val_acc=f"{100 * INFO['valid']['exact_count']:.1f}" if "valid" in INFO else None,
        map5095=f"{test['mAP50_95']:.3f}" if "mAP50_95" in test else None,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"open  http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)
