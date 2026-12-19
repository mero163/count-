# -*- coding: utf-8 -*-
"""Build the static GitHub Pages version (index.html at the repo root).

The page is rendered from templates/index.html (same design as the Flask site), and the AI model
runs inside the visitor's browser with ONNX Runtime Web (static/js/infer.js) instead of the /count server.
Run after changing templates/index.html:   python build_static.py
"""
import json
from pathlib import Path

from app import DEFAULT_CONF, IMGSZ, NMS_IOU, app

HERE = Path(__file__).resolve().parent
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.all.min.js"

html = app.test_client().get("/").get_data(as_text=True)
inject = (
    f'<script>window.SG_CFG = {json.dumps({"imgsz": IMGSZ, "nms_iou": NMS_IOU, "conf": DEFAULT_CONF, "model": "BEST_MODEL.onnx", "model_fp16": "BEST_MODEL_fp16.onnx",
                                                "ort": [ORT, ORT.replace("cdn.jsdelivr.net/npm", "unpkg.com")]})};</script>\n'
    f'<script src="{ORT}"></script>\n'
    '<script id="classes"'
)
assert html.count('<script id="classes"') == 1
html = html.replace('<script id="classes"', inject, 1)
html = html.replace('<script>\n(async () => {', '<script src="static/js/infer.js"></script>\n<script>\n(async () => {', 1)
assert "static/js/infer.js" in html
html = html.replace("drop a photo or video anywhere on this section",
                    "runs in your browser · drop a photo or video anywhere on this section")
(HERE / "index.html").write_text(html, encoding="utf-8")
(HERE / ".nojekyll").write_text("", encoding="utf-8")
print("wrote index.html", len(html), "bytes")
