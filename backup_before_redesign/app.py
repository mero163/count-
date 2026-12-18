# -*- coding: utf-8 -*-
"""Local website: upload a tray photo -> the model counts the surgical tools.
Run:  python app.py   then open  http://127.0.0.1:5000
Model: BEST_MODEL.onnx (YOLOv8s @960, chosen on valid); conf / NMS IoU / imgsz read from BEST_MODEL_info.json.
"""
import base64
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template_string, request
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MODEL_CANDIDATES = [HERE / "BEST_MODEL.pt", HERE.parent / "BEST_MODEL.pt",
                    HERE / "BEST_MODEL.onnx", HERE.parent / "BEST_MODEL.onnx"]
MODEL_PATH = next((p for p in MODEL_CANDIDATES if p.exists()), None)
if MODEL_PATH is None:
    sys.exit("BEST_MODEL.pt / BEST_MODEL.onnx not found next to app.py or in its parent folder")

# defaults = the first model (yolo11s_960); overridden by BEST_MODEL_info.json / model metadata when present
IMGSZ, DEFAULT_CONF, NMS_IOU = 960, 0.45, 0.6
import json
info_p = MODEL_PATH.with_name("BEST_MODEL_info.json")
if info_p.exists():
    _i = json.load(open(info_p, encoding="utf-8"))
    DEFAULT_CONF = float(_i.get("conf", DEFAULT_CONF)); NMS_IOU = float(_i.get("nms_iou", NMS_IOU))
    IMGSZ = int(_i.get("imgsz", IMGSZ))
NAMES_AR = {0: "Episiotomy Scissors", 1: "Forceps", 2: "Hemostat", 3: "Mayo Scissors", 4: "Scalpel"}
COLORS = {0: (60, 180, 75), 1: (230, 25, 75), 2: (0, 130, 200), 3: (245, 130, 48), 4: (145, 30, 180)}  # RGB

print(f"loading model: {MODEL_PATH}")
model = YOLO(str(MODEL_PATH), task="detect")
if MODEL_PATH.suffix == ".pt" and not info_p.exists():
    IMGSZ = int(model.ckpt.get("train_args", {}).get("imgsz", IMGSZ)) if getattr(model, "ckpt", None) else IMGSZ
print(f"imgsz={IMGSZ} conf={DEFAULT_CONF} nms_iou={NMS_IOU}")
model.predict(np.zeros((IMGSZ, IMGSZ, 3), np.uint8), imgsz=IMGSZ, verbose=False)  # warm-up
print("model ready")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024


def draw(img_bgr, boxes):
    out = img_bgr.copy()
    h, w = out.shape[:2]
    th = max(2, round(max(h, w) / 500))
    fs = max(0.6, max(h, w) / 1600)
    for i, (x1, y1, x2, y2, c, cf) in enumerate(boxes, 1):
        r, g, b = COLORS[c]
        col = (b, g, r)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        label = f"#{i} {model.names[c]} {cf:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        y0 = max(y1, tht + 8)
        cv2.rectangle(out, (x1, y0 - tht - 8), (x1 + tw + 6, y0), col, -1)
        cv2.putText(out, label, (x1 + 3, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
    return out


@app.post("/count")
def count():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="No image uploaded"), 400
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="This file is not a readable image"), 400
    # same preprocessing as training/evaluation: long side 1280, INTER_AREA (camera photos are 2880x1620)
    h0, w0 = img.shape[:2]; s = 1280 / max(h0, w0)
    if s < 1:
        img = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
    conf = float(request.form.get("conf", DEFAULT_CONF))
    conf = min(max(conf, 0.05), 0.95)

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

    counts = {c: 0 for c in NAMES_AR}
    for b in boxes:
        counts[b[4]] += 1

    vis = draw(img, boxes)
    h, w = vis.shape[:2]
    if max(h, w) > 1600:
        s = 1600 / max(h, w)
        vis = cv2.resize(vis, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])

    return jsonify(
        total=len(boxes),
        counts=[{"id": c, "name": NAMES_AR[c], "en": model.names[c], "n": counts[c],
                 "color": "rgb(%d,%d,%d)" % COLORS[c]} for c in NAMES_AR],
        detections=[{"n": i, "name": model.names[b[4]], "conf": round(b[5], 3)} for i, b in enumerate(boxes, 1)],
        image="data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode(),
        ms=round(ms), conf=conf, size=f"{img.shape[1]}x{img.shape[0]}",
    )


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Surgical Tool Counter</title>
<style>
:root{--bg:#f4f6f8;--card:#fff;--ink:#1d2733;--mut:#66727f;--acc:#0b6e8a;--line:#e2e7ec}
*{box-sizing:border-box}body{margin:0;font-family:"Segoe UI",Tahoma,sans-serif;background:var(--bg);color:var(--ink)}
header{background:#0d3b4f;color:#fff;padding:18px 28px}header h1{margin:0;font-size:22px}
header p{margin:4px 0 0;opacity:.8;font-size:14px}
main{max-width:1250px;margin:22px auto;padding:0 18px;display:grid;grid-template-columns:340px 1fr;gap:20px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}
#drop{border:2px dashed #9fb3c1;border-radius:10px;padding:28px 12px;text-align:center;cursor:pointer;color:var(--mut)}
#drop.over{background:#e8f3f7;border-color:var(--acc)}
button{width:100%;margin-top:12px;padding:11px;border:0;border-radius:8px;background:var(--acc);color:#fff;font-size:16px;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
label{font-size:14px;color:var(--mut)}input[type=range]{width:100%}
.total{font-size:64px;font-weight:700;text-align:center;line-height:1;margin:6px 0}
.total small{display:block;font-size:15px;font-weight:400;color:var(--mut);margin-top:6px}
table{width:100%;border-collapse:collapse;font-size:15px}td{padding:7px 4px;border-bottom:1px solid var(--line)}
td.n{text-align:right;font-weight:700;font-size:18px}.dot{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:8px;vertical-align:middle}
tr.zero{color:#a9b3bc}
#imgbox{min-height:420px;display:flex;align-items:center;justify-content:center;color:var(--mut)}
#imgbox img{max-width:100%;border-radius:8px}
.meta{font-size:13px;color:var(--mut);margin-top:10px}
.err{color:#b00020}
details{margin-top:10px;font-size:14px}
</style></head><body>
<header><h1>Surgical Tool Counter</h1>
<p>Upload a photo from the overhead tray camera. The model detects every instrument and counts them by type.</p></header>
<main>
<section>
 <div class="card">
  <div id="drop">Drag a photo here<br>or click to choose one<input id="file" type="file" accept="image/*" hidden></div>
  <div id="fname" class="meta"></div>
  <div style="margin-top:14px"><label>Confidence threshold: <b id="cv">{{conf}}</b> (tuned on validation: {{conf}})</label>
  <input id="conf" type="range" min="0.10" max="0.90" step="0.05" value="{{conf}}"></div>
  <button id="go" disabled>Count tools</button>
 </div>
 <div class="card" style="margin-top:16px">
  <div class="total" id="total">–<small>Total instruments</small></div>
  <table id="tbl"></table>
  <details><summary>Each detection and its confidence</summary><div id="dets" class="meta"></div></details>
  <div class="meta" id="meta"></div>
 </div>
</section>
<section class="card" id="imgbox">The annotated photo will appear here</section>
</main>
<script>
const $=s=>document.querySelector(s);let file=null;
const drop=$('#drop'),inp=$('#file');
drop.onclick=()=>inp.click();
drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};
drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');pick(e.dataTransfer.files[0])};
inp.onchange=()=>pick(inp.files[0]);
$('#conf').oninput=e=>$('#cv').textContent=(+e.target.value).toFixed(2);
$('#conf').onchange=()=>{if(file)run()};
function pick(f){if(!f)return;file=f;$('#fname').textContent=f.name;$('#go').disabled=false;
 const u=URL.createObjectURL(f);$('#imgbox').innerHTML='<img src="'+u+'">';run();}
$('#go').onclick=run;
async function run(){
 $('#go').disabled=true;$('#go').textContent='Counting...';
 const fd=new FormData();fd.append('image',file);fd.append('conf',$('#conf').value);
 try{const r=await fetch('/count',{method:'POST',body:fd});const d=await r.json();
  if(!r.ok)throw new Error(d.error||r.status);
  $('#imgbox').innerHTML='<img src="'+d.image+'">';
  $('#total').innerHTML=d.total+'<small>Total instruments</small>';
  $('#tbl').innerHTML=d.counts.map(c=>'<tr class="'+(c.n?'':'zero')+'"><td><span class="dot" style="background:'+c.color+'"></span>'+c.name+'</td><td class="n">'+c.n+'</td></tr>').join('');
  $('#dets').innerHTML=d.detections.length?d.detections.map(x=>'#'+x.n+' '+x.name+' — '+x.conf.toFixed(2)).join('<br>'):'No instruments found';
  $('#meta').textContent='Analysis time: '+d.ms+' ms · image: '+d.size+' · conf='+d.conf;
 }catch(e){$('#meta').innerHTML='<span class="err">Error: '+e.message+'</span>'}
 $('#go').disabled=false;$('#go').textContent='Count tools';}
</script></body></html>"""


@app.get("/")
def index():
    return render_template_string(PAGE, conf=f"{DEFAULT_CONF:.2f}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"open  http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
