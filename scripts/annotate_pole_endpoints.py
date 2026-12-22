"""Lightweight local browser-based pole endpoint annotation utility (Python stdlib only).

Reads `reports/height_estimation/selected_measurement_observations.csv`, displays
original unannotated frames with zoom/pan and highlighted RT-DETR bounding boxes,
records exact original pixel coordinates for pole shaft top and ground-contact base,
and auto-saves/resumes via `reports/height_estimation/pole_endpoint_annotations.csv`.

Launch on Windows:
    .venv\\Scripts\\python.exe scripts\\annotate_pole_endpoints.py
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import mimetypes
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ANNOTATION_COLUMNS = [
    "observation_id",
    "survey_id",
    "survey_name",
    "asset_id",
    "asset_code",
    "frame_index",
    "source_frame_index",
    "frame_timestamp",
    "source_video",
    "extracted_frame_path",
    "image_width",
    "image_height",
    "status",
    "skip_reason",
    "top_u_px",
    "top_v_px",
    "base_u_px",
    "base_v_px",
    "annotated_at_utc",
    "notes",
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>MSEDCL Pole Endpoint Annotator (Priority 02)</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: #0f172a; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 16px; background: #1e293b; border-bottom: 1px solid #334155; }
  .title { font-weight: 700; font-size: 14px; }
  .meta { font-size: 12px; color: #94a3b8; font-family: ui-monospace, monospace; }
  .main { display: flex; flex: 1; min-height: 0; }
  .canvas-wrap { flex: 1; position: relative; overflow: hidden; background: #020617; cursor: crosshair; }
  canvas { display: block; width: 100%; height: 100%; }
  .sidebar { width: 340px; background: #1e293b; border-left: 1px solid #334155; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; font-size: 12px; }
  .card { background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 10px; }
  .card h3 { margin: 0 0 8px 0; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: #94a3b8; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; }
  button { background: #334155; color: #f8fafc; border: 1px solid #475569; border-radius: 5px; padding: 6px 10px; font-size: 12px; cursor: pointer; font-weight: 600; }
  button:hover { background: #475569; }
  button.primary { background: #2563eb; border-color: #3b82f6; }
  button.primary:hover { background: #1d4ed8; }
  button.active { background: #059669; border-color: #10b981; }
  button.warn { background: #b45309; border-color: #d97706; }
  select, input[type="text"] { width: 100%; background: #020617; color: #f8fafc; border: 1px solid #334155; border-radius: 4px; padding: 6px 8px; font-size: 12px; }
  .kv { display: flex; justify-content: space-between; margin: 4px 0; font-family: ui-monospace, monospace; font-size: 11px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .badge.annotated { background: #064e3b; color: #6ee7b7; }
  .badge.skipped { background: #78350f; color: #fcd34d; }
  .badge.pending { background: #334155; color: #cbd5e1; }
  .hint { color: #94a3b8; font-size: 11px; line-height: 1.45; }
</style>
</head>
<body>
<header>
  <div>
    <div class="title">Pole Shaft Top &amp; Ground-Base Endpoint Annotator</div>
    <div class="meta" id="headerMeta">Loading observations...</div>
  </div>
  <div class="btn-row">
    <button id="prevBtn">&larr; Prev</button>
    <button id="nextBtn">Next &rarr;</button>
    <button id="nextUnfinishedBtn" class="primary">Next Unfinished</button>
    <button id="zoomInBtn">Zoom +</button>
    <button id="zoomOutBtn">Zoom -</button>
    <button id="fitBboxBtn">Zoom to BBox</button>
    <button id="resetViewBtn">Reset View</button>
  </div>
</header>
<div class="main">
  <div class="canvas-wrap" id="canvasWrap">
    <canvas id="canvas"></canvas>
  </div>
  <aside class="sidebar">
    <div class="card">
      <h3>Observation &amp; Progress</h3>
      <div class="kv"><span>Progress:</span><span id="progressTxt">0 / 0</span></div>
      <div class="kv"><span>Status:</span><span id="statusBadge" class="badge pending">pending</span></div>
      <div class="kv"><span>Survey:</span><span id="surveyTxt">-</span></div>
      <div class="kv"><span>Asset / Cat:</span><span id="assetTxt">-</span></div>
      <div class="kv"><span>Frame / Pitch:</span><span id="frameTxt">-</span></div>
      <div class="kv"><span>Focal / Zoom:</span><span id="focalTxt">-</span></div>
      <div class="kv"><span>Rel Alt:</span><span id="altTxt">-</span></div>
    </div>

    <div class="card">
      <h3>Marking Mode</h3>
      <div class="btn-row" style="margin-bottom:8px;">
        <button id="modeTopBtn" class="active">1. Mark Pole Top</button>
        <button id="modeBaseBtn">2. Mark Ground Base</button>
        <button id="modePanBtn">Pan Drag</button>
      </div>
      <div class="kv"><span>Top Pixel (u, v):</span><span id="topPxTxt">-</span></div>
      <div class="kv"><span>Base Pixel (u, v):</span><span id="basePxTxt">-</span></div>
      <div class="kv"><span>Pixel Span:</span><span id="spanPxTxt">-</span></div>
      <div class="btn-row" style="margin-top:8px;">
        <button id="undoBtn">Undo Last</button>
        <button id="clearBtn">Clear Points</button>
      </div>
    </div>

    <div class="card">
      <h3>Skip Unsuitable Frame</h3>
      <select id="skipReasonSelect" style="margin-bottom:6px;">
        <option value="pole_top_not_visible">pole_top_not_visible</option>
        <option value="pole_base_not_visible">pole_base_not_visible</option>
        <option value="occluded_by_vegetation_or_structure">occluded_by_vegetation_or_structure</option>
        <option value="motion_blur_or_low_res">motion_blur_or_low_res</option>
        <option value="not_a_pole_or_wrong_association">not_a_pole_or_wrong_association</option>
      </select>
      <input id="notesInput" type="text" placeholder="Optional notes..." style="margin-bottom:6px;" />
      <div class="btn-row">
        <button id="skipBtn" class="warn">Mark Skipped &amp; Next</button>
        <button id="saveNotesBtn">Save Notes</button>
      </div>
    </div>

    <div class="card">
      <h3>Controls</h3>
      <div class="hint">
        &bull; <b>Left click</b>: Place active endpoint (auto-advances Top &rarr; Base, auto-saves to CSV).<br/>
        &bull; <b>Mouse wheel</b>: Zoom centered at cursor.<br/>
        &bull; <b>Right-drag</b> or <b>Middle-drag</b> (or Pan mode): Pan image.<br/>
        &bull; <b>Keys</b>: <code>1</code> Top, <code>2</code> Base, <code>Z</code> Undo, <code>F</code> Zoom BBox, <code>R</code> Reset, <code>&larr;/&rarr;</code> Prev/Next.
      </div>
      <div class="meta" id="saveStatus" style="margin-top:8px; color:#38bdf8;">Ready</div>
    </div>
  </aside>
</div>
<script>
let items = [];
let annotations = {};
let currentIdx = 0;
let mode = "top";
let img = new Image();
let imgLoaded = false;
let scale = 1.0, offsetX = 0, offsetY = 0;
let dragging = false, dragStartX = 0, dragStartY = 0, startOffX = 0, startOffY = 0;
let historyStack = [];

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const wrap = document.getElementById("canvasWrap");

function resizeCanvas() {
  canvas.width = wrap.clientWidth;
  canvas.height = wrap.clientHeight;
  draw();
}
window.addEventListener("resize", resizeCanvas);

async function init() {
  const resp = await fetch("/api/state");
  const data = await resp.json();
  items = data.items || [];
  annotations = data.annotations || {};
  const firstUnfinished = items.findIndex(it => {
    const a = annotations[it.observation_id];
    return !a || (a.status !== "annotated" && a.status !== "skipped");
  });
  currentIdx = firstUnfinished >= 0 ? firstUnfinished : 0;
  resizeCanvas();
  loadCurrent();
}

function getAnn(obsId) {
  return annotations[obsId] || null;
}

function loadCurrent() {
  if (!items.length) return;
  const it = items[currentIdx];
  historyStack = [];
  imgLoaded = false;
  img = new Image();
  img.onload = () => {
    imgLoaded = true;
    fitBbox();
  };
  img.src = "/frame/" + encodeURIComponent(it.observation_id);
  const ann = getAnn(it.observation_id);
  mode = (ann && ann.top_u_px !== "" && ann.top_u_px !== null && (ann.base_u_px === "" || ann.base_u_px === null)) ? "base" : "top";
  document.getElementById("notesInput").value = (ann && ann.notes) ? ann.notes : "";
  if (ann && ann.skip_reason) {
    document.getElementById("skipReasonSelect").value = ann.skip_reason;
  }
  updateUI();
}

function resetView() {
  if (!imgLoaded) return;
  const sx = canvas.width / img.width;
  const sy = canvas.height / img.height;
  scale = Math.min(sx, sy) * 0.96;
  offsetX = (canvas.width - img.width * scale) * 0.5;
  offsetY = (canvas.height - img.height * scale) * 0.5;
  draw();
}

function fitBbox() {
  if (!imgLoaded || !items.length) return;
  const it = items[currentIdx];
  const bw = Math.max(40, Number(it.bbox_x2) - Number(it.bbox_x1));
  const bh = Math.max(80, Number(it.bbox_y2) - Number(it.bbox_y1));
  const padW = bw * 1.4, padH = bh * 0.45;
  const rx1 = Math.max(0, Number(it.bbox_x1) - padW);
  const ry1 = Math.max(0, Number(it.bbox_y1) - padH);
  const rx2 = Math.min(img.width, Number(it.bbox_x2) + padW);
  const ry2 = Math.min(img.height, Number(it.bbox_y2) + padH);
  const rw = Math.max(50, rx2 - rx1), rh = Math.max(50, ry2 - ry1);
  scale = Math.min(canvas.width / rw, canvas.height / rh) * 0.92;
  const cx = 0.5 * (rx1 + rx2), cy = 0.5 * (ry1 + ry2);
  offsetX = canvas.width * 0.5 - cx * scale;
  offsetY = canvas.height * 0.5 - cy * scale;
  draw();
}

function screenToImage(sx, sy) {
  return [(sx - offsetX) / scale, (sy - offsetY) / scale];
}

function imageToScreen(ix, iy) {
  return [ix * scale + offsetX, iy * scale + offsetY];
}

function draw() {
  ctx.fillStyle = "#020617";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!imgLoaded || !items.length) return;
  const it = items[currentIdx];
  ctx.save();
  ctx.translate(offsetX, offsetY);
  ctx.scale(scale, scale);
  ctx.imageSmoothingEnabled = scale < 2.0;
  ctx.drawImage(img, 0, 0);

  // Highlight RT-DETR bounding box
  const bx1 = Number(it.bbox_x1), by1 = Number(it.bbox_y1);
  const bx2 = Number(it.bbox_x2), by2 = Number(it.bbox_y2);
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = Math.max(1.5 / scale, 1.0);
  ctx.setLineDash([6 / scale, 4 / scale]);
  ctx.strokeRect(bx1, by1, bx2 - bx1, by2 - by1);
  ctx.setLineDash([]);

  const ann = getAnn(it.observation_id);
  const hasTop = ann && ann.top_u_px !== "" && ann.top_u_px !== null;
  const hasBase = ann && ann.base_u_px !== "" && ann.base_u_px !== null;
  if (hasTop && hasBase) {
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = Math.max(2.2 / scale, 1.2);
    ctx.beginPath();
    ctx.moveTo(Number(ann.top_u_px), Number(ann.top_v_px));
    ctx.lineTo(Number(ann.base_u_px), Number(ann.base_v_px));
    ctx.stroke();
  }
  const r = Math.max(5 / scale, 3.0);
  if (hasTop) {
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(Number(ann.top_u_px), Number(ann.top_v_px), r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#052e16";
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
  }
  if (hasBase) {
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(Number(ann.base_u_px), Number(ann.base_v_px), r, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#450a0a";
    ctx.lineWidth = 1.5 / scale;
    ctx.stroke();
  }
  ctx.restore();
}

function updateUI() {
  if (!items.length) return;
  const it = items[currentIdx];
  const ann = getAnn(it.observation_id);
  const doneCount = items.filter(x => {
    const a = annotations[x.observation_id];
    return a && (a.status === "annotated" || a.status === "skipped");
  }).length;
  document.getElementById("headerMeta").textContent =
    `[${currentIdx + 1}/${items.length}] ${it.observation_id} | ${it.survey_name} / ${it.asset_code}`;
  document.getElementById("progressTxt").textContent = `${doneCount} / ${items.length}`;
  document.getElementById("surveyTxt").textContent = it.survey_name;
  document.getElementById("assetTxt").textContent = `${it.asset_code} (${it.pole_category || "unknown"})`;
  document.getElementById("frameTxt").textContent = `gf#${it.frame_index} | pitch ${it.gimbal_pitch_deg}°`;
  document.getElementById("focalTxt").textContent = `${it.focal_length_35mm_equiv}mm (${it.dzoom_ratio}x)`;
  document.getElementById("altTxt").textContent = `${it.relative_altitude_m} m`;

  const st = ann ? ann.status : "pending";
  const badge = document.getElementById("statusBadge");
  badge.textContent = st;
  badge.className = "badge " + (st === "annotated" ? "annotated" : st === "skipped" ? "skipped" : "pending");

  const hasTop = ann && ann.top_u_px !== "" && ann.top_u_px !== null;
  const hasBase = ann && ann.base_u_px !== "" && ann.base_u_px !== null;
  document.getElementById("topPxTxt").textContent = hasTop ? `(${Number(ann.top_u_px).toFixed(1)}, ${Number(ann.top_v_px).toFixed(1)})` : "-";
  document.getElementById("basePxTxt").textContent = hasBase ? `(${Number(ann.base_u_px).toFixed(1)}, ${Number(ann.base_v_px).toFixed(1)})` : "-";
  document.getElementById("spanPxTxt").textContent = (hasTop && hasBase)
    ? `${Math.hypot(ann.top_u_px - ann.base_u_px, ann.top_v_px - ann.base_v_px).toFixed(1)} px`
    : "-";

  document.getElementById("modeTopBtn").className = mode === "top" ? "active" : "";
  document.getElementById("modeBaseBtn").className = mode === "base" ? "active" : "";
  document.getElementById("modePanBtn").className = mode === "pan" ? "active" : "";
  draw();
}

async function saveAnnotation(payload) {
  document.getElementById("saveStatus").textContent = "Saving...";
  const resp = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const res = await resp.json();
  annotations[payload.observation_id] = res.record;
  document.getElementById("saveStatus").textContent = `Saved (${res.record.status}) at ${new Date().toLocaleTimeString()}`;
  updateUI();
}

canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {
  if (!imgLoaded || !items.length) return;
  if (e.button === 2 || e.button === 1 || mode === "pan") {
    dragging = true;
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    startOffX = offsetX;
    startOffY = offsetY;
    return;
  }
  if (e.button === 0) {
    const rect = canvas.getBoundingClientRect();
    const [iu, iv] = screenToImage(e.clientX - rect.left, e.clientY - rect.top);
    if (iu < 0 || iv < 0 || iu > img.width || iv > img.height) return;
    const it = items[currentIdx];
    const prev = getAnn(it.observation_id) ? { ...getAnn(it.observation_id) } : null;
    historyStack.push(prev);
    const next = {
      observation_id: it.observation_id,
      top_u_px: prev ? prev.top_u_px : "",
      top_v_px: prev ? prev.top_v_px : "",
      base_u_px: prev ? prev.base_u_px : "",
      base_v_px: prev ? prev.base_v_px : "",
      skip_reason: "",
      notes: document.getElementById("notesInput").value || "",
    };
    if (mode === "top") {
      next.top_u_px = Number(iu.toFixed(2));
      next.top_v_px = Number(iv.toFixed(2));
      if (next.base_u_px === "" || next.base_u_px === null) mode = "base";
    } else {
      next.base_u_px = Number(iu.toFixed(2));
      next.base_v_px = Number(iv.toFixed(2));
    }
    const both = (next.top_u_px !== "" && next.top_u_px !== null && next.base_u_px !== "" && next.base_u_px !== null);
    next.status = both ? "annotated" : "partial";
    void saveAnnotation(next);
  }
});

window.addEventListener("mousemove", e => {
  if (!dragging) return;
  offsetX = startOffX + (e.clientX - dragStartX);
  offsetY = startOffY + (e.clientY - dragStartY);
  draw();
});
window.addEventListener("mouseup", () => { dragging = false; });

canvas.addEventListener("wheel", e => {
  e.preventDefault();
  if (!imgLoaded) return;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  const newScale = Math.max(0.2, Math.min(24.0, scale * factor));
  offsetX = mx - (mx - offsetX) * (newScale / scale);
  offsetY = my - (my - offsetY) * (newScale / scale);
  scale = newScale;
  draw();
}, { passive: false });

document.getElementById("modeTopBtn").onclick = () => { mode = "top"; updateUI(); };
document.getElementById("modeBaseBtn").onclick = () => { mode = "base"; updateUI(); };
document.getElementById("modePanBtn").onclick = () => { mode = "pan"; updateUI(); };
document.getElementById("zoomInBtn").onclick = () => { scale = Math.min(24, scale * 1.25); draw(); };
document.getElementById("zoomOutBtn").onclick = () => { scale = Math.max(0.2, scale / 1.25); draw(); };
document.getElementById("fitBboxBtn").onclick = fitBbox;
document.getElementById("resetViewBtn").onclick = resetView;
document.getElementById("prevBtn").onclick = () => { currentIdx = (currentIdx - 1 + items.length) % items.length; loadCurrent(); };
document.getElementById("nextBtn").onclick = () => { currentIdx = (currentIdx + 1) % items.length; loadCurrent(); };
document.getElementById("nextUnfinishedBtn").onclick = () => {
  for (let off = 1; off <= items.length; off++) {
    const idx = (currentIdx + off) % items.length;
    const a = annotations[items[idx].observation_id];
    if (!a || (a.status !== "annotated" && a.status !== "skipped")) {
      currentIdx = idx; loadCurrent(); return;
    }
  }
};
document.getElementById("undoBtn").onclick = () => {
  const it = items[currentIdx];
  const prev = historyStack.pop();
  if (!prev) return;
  void saveAnnotation(prev);
};
document.getElementById("clearBtn").onclick = () => {
  const it = items[currentIdx];
  historyStack.push(getAnn(it.observation_id));
  mode = "top";
  void saveAnnotation({
    observation_id: it.observation_id,
    status: "pending",
    skip_reason: "",
    top_u_px: "", top_v_px: "", base_u_px: "", base_v_px: "",
    notes: document.getElementById("notesInput").value || "",
  });
};
document.getElementById("skipBtn").onclick = async () => {
  const it = items[currentIdx];
  await saveAnnotation({
    observation_id: it.observation_id,
    status: "skipped",
    skip_reason: document.getElementById("skipReasonSelect").value,
    top_u_px: "", top_v_px: "", base_u_px: "", base_v_px: "",
    notes: document.getElementById("notesInput").value || "",
  });
  currentIdx = (currentIdx + 1) % items.length;
  loadCurrent();
};
document.getElementById("saveNotesBtn").onclick = () => {
  const it = items[currentIdx];
  const prev = getAnn(it.observation_id) || { observation_id: it.observation_id, status: "pending", skip_reason: "", top_u_px: "", top_v_px: "", base_u_px: "", base_v_px: "" };
  void saveAnnotation({ ...prev, notes: document.getElementById("notesInput").value || "" });
};
window.addEventListener("keydown", e => {
  if (document.activeElement.tagName === "INPUT" || document.activeElement.tagName === "SELECT") return;
  if (e.key === "1") { mode = "top"; updateUI(); }
  else if (e.key === "2") { mode = "base"; updateUI(); }
  else if (e.key.toLowerCase() === "z") document.getElementById("undoBtn").click();
  else if (e.key.toLowerCase() === "f") fitBbox();
  else if (e.key.toLowerCase() === "r") resetView();
  else if (e.key === "ArrowLeft") document.getElementById("prevBtn").click();
  else if (e.key === "ArrowRight") document.getElementById("nextBtn").click();
});

init();
</script>
</body>
</html>
"""


class AnnotationStore:
    """Thread-safe CSV persistence for manual pole top/base endpoint annotations."""

    def __init__(self, selection_csv: Path, annotations_csv: Path) -> None:
        self.selection_csv = selection_csv
        self.annotations_csv = annotations_csv
        self._lock = threading.Lock()
        self.items: list[dict[str, str]] = []
        self.items_by_id: dict[str, dict[str, str]] = {}
        self.annotations: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.selection_csv.is_file():
            with self.selection_csv.open("r", encoding="utf-8", newline="") as fh:
                self.items = list(csv.DictReader(fh))
                self.items_by_id = {row["observation_id"]: row for row in self.items}

        if self.annotations_csv.is_file():
            with self.annotations_csv.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    oid = row.get("observation_id")
                    if oid:
                        self.annotations[oid] = dict(row)
        else:
            self._write_csv()

    def _write_csv(self) -> None:
        self.annotations_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.annotations_csv.with_suffix(".tmp.csv")
        rows: list[dict[str, Any]] = []
        for it in self.items:
            oid = it["observation_id"]
            existing = self.annotations.get(oid)
            if existing is not None:
                rows.append({col: existing.get(col, "") for col in ANNOTATION_COLUMNS})
            else:
                rows.append(
                    {
                        "observation_id": oid,
                        "survey_id": it.get("survey_id", ""),
                        "survey_name": it.get("survey_name", ""),
                        "asset_id": it.get("asset_id", ""),
                        "asset_code": it.get("asset_code", ""),
                        "frame_index": it.get("frame_index", ""),
                        "source_frame_index": it.get("source_frame_index", ""),
                        "frame_timestamp": it.get("recording_timestamp") or it.get("playback_timestamp", ""),
                        "source_video": it.get("source_video", ""),
                        "extracted_frame_path": it.get("extracted_frame_path", ""),
                        "image_width": it.get("image_width", ""),
                        "image_height": it.get("image_height", ""),
                        "status": "pending",
                        "skip_reason": "",
                        "top_u_px": "",
                        "top_v_px": "",
                        "base_u_px": "",
                        "base_v_px": "",
                        "annotated_at_utc": "",
                        "notes": "",
                    }
                )
        with tmp.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ANNOTATION_COLUMNS)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(self.annotations_csv)

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        oid = str(payload.get("observation_id") or "")
        if oid not in self.items_by_id:
            raise KeyError(f"Unknown observation_id: {oid}")
        it = self.items_by_id[oid]
        with self._lock:
            record = {
                "observation_id": oid,
                "survey_id": it.get("survey_id", ""),
                "survey_name": it.get("survey_name", ""),
                "asset_id": it.get("asset_id", ""),
                "asset_code": it.get("asset_code", ""),
                "frame_index": it.get("frame_index", ""),
                "source_frame_index": it.get("source_frame_index", ""),
                "frame_timestamp": it.get("recording_timestamp") or it.get("playback_timestamp", ""),
                "source_video": it.get("source_video", ""),
                "extracted_frame_path": it.get("extracted_frame_path", ""),
                "image_width": it.get("image_width", ""),
                "image_height": it.get("image_height", ""),
                "status": str(payload.get("status") or "pending"),
                "skip_reason": str(payload.get("skip_reason") or ""),
                "top_u_px": payload.get("top_u_px", ""),
                "top_v_px": payload.get("top_v_px", ""),
                "base_u_px": payload.get("base_u_px", ""),
                "base_v_px": payload.get("base_v_px", ""),
                "annotated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "notes": str(payload.get("notes") or ""),
            }
            self.annotations[oid] = record
            self._write_csv()
            return record


def build_handler(store: AnnotationStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                self._send_json(200, {"items": store.items, "annotations": store.annotations})
                return
            if parsed.path.startswith("/frame/"):
                oid = parsed.path.removeprefix("/frame/")
                from urllib.parse import unquote
                oid = unquote(oid)
                it = store.items_by_id.get(oid)
                if not it:
                    self.send_error(404, "Observation not found")
                    return
                fp = Path(it["extracted_frame_path"])
                if not fp.is_file():
                    self.send_error(404, f"Frame missing: {html.escape(str(fp))}")
                    return
                ctype, _ = mimetypes.guess_type(fp.name)
                raw = fp.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "image/png")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/save":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw.decode("utf-8"))
                    record = store.save(payload)
                    self._send_json(200, {"saved": True, "record": record})
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                return
            self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch lightweight pole endpoint annotator.")
    parser.add_argument(
        "--selection",
        default="reports/height_estimation/selected_measurement_observations.csv",
    )
    parser.add_argument(
        "--annotations",
        default="reports/height_estimation/pole_endpoint_annotations.csv",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    store = AnnotationStore(Path(args.selection), Path(args.annotations))
    server = ThreadingHTTPServer((args.host, args.port), build_handler(store))
    url = f"http://{args.host}:{args.port}/"
    print(f"Loaded {len(store.items)} observations. Saving annotations to {args.annotations}")
    print(f"Pole Endpoint Annotator listening at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nAnnotator stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
