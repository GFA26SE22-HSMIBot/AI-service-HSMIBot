#!/usr/bin/env python3
"""Offline far-range Face + Fire config matrix on one fixed frame set.

Does NOT change production defaults. Writes CSV + optional annotated dumps.
Use after collecting frames from the robot livestream (same JPEG quality as under test).

Face matrix (default):
  min_face ∈ {40,32,24} × min_quality ∈ {0.35,0.30,0.25} × det_size=640

Fire matrix (default):
  input ∈ {320,480,640} × conf ∈ {0.35,0.30,0.25}
  Prefer the matching ONNX: *_320.onnx for 320; fire_smoke_yolov8n.onnx for 480/640.

Example:
  python scripts/benchmark_far_range.py \\
    --frames ./captured_frames \\
    --model-root /app \\
    --out /tmp/hsmibot-far-bench \\
    --face --fire
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.engine import FaceEngine  # noqa: E402
from app.fire import FireSmokeEngine  # noqa: E402
from app.resource_stats import ResourceMonitor  # noqa: E402


def _floats(raw: str) -> list[float]:
    return [float(p.strip()) for p in raw.split(",") if p.strip()]


def _ints(raw: str) -> list[int]:
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _frames(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def run_face(args, frames: list[Path], out: Path) -> Path:
    rows = []
    monitor = ResourceMonitor()
    for det_size in _ints(args.det_size):
        settings = Settings(
            model_root=str(args.model_root),
            model_name=args.face_model_name,
            det_size=det_size,
            min_face_size=40,
            min_quality_score=0.35,
            providers=args.providers,
        )
        engine = FaceEngine(settings)
        print(f"[face] load det_size={det_size}")
        engine.load()
        for path in frames:
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            t0 = time.perf_counter()
            _, faces, _ = engine.detect_frame(bgr, min_face_size=1, return_drops=True)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            res = monitor.sample()
            for min_face in _ints(args.min_face):
                for min_q in _floats(args.min_quality):
                    kept, rejected = [], []
                    for face in faces:
                        x1, y1, x2, y2 = face.bbox
                        size = min(x2 - x1, y2 - y1)
                        q, sharp, size_s, _ = FaceEngine.quality_components(bgr, x1, y1, x2, y2)
                        if size < min_face:
                            rejected.append(("TOO_SMALL", size, face.detection_score, q, sharp, size_s))
                            continue
                        if q < min_q:
                            rejected.append(("LOW_QUALITY", size, face.detection_score, q, sharp, size_s))
                            continue
                        kept.append((size, face.detection_score, q, sharp, size_s))
                    rows.append({
                        "file": path.name,
                        "frame_w": bgr.shape[1],
                        "frame_h": bgr.shape[0],
                        "det_size": det_size,
                        "min_face": min_face,
                        "min_quality": min_q,
                        "scrfd_hits": len(faces),
                        "kept": len(kept),
                        "rejected": len(rejected),
                        "reject_reasons": ";".join(
                            f"{r[0]} size={r[1]} det={r[2]:.3f} q={r[3]:.3f} sharp={r[4]:.3f} size_s={r[5]:.3f}"
                            for r in rejected[:8]
                        ),
                        "kept_detail": ";".join(
                            f"size={k[0]} det={k[1]:.3f} q={k[2]:.3f} sharp={k[3]:.3f} size_s={k[4]:.3f}"
                            for k in kept[:8]
                        ),
                        "infer_ms": round(infer_ms, 2),
                        "cpu_pct": res.cpu_percent,
                        "rss_mb": res.rss_mb,
                    })
    csv_path = out / "face_far_range_matrix.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    # Summary: production vs loosest
    prod = [r for r in rows if r["min_face"] == 40 and abs(r["min_quality"] - 0.35) < 1e-9]
    loose = [r for r in rows if r["min_face"] == min(_ints(args.min_face))
             and abs(r["min_quality"] - min(_floats(args.min_quality))) < 1e-9]
    print(f"[face] wrote {len(rows)} rows → {csv_path}")
    if prod and loose:
        print(
            f"[face] kept total prod(40/0.35)={sum(r['kept'] for r in prod)} "
            f"vs loosest={sum(r['kept'] for r in loose)}"
        )
        filtered = sorted({r["file"] for r in prod if r["scrfd_hits"] > 0 and r["kept"] == 0})
        if filtered:
            print(f"[face] SCRFD hit but prod filters drop: {len(filtered)} files → {filtered[:12]}")
    return csv_path


def run_fire(args, frames: list[Path], out: Path) -> Path:
    rows = []
    monitor = ResourceMonitor()
    # Group by model file so we don't reload every combo.
    model_for_size = {}
    for size in _ints(args.fire_input):
        if size <= 320:
            model_for_size[size] = args.fire_model_320
        else:
            model_for_size[size] = args.fire_model_640

    engines: dict[str, FireSmokeEngine] = {}
    for filename in sorted(set(model_for_size.values())):
        settings = Settings(
            fire_enabled=True,
            fire_model_root=str(args.model_root),
            fire_model_name=args.fire_model_name,
            fire_model_filename=filename,
            fire_confidence_threshold=0.35,
            fire_iou_threshold=0.45,
            fire_input_size=320,
            fire_debug=False,
        )
        engine = FireSmokeEngine(settings)
        print(f"[fire] load {filename}")
        engine.load(filename)
        engines[filename] = engine

    alert = {p.strip().lower() for p in args.alert_labels.split(",") if p.strip()} or {"fire"}
    for path in frames:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        for size in _ints(args.fire_input):
            engine = engines[model_for_size[size]]
            for conf in _floats(args.fire_conf):
                t0 = time.perf_counter()
                dets, (w, h), stats = engine.detect_frame(
                    bgr, input_size=size, conf_threshold=conf, return_stats=True,
                )
                wall_ms = (time.perf_counter() - t0) * 1000.0
                fire_hits = [d for d in dets if d.label.lower() in alert]
                res = monitor.sample()
                rows.append({
                    "file": path.name,
                    "frame_w": bgr.shape[1],
                    "frame_h": bgr.shape[0],
                    "input_size": size,
                    "conf": conf,
                    "model": stats.model_name,
                    "raw_candidates": stats.raw_candidates,
                    "after_conf": stats.after_conf,
                    "after_nms": stats.after_nms,
                    "fire_hits": len(fire_hits),
                    "all_dets": len(dets),
                    "best_label": fire_hits[0].label if fire_hits else "",
                    "best_conf": fire_hits[0].confidence if fire_hits else "",
                    "best_bbox": str(list(fire_hits[0].bbox)) if fire_hits else "",
                    "top_raw": ";".join(f"{a}:{b:.3f}" for a, b in stats.top_raw),
                    "infer_ms": stats.inference_ms,
                    "wall_ms": round(wall_ms, 2),
                    "cpu_pct": res.cpu_percent,
                    "rss_mb": res.rss_mb,
                })
    csv_path = out / "fire_far_range_matrix.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[fire] wrote {len(rows)} rows → {csv_path}")
    baseline = [r for r in rows if r["input_size"] == 320 and abs(r["conf"] - 0.35) < 1e-9]
    candidate = [r for r in rows if r["input_size"] == 640 and abs(r["conf"] - 0.35) < 1e-9]
    if baseline and candidate:
        print(
            f"[fire] fire_hits total 320@0.35={sum(r['fire_hits'] for r in baseline)} "
            f"vs 640@0.35={sum(r['fire_hits'] for r in candidate)}"
        )
        gained = []
        by_file_b = {r["file"]: r for r in baseline}
        for r in candidate:
            b = by_file_b.get(r["file"])
            if b and b["fire_hits"] == 0 and r["fire_hits"] > 0:
                gained.append(r["file"])
        if gained:
            print(f"[fire] frames gained only at 640@0.35: {gained[:15]}")
    return csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Far-range Face/Fire offline config matrix")
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("/tmp/hsmibot-far-bench"))
    parser.add_argument("--model-root", default=".")
    parser.add_argument("--providers", default="CPUExecutionProvider")
    parser.add_argument("--face", action="store_true")
    parser.add_argument("--fire", action="store_true")
    parser.add_argument("--min-face", default="40,32,24")
    parser.add_argument("--min-quality", default="0.35,0.30,0.25")
    parser.add_argument("--det-size", default="640", help="SCRFD edge; keep 640 = native long edge")
    parser.add_argument("--face-model-name", default="antelopev2")
    parser.add_argument("--fire-input", default="320,480,640")
    parser.add_argument("--fire-conf", default="0.35,0.30,0.25")
    parser.add_argument("--fire-model-name", default="fire_smoke")
    parser.add_argument("--fire-model-320", default="fire_smoke_yolov8n_320.onnx")
    parser.add_argument("--fire-model-640", default="fire_smoke_yolov8n.onnx")
    parser.add_argument("--alert-labels", default="fire")
    args = parser.parse_args()
    if not args.face and not args.fire:
        args.face = args.fire = True
    frames = _frames(args.frames)
    if not frames:
        print(f"No frames in {args.frames}", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"frames={len(frames)} out={args.out}")
    if args.face:
        run_face(args, frames, args.out)
    if args.fire:
        run_fire(args, frames, args.out)
    print("Done. Production defaults were NOT modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
