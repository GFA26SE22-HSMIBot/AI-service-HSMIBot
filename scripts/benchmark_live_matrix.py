#!/usr/bin/env python3
"""Offline Face/Fire matrix harness (A–F). Does not call Backend or change production.

Examples:
  # Face detect only (matrix B) on a folder of JPEGs, 60s wall budget
  python scripts/benchmark_live_matrix.py --frames ./bench_frames --mode B --seconds 60

  # Face detect + embed (C)
  python scripts/benchmark_live_matrix.py --frames ./bench_frames --mode C --seconds 90

  # Fire only (D)
  python scripts/benchmark_live_matrix.py --frames ./bench_frames --mode D --seconds 60

Modes:
  A idle sleep (no models) — sanity for harness overhead
  B face detect
  C face detect + embed (first usable face per frame)
  D fire detect
  E face detect + embed + fire
  F same as E (evidence encode optional via --evidence-jpeg)

Warm-up runs before timed window. Prints JSON summary to stdout; no biometric dumps.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def _load_jpegs(folder: Path) -> list[bytes]:
    paths = sorted(
        list(folder.glob("*.jpg"))
        + list(folder.glob("*.jpeg"))
        + list(folder.glob("*.png"))
    )
    if not paths:
        raise SystemExit(f"no images in {folder}")
    blobs: list[bytes] = []
    for path in paths:
        blobs.append(path.read_bytes())
    return blobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Directory of JPEG/PNG frames")
    parser.add_argument("--mode", choices=list("ABCDEF"), required=True)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--warmup", type=float, default=15.0)
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--fire-size", type=int, default=640)
    parser.add_argument("--model-root", type=str, default=None, help="MODEL_ROOT (parent of models/)")
    parser.add_argument("--model-name", type=str, default=None, help="Pack dir under models/")
    parser.add_argument("--detector-filename", type=str, default=None)
    parser.add_argument("--recognizer-filename", type=str, default=None)
    parser.add_argument("--evidence-jpeg", action="store_true", help="Mode F: imencode JPEG cost only")
    parser.add_argument("--max-faces-embed", type=int, default=1, help="Embed at most N faces/frame in C/E/F")
    args = parser.parse_args()

    frames = _load_jpegs(args.frames)
    mode = args.mode.upper()
    need_face = mode in {"B", "C", "E", "F"}
    need_embed = mode in {"C", "E", "F"}
    need_fire = mode in {"D", "E", "F"}

    from app.config import Settings

    overrides: dict = {
        "_env_file": None,
        "det_size": args.det_size,
        "live_fire_input_size": args.fire_size,
        "live_fire_confidence_threshold": 0.1,
    }
    if args.model_root:
        overrides["model_root"] = args.model_root
    if args.model_name:
        overrides["model_name"] = args.model_name
    if args.detector_filename:
        overrides["detector_filename"] = args.detector_filename
    if args.recognizer_filename:
        overrides["recognizer_filename"] = args.recognizer_filename
    settings = Settings(**overrides)

    face_engine = None
    fire_engine = None
    if need_face:
        from app.engine import FaceEngine

        face_engine = FaceEngine(settings)
        face_engine.load()
    if need_fire:
        from app.fire import FireSmokeEngine

        fire_engine = FireSmokeEngine(settings)
        fire_engine.load(model_filename=settings.live_fire_model_filename or settings.fire_model_filename)

    det_ms: list[float] = []
    embed_ms: list[float] = []
    fire_ms: list[float] = []
    evidence_ms: list[float] = []
    faces_total = 0
    fire_hits = 0
    frames_done = 0

    def one_cycle(jpeg: bytes) -> None:
        nonlocal faces_total, fire_hits
        if need_face and face_engine is not None:
            t0 = time.perf_counter()
            frame, faces = face_engine.detect(jpeg)
            det_ms.append((time.perf_counter() - t0) * 1000)
            faces_total += len(faces)
            if need_embed and faces:
                for face in faces[: max(1, args.max_faces_embed)]:
                    t1 = time.perf_counter()
                    face_engine.embed(frame, face)
                    embed_ms.append((time.perf_counter() - t1) * 1000)
        if need_fire and fire_engine is not None:
            t2 = time.perf_counter()
            detections, _ = fire_engine.detect(jpeg, input_size=args.fire_size)
            fire_ms.append((time.perf_counter() - t2) * 1000)
            fire_hits += sum(1 for item in detections if item.label.lower() == "fire")
        if mode == "F" and args.evidence_jpeg:
            import cv2
            import numpy as np

            t3 = time.perf_counter()
            img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            evidence_ms.append((time.perf_counter() - t3) * 1000)

    # Warm-up
    warm_deadline = time.perf_counter() + max(0.0, args.warmup)
    idx = 0
    while time.perf_counter() < warm_deadline:
        if mode == "A":
            time.sleep(0.01)
        else:
            one_cycle(frames[idx % len(frames)])
        idx += 1

    # Reset timers after warm-up
    det_ms.clear()
    embed_ms.clear()
    fire_ms.clear()
    evidence_ms.clear()
    faces_total = 0
    fire_hits = 0
    frames_done = 0

    deadline = time.perf_counter() + max(1.0, args.seconds)
    started = time.perf_counter()
    idx = 0
    while time.perf_counter() < deadline:
        if mode == "A":
            time.sleep(0.01)
        else:
            one_cycle(frames[idx % len(frames)])
        frames_done += 1
        idx += 1
    elapsed = time.perf_counter() - started

    def stats(values: list[float]) -> dict:
        if not values:
            return {"n": 0}
        return {
            "n": len(values),
            "mean_ms": round(statistics.fmean(values), 2),
            "p50_ms": round(_percentile(values, 50) or 0.0, 2),
            "p95_ms": round(_percentile(values, 95) or 0.0, 2),
            "p99_ms": round(_percentile(values, 99) or 0.0, 2),
        }

    summary = {
        "mode": mode,
        "elapsed_sec": round(elapsed, 2),
        "frames_processed": frames_done,
        "achieved_fps": round(frames_done / elapsed, 3) if elapsed > 0 else 0.0,
        "faces_total": faces_total,
        "fire_hits_total": fire_hits,
        "face_detect": stats(det_ms),
        "face_embed": stats(embed_ms),
        "fire_detect": stats(fire_ms),
        "evidence_jpeg": stats(evidence_ms),
        "det_size": args.det_size,
        "fire_size": args.fire_size,
        "frame_count_on_disk": len(frames),
        "tag": "MEASURED",
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
