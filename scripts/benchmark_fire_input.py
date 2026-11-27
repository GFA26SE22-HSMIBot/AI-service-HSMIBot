#!/usr/bin/env python3
"""Offline fire input-size matrix. Does not change production.

Runs letterbox detect on fixed ONNX packs available on disk. Native / dynamic
inputs are reported NOT_RUN when the loaded model is fixed-shape.

Example:
  python scripts/benchmark_fire_input.py --frames ./bench_frames --seconds 45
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
    paths = sorted(list(folder.glob("*.jpg")) + list(folder.glob("*.jpeg")) + list(folder.glob("*.png")))
    if not paths:
        raise SystemExit(f"no images in {folder}")
    return [p.read_bytes() for p in paths]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=45.0)
    parser.add_argument("--warmup", type=float, default=10.0)
    parser.add_argument(
        "--cases",
        default="640:fire_smoke_yolov8n.onnx,320:fire_smoke_yolov8n_320.onnx",
        help="Comma list size:filename (letterbox). Native skipped unless --try-native.",
    )
    parser.add_argument("--try-native", action="store_true", help="Attempt native mode on each model")
    parser.add_argument("--conf", type=float, default=0.1, help="Hold confidence constant across cases")
    args = parser.parse_args()

    frames = _load_jpegs(args.frames)
    from app.config import Settings
    from app.fire import FireSmokeEngine

    results: list[dict] = []
    for spec in [s.strip() for s in args.cases.split(",") if s.strip()]:
        size_s, _, filename = spec.partition(":")
        size = int(size_s)
        settings = Settings(
            _env_file=None,
            live_fire_confidence_threshold=args.conf,
            fire_confidence_threshold=args.conf,
            live_fire_model_filename=filename,
            fire_model_filename=filename,
        )
        engine = FireSmokeEngine(settings)
        try:
            engine.load(model_filename=filename)
        except Exception as exc:  # noqa: BLE001
            results.append({
                "case": spec,
                "tag": "NOT_RUN",
                "reason": f"load_failed:{type(exc).__name__}:{exc}",
            })
            continue

        modes = ["letterbox"]
        if args.try_native:
            modes.append("native")

        for mode in modes:
            if mode == "native" and not engine.supports_native:
                results.append({
                    "case": f"{spec}:{mode}",
                    "tag": "NOT_RUN",
                    "reason": f"model_fixed_hw={engine._fixed_hw}",
                    "dynamic": engine._input_dynamic,
                })
                continue
            if mode == "letterbox" and engine._fixed_hw and engine._fixed_hw != (size, size):
                results.append({
                    "case": f"{spec}:{mode}",
                    "tag": "NOT_RUN",
                    "reason": f"fixed_hw={engine._fixed_hw} incompatible with letterbox {size}",
                })
                continue

            lat: list[float] = []
            hits = 0
            frames_done = 0

            def one(jpeg: bytes) -> None:
                nonlocal hits
                t0 = time.perf_counter()
                dets, _stats = engine.detect(jpeg, input_size=size, input_mode=mode)
                lat.append((time.perf_counter() - t0) * 1000)
                hits += sum(1 for d in dets if d.label.lower() == "fire")

            warm_deadline = time.perf_counter() + max(0.0, args.warmup)
            i = 0
            while time.perf_counter() < warm_deadline:
                one(frames[i % len(frames)])
                i += 1
            lat.clear()
            hits = 0
            started = time.perf_counter()
            deadline = started + max(1.0, args.seconds)
            i = 0
            while time.perf_counter() < deadline:
                one(frames[i % len(frames)])
                frames_done += 1
                i += 1
            elapsed = time.perf_counter() - started
            results.append({
                "case": f"{filename}:{mode}:{size}",
                "tag": "MEASURED",
                "filename": filename,
                "mode": mode,
                "input_size": size,
                "dynamic": engine._input_dynamic,
                "fixed_hw": list(engine._fixed_hw) if engine._fixed_hw else None,
                "conf": args.conf,
                "elapsed_sec": round(elapsed, 2),
                "frames_processed": frames_done,
                "achieved_fps": round(frames_done / elapsed, 3) if elapsed > 0 else 0.0,
                "fire_hits_total": hits,
                "latency_ms": {
                    "n": len(lat),
                    "mean": round(statistics.fmean(lat), 2) if lat else None,
                    "p50": round(_percentile(lat, 50) or 0.0, 2) if lat else None,
                    "p95": round(_percentile(lat, 95) or 0.0, 2) if lat else None,
                },
                "frame_count_on_disk": len(frames),
            })

    # Always record unavailable candidates explicitly.
    results.append({
        "case": "416:letterbox",
        "tag": "NOT_RUN",
        "reason": "no fire_smoke_yolov8n_416.onnx on disk; fixed packs are 640 and 320 only",
    })
    results.append({
        "case": "640x416:native",
        "tag": "NOT_RUN",
        "reason": "production ONNX is fixed 640x640; needs dynamic export before native pad bench",
    })

    print(json.dumps({"tag": "MEASURED", "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
