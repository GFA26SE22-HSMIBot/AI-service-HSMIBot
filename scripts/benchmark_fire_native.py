#!/usr/bin/env python3
"""Compare letterbox-640 vs native pad-only fire/smoke inference on a fixed frame set.

Does NOT change production defaults. Requires a captured frame folder from the robot
stream (same JPEG quality under test). If frames are missing, exit with a clear message
— never invent metrics.

Outputs CSV rows: mode, srcWxH, tensorWxH, scale, pad, n_dets, max_conf, infer_ms, rss_mb.

Example:
  python scripts/benchmark_fire_native.py \\
    --frames ./captured_frames \\
    --model-root /app \\
    --letterbox-model fire_smoke_yolov8n.onnx \\
    --native-model fire_smoke_yolov8n_dyn.onnx \\
    --out /tmp/hsmibot-fire-native-bench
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
from app.fire import FireSmokeEngine  # noqa: E402
from app.resource_stats import ResourceMonitor  # noqa: E402


def _frames(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def _run_mode(
    *,
    name: str,
    engine: FireSmokeEngine,
    frames: list[Path],
    input_mode: str,
    input_size: int,
    conf: float,
    monitor: ResourceMonitor,
) -> list[dict]:
    rows: list[dict] = []
    for path in frames:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        src_h, src_w = bgr.shape[:2]
        t0 = time.perf_counter()
        out = engine.detect_frame(
            bgr, input_size=input_size, input_mode=input_mode, return_stats=True
        )
        infer_ms = (time.perf_counter() - t0) * 1000.0
        res = monitor.sample()
        if isinstance(out, tuple):
            dets_all, stats = out
        else:
            dets_all, stats = out, None
        dets = [d for d in (dets_all or []) if float(d.confidence) >= conf]
        max_conf = max((float(d.confidence) for d in dets), default=0.0)
        rows.append(
            {
                "mode": name,
                "frame": path.name,
                "src_w": src_w,
                "src_h": src_h,
                "tensor_w": getattr(stats, "tensor_width", "") if stats else "",
                "tensor_h": getattr(stats, "tensor_height", "") if stats else "",
                "scale": getattr(stats, "scale", "") if stats else "",
                "pad_x": getattr(stats, "pad_x", "") if stats else "",
                "pad_y": getattr(stats, "pad_y", "") if stats else "",
                "input_mode": getattr(stats, "input_mode", input_mode) if stats else input_mode,
                "n_dets": len(dets),
                "max_conf": f"{max_conf:.4f}",
                "labels": ",".join(sorted({d.label for d in dets})),
                "infer_ms": f"{infer_ms:.1f}",
                "rss_mb": f"{getattr(res, 'rss_mb', getattr(res, 'rss_mib', 0)):.1f}",
            }
        )
    return rows


def _run_tiles(
    *,
    name: str,
    engine: FireSmokeEngine,
    frames: list[Path],
    conf: float,
    monitor: ResourceMonitor,
    overlap: float = 0.1,
) -> list[dict]:
    """2×2 crops with overlap; merge max conf. Staging-only — do not promote without FP review."""
    rows: list[dict] = []
    for path in frames:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        src_h, src_w = bgr.shape[:2]
        ox = int(src_w * overlap / 2)
        oy = int(src_h * overlap / 2)
        mid_x, mid_y = src_w // 2, src_h // 2
        crops = [
            (0, 0, mid_x + ox, mid_y + oy),
            (mid_x - ox, 0, src_w, mid_y + oy),
            (0, mid_y - oy, mid_x + ox, src_h),
            (mid_x - ox, mid_y - oy, src_w, src_h),
        ]
        t0 = time.perf_counter()
        kept_conf: list[float] = []
        kept_labels: set[str] = set()
        for x1, y1, x2, y2 in crops:
            tile = bgr[y1:y2, x1:x2]
            if tile.size == 0:
                continue
            out = engine.detect_frame(tile, input_size=640, input_mode="letterbox", return_stats=False)
            dets = out[0] if isinstance(out, tuple) else out
            for d in dets or []:
                score = float(d.confidence)
                if score < conf:
                    continue
                kept_conf.append(score)
                kept_labels.add(str(d.label))
        infer_ms = (time.perf_counter() - t0) * 1000.0
        res = monitor.sample()
        max_conf = max(kept_conf, default=0.0)
        rows.append(
            {
                "mode": name,
                "frame": path.name,
                "src_w": src_w,
                "src_h": src_h,
                "tensor_w": "",
                "tensor_h": "",
                "scale": "",
                "pad_x": "",
                "pad_y": "",
                "input_mode": "tiles_2x2",
                "n_dets": len(kept_conf),
                "max_conf": f"{max_conf:.4f}",
                "labels": ",".join(sorted(kept_labels)),
                "infer_ms": f"{infer_ms:.1f}",
                "rss_mb": f"{getattr(res, 'rss_mb', getattr(res, 'rss_mib', 0)):.1f}",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, default=ROOT)
    parser.add_argument("--letterbox-model", default="fire_smoke_yolov8n.onnx")
    parser.add_argument("--native-model", default="fire_smoke_yolov8n_dyn.onnx")
    parser.add_argument("--out", type=Path, default=Path("/tmp/hsmibot-fire-native-bench"))
    parser.add_argument("--conf", type=float, default=0.1,
                        help="Score floor matching LIVE_FIRE_CONFIDENCE_THRESHOLD (prod 0.1)")
    parser.add_argument("--providers", default="CPUExecutionProvider")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--tiles", action="store_true",
                        help="Also run 2×2 SAHI-style crops (letterbox engine per tile)")
    args = parser.parse_args()

    if not args.frames.is_dir():
        print(f"ERROR: frame folder missing: {args.frames}", file=sys.stderr)
        print("Capture MJPEG frames from the robot first; do not invent bench numbers.", file=sys.stderr)
        return 2
    frames = _frames(args.frames)
    if not frames:
        print(f"ERROR: no images in {args.frames}", file=sys.stderr)
        print("Insufficient data — report 'chưa đủ dữ liệu' rather than fabricating metrics.", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    monitor = ResourceMonitor()
    all_rows: list[dict] = []

    letterbox_settings = Settings(
        model_root=str(args.model_root),
        fire_model_filename=args.letterbox_model,
        providers=args.providers,
        live_fire_input_size=640,
        live_fire_input_mode="letterbox",
    )
    letterbox = FireSmokeEngine(letterbox_settings)
    print(f"[letterbox] load {args.letterbox_model}")
    letterbox.load()
    all_rows.extend(
        _run_mode(
            name="letterbox640",
            engine=letterbox,
            frames=frames,
            input_mode="letterbox",
            input_size=640,
            conf=args.conf,
            monitor=monitor,
        )
    )

    if args.tiles:
        all_rows.extend(
            _run_tiles(
                name="tiles_2x2",
                engine=letterbox,
                frames=frames,
                conf=args.conf,
                monitor=monitor,
            )
        )

    if not args.skip_native:
        native_path = Path(args.model_root) / "models" / "fire_smoke" / args.native_model
        if not native_path.is_file():
            # Also accept model_root as models parent or flat path.
            alt = Path(args.model_root) / args.native_model
            if alt.is_file():
                native_path = alt
            else:
                print(
                    f"WARN: native model not found ({args.native_model}); "
                    "skipping native arm. Export via scripts/setup_fire_model.py",
                    file=sys.stderr,
                )
                native_path = None
        if native_path is not None:
            native_settings = Settings(
                model_root=str(args.model_root),
                fire_model_filename=args.native_model,
                providers=args.providers,
                live_fire_input_size=0,
                live_fire_input_mode="native",
                live_fire_native_pipeline=True,
            )
            native = FireSmokeEngine(native_settings)
            print(f"[native] load {args.native_model}")
            native.load()
            if not native.supports_native:
                print(
                    "ERROR: loaded ONNX is not dynamic; refusing silent 320 fallback.",
                    file=sys.stderr,
                )
                return 3
            all_rows.extend(
                _run_mode(
                    name="native_pad",
                    engine=native,
                    frames=frames,
                    input_mode="native",
                    input_size=0,
                    conf=args.conf,
                    monitor=monitor,
                )
            )

    csv_path = args.out / "fire_native_bench.csv"
    fieldnames = list(all_rows[0].keys()) if all_rows else [
        "mode", "frame", "src_w", "src_h", "n_dets", "max_conf", "infer_ms"
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows → {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
