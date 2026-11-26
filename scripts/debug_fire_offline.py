#!/usr/bin/env python3
"""Offline Fire AI A/B: same frame set, vary threshold / input size / optional ROI.

Does NOT change production settings. Writes a CSV + optional annotated JPEGs under
an output directory. Run from AI-service root (or any cwd with models available).

Example:
  python scripts/debug_fire_offline.py \\
    --frames /path/to/frames \\
    --model-root /app \\
    --model-file fire_smoke_yolov8n_320.onnx \\
    --conf 0.25,0.35,0.45 \\
    --input-size 320,640 \\
    --out /tmp/hsmibot-fire-offline
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

# Allow `python scripts/...` without installing the package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.fire import FireSmokeEngine  # noqa: E402


def _parse_floats(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _list_frames(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def _crop_roi(frame, roi: tuple[float, float, float, float] | None):
    if roi is None:
        return frame, (0, 0)
    h, w = frame.shape[:2]
    x1 = int(max(0, min(w, roi[0] * w)))
    y1 = int(max(0, min(h, roi[1] * h)))
    x2 = int(max(0, min(w, roi[2] * w)))
    y2 = int(max(0, min(h, roi[3] * h)))
    if x2 <= x1 or y2 <= y1:
        return frame, (0, 0)
    return frame[y1:y2, x1:x2].copy(), (x1, y1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Fire threshold / size / ROI comparison")
    parser.add_argument("--frames", required=True, type=Path, help="Directory of JPEG/PNG frames")
    parser.add_argument("--model-root", default=".", help="Root containing models/<name>/")
    parser.add_argument("--model-name", default="fire_smoke")
    parser.add_argument("--model-file", default="fire_smoke_yolov8n_320.onnx")
    parser.add_argument("--conf", default="0.25,0.35,0.45", help="Comma-separated conf thresholds")
    parser.add_argument("--iou", default="0.45", help="Comma-separated IoU thresholds")
    parser.add_argument("--input-size", default="320,640", help="Comma-separated letterbox sizes")
    parser.add_argument(
        "--roi",
        default="",
        help="Optional normalized crop x1,y1,x2,y2 (e.g. 0.2,0.2,0.8,0.8). Empty = full frame.",
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/hsmibot-fire-offline"))
    parser.add_argument("--save-annotated", action="store_true")
    parser.add_argument("--alert-labels", default="fire", help="Comma-separated labels that count as hits")
    args = parser.parse_args()

    frames = _list_frames(args.frames)
    if not frames:
        print(f"No frames in {args.frames}", file=sys.stderr)
        return 2

    roi = None
    if args.roi.strip():
        parts = [float(p) for p in args.roi.split(",")]
        if len(parts) != 4:
            print("--roi needs 4 floats", file=sys.stderr)
            return 2
        roi = (parts[0], parts[1], parts[2], parts[3])

    alert_labels = {p.strip().lower() for p in args.alert_labels.split(",") if p.strip()} or {"fire"}
    settings = Settings(
        fire_enabled=True,
        fire_model_root=str(args.model_root),
        fire_model_name=args.model_name,
        fire_model_filename=args.model_file,
        fire_debug=False,
        fire_confidence_threshold=0.35,
        fire_iou_threshold=0.45,
        fire_input_size=320,
    )
    engine = FireSmokeEngine(settings)
    engine.load(args.model_file)

    args.out.mkdir(parents=True, exist_ok=True)
    csv_path = args.out / "fire_offline_results.csv"
    confs = _parse_floats(args.conf)
    ious = _parse_floats(args.iou)
    sizes = _parse_ints(args.input_size)

    rows = []
    for path in frames:
        frame = cv2.imread(str(path))
        if frame is None:
            print(f"skip unreadable {path.name}", file=sys.stderr)
            continue
        cropped, (ox, oy) = _crop_roi(frame, roi)
        for size in sizes:
            for conf in confs:
                for iou in ious:
                    dets, (w, h), stats = engine.detect_frame(
                        cropped,
                        input_size=size,
                        conf_threshold=conf,
                        iou_threshold=iou,
                        return_stats=True,
                    )
                    # Shift boxes back to full-frame coords when ROI was used.
                    shifted = []
                    for d in dets:
                        x1, y1, x2, y2 = d.bbox
                        shifted.append(type(d)(
                            d.label, d.class_id, d.confidence,
                            (x1 + ox, y1 + oy, x2 + ox, y2 + oy),
                        ))
                    fire_hits = [d for d in shifted if d.label.lower() in alert_labels]
                    rows.append({
                        "file": path.name,
                        "orig_w": frame.shape[1],
                        "orig_h": frame.shape[0],
                        "roi": args.roi or "full",
                        "input_size": size,
                        "conf": conf,
                        "iou": iou,
                        "raw_candidates": stats.raw_candidates,
                        "after_conf": stats.after_conf,
                        "after_nms": stats.after_nms,
                        "fire_hits": len(fire_hits),
                        "all_dets": len(shifted),
                        "best_label": fire_hits[0].label if fire_hits else "",
                        "best_conf": fire_hits[0].confidence if fire_hits else "",
                        "top_raw": ";".join(f"{a}:{b:.3f}" for a, b in stats.top_raw),
                        "infer_ms": stats.inference_ms,
                        "model": stats.model_name,
                    })
                    if args.save_annotated and shifted:
                        canvas = frame.copy()
                        for d in shifted:
                            x1, y1, x2, y2 = d.bbox
                            color = (0, 0, 255) if d.label.lower() == "fire" else (0, 165, 255)
                            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
                            cv2.putText(
                                canvas, f"{d.label}:{d.confidence:.2f}",
                                (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                            )
                        out_img = args.out / f"{path.stem}_s{size}_c{conf:.2f}_i{iou:.2f}.jpg"
                        cv2.imwrite(str(out_img), canvas)

    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)

    # Summary: which combo maximizes fire_hits without changing the model.
    print(f"Wrote {len(rows)} rows → {csv_path}")
    if rows:
        best = max(rows, key=lambda r: (r["fire_hits"], r["best_conf"] or 0))
        print(
            f"Best combo on this set: input={best['input_size']} conf={best['conf']} "
            f"iou={best['iou']} fire_hits={best['fire_hits']} file={best['file']}"
        )
        # Near-miss: top_raw fire score below production 0.35
        near = [r for r in rows if r["fire_hits"] == 0 and "fire:" in str(r["top_raw"])]
        if near:
            print(f"Near-miss frames (no box after filter, but raw fire score present): {len(near)}")
            for r in near[:10]:
                print(f"  {r['file']} input={r['input_size']} conf={r['conf']} top_raw={r['top_raw']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
