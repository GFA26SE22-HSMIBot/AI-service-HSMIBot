#!/usr/bin/env python3
"""Offline Face filter A/B: same frames, vary min_face_size / min_quality / det_size.

Does NOT change production settings. Face dumps go under a private out subdir.
Requires InsightFace models under model-root (same pack as production).

Example:
  python scripts/debug_face_offline.py \\
    --frames /path/to/frames \\
    --model-root /app \\
    --min-face 24,40,64 \\
    --min-quality 0.20,0.35,0.50 \\
    --out /tmp/hsmibot-face-offline-private
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.engine import FaceEngine  # noqa: E402


def _parse_floats(raw: str) -> list[float]:
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_ints(raw: str) -> list[int]:
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def _list_frames(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Face size/quality/det_size comparison")
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--model-root", default=".")
    parser.add_argument("--model-name", default="antelopev2")
    parser.add_argument("--det-size", default="640", help="Comma-separated SCRFD input edges")
    parser.add_argument("--min-face", default="24,40,64")
    parser.add_argument("--min-quality", default="0.20,0.35,0.50")
    parser.add_argument("--out", type=Path, default=Path("/tmp/hsmibot-face-offline-private"))
    parser.add_argument("--save-annotated", action="store_true")
    parser.add_argument("--providers", default="CPUExecutionProvider")
    args = parser.parse_args()

    frames = _list_frames(args.frames)
    if not frames:
        print(f"No frames in {args.frames}", file=sys.stderr)
        return 2

    det_sizes = _parse_ints(args.det_size)
    min_faces = _parse_ints(args.min_face)
    min_qualities = _parse_floats(args.min_quality)

    args.out.mkdir(parents=True, exist_ok=True)
    # Mark directory as private dumps (operator should delete after review).
    (args.out / "PRIVATE_FACE_DUMPS.txt").write_text(
        "Temporary face debug dumps. Delete after review. Do not commit or share.\n",
        encoding="utf-8",
    )

    rows = []
    for det_size in det_sizes:
        settings = Settings(
            model_root=str(args.model_root),
            model_name=args.model_name,
            det_size=det_size,
            min_face_size=40,
            min_quality_score=0.35,
            providers=args.providers,
        )
        engine = FaceEngine(settings)
        print(f"Loading face pack det_size={det_size} …")
        engine.load()

        for path in frames:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"skip unreadable {path.name}", file=sys.stderr)
                continue
            # Detect with floor 1 so we see every SCRFD hit, then apply filters offline.
            _, faces, _drops = engine.detect_frame(frame, min_face_size=1, return_drops=True)
            all_hits = list(faces)

            for min_face in min_faces:
                for min_q in min_qualities:
                    kept = []
                    rejected = []
                    for face in all_hits:
                        x1, y1, x2, y2 = face.bbox
                        size = min(x2 - x1, y2 - y1)
                        if size < min_face:
                            rejected.append(("TOO_SMALL", size, face.detection_score, face.quality))
                            continue
                        if face.quality < min_q:
                            rejected.append(("LOW_QUALITY", size, face.detection_score, face.quality))
                            continue
                        kept.append(face)
                    rows.append({
                        "file": path.name,
                        "frame_w": frame.shape[1],
                        "frame_h": frame.shape[0],
                        "det_size": det_size,
                        "min_face": min_face,
                        "min_quality": min_q,
                        "scrfd_hits": len(all_hits),
                        "kept": len(kept),
                        "rejected": len(rejected),
                        "reject_reasons": ";".join(
                            f"{r[0]} size={r[1]} det={r[2]:.3f} q={r[3]:.3f}" for r in rejected[:8]
                        ),
                        "kept_sizes": ";".join(
                            str(min(f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1])) for f in kept
                        ),
                        "kept_det": ";".join(f"{f.detection_score:.3f}" for f in kept),
                        "kept_q": ";".join(f"{f.quality:.3f}" for f in kept),
                    })
                    if args.save_annotated:
                        canvas = frame.copy()
                        for face in kept:
                            x1, y1, x2, y2 = face.bbox
                            cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 220, 80), 2)
                        for face in all_hits:
                            x1, y1, x2, y2 = face.bbox
                            size = min(x2 - x1, y2 - y1)
                            if size < min_face or face.quality < min_q:
                                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), 1)
                                cv2.putText(
                                    canvas,
                                    f"drop s={size} q={face.quality:.2f}",
                                    (x1, max(14, y1 - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4,
                                    (0, 0, 255),
                                    1,
                                )
                        out_img = (
                            args.out
                            / f"{path.stem}_d{det_size}_f{min_face}_q{min_q:.2f}.jpg"
                        )
                        cv2.imwrite(str(out_img), canvas)

    csv_path = args.out / "face_offline_results.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["file"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows → {csv_path}")
    if rows:
        prod = [r for r in rows if r["min_face"] == 40 and abs(r["min_quality"] - 0.35) < 1e-6]
        loose = [r for r in rows if r["min_face"] == min(min_faces) and r["min_quality"] == min(min_qualities)]
        if prod and loose:
            prod_kept = sum(r["kept"] for r in prod)
            loose_kept = sum(r["kept"] for r in loose)
            print(
                f"Production filters (40 / 0.35) kept total={prod_kept}; "
                f"loosest ({min(min_faces)} / {min(min_qualities)}) kept total={loose_kept}"
            )
            zero_prod = [r["file"] for r in prod if r["scrfd_hits"] > 0 and r["kept"] == 0]
            if zero_prod:
                print(
                    f"Frames with SCRFD hits but 0 kept under production filters: "
                    f"{len(set(zero_prod))} → {sorted(set(zero_prod))[:15]}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
