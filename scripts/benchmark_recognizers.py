#!/usr/bin/env python3
"""Offline R100 vs MobileFaceNet (w600k_mbf) benchmark on the target CPU.

Does not touch the running live worker. Loads each pack in-process, measures
detect+embed latency, and scores Member/Visitor/Unknown with profile-owned thresholds.

Example (inside the face-ai container or a venv with insightface):

  python scripts/benchmark_recognizers.py \\
    --model-root /app \\
    --images /opt/hsmibot-face-ai/benchmark/images \\
    --out /opt/hsmibot-face-ai/benchmark/results/report.json \\
    --repeats 5 --warmup 1 \\
    --intra-threads 1 --recognition-threads 2 --det-size 320
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

# Allow `python scripts/benchmark_recognizers.py` from the repo root.
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.engine import FaceEngine, cosine_similarity
from app.live_stream import match_gallery
from app.identity import GalleryEntry
from app.recognizer_profiles import PROFILES, get_profile


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _read_images(folder: Path) -> list[tuple[str, bytes]]:
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        out.append((path.name, path.read_bytes()))
    return out


def _best_face(engine: FaceEngine, image: bytes):
    faces = engine.extract(image)
    if not faces:
        return None
    return max(faces, key=lambda f: f.detection_score)


def _embed_timed(engine: FaceEngine, image: bytes) -> tuple[float, float, np.ndarray | None]:
    """Return (detect_ms, embed_ms, vector). detect uses SCRFD only; embed is ArcFace."""
    started = time.perf_counter()
    frame, faces = engine.detect(image)
    detect_ms = (time.perf_counter() - started) * 1000.0
    if not faces:
        return detect_ms, 0.0, None
    face = max(faces, key=lambda f: f.detection_score)
    started = time.perf_counter()
    vector = engine.embed(frame, face)
    embed_ms = (time.perf_counter() - started) * 1000.0
    return detect_ms, embed_ms, vector


def _load_engine(profile_key: str, model_root: str, det_size: int, intra: int, recog: int) -> FaceEngine:
    profile = get_profile(profile_key)
    # Build from a plain dict so a host .env cannot mix R100 thresholds into the MBF run.
    settings = Settings.model_validate({
        "recognizer_profile": profile_key,
        "model_root": model_root,
        "det_size": det_size,
        "onnx_intra_op_threads": intra,
        "onnx_recognition_threads": recog,
        "providers": "CPUExecutionProvider",
        "service_token": "benchmark",
    })
    engine = FaceEngine(settings)
    engine.load()
    return engine


def _cpu_sample() -> dict:
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1 = load5 = load15 = None
    return {"loadavg": [load1, load5, load15], "nproc": os.cpu_count()}


def run_profile(
    profile_key: str,
    model_root: str,
    images_root: Path,
    repeats: int,
    warmup: int,
    det_size: int,
    intra: int,
    recog: int,
) -> dict:
    profile = get_profile(profile_key)
    engine = _load_engine(profile_key, model_root, det_size, intra, recog)

    member_photos = _read_images(images_root / "member_A")
    visitor_photos = _read_images(images_root / "visitor_B")
    unknown_photos = _read_images(images_root / "probes_unknown")
    same_probes = _read_images(images_root / "probes_same")

    # Leave-one-out: enroll on all but last member slot; probe with last slot as same-person.
    if len(member_photos) >= 2 and not same_probes:
        same_probes = [member_photos[-1]]
        gallery_photos = member_photos[:-1]
    else:
        gallery_photos = member_photos

    detect_ms: list[float] = []
    embed_ms: list[float] = []
    total_ms: list[float] = []

    latency_pool = gallery_photos + same_probes + visitor_photos + unknown_photos[:5]
    for name, data in latency_pool:
        for i in range(warmup + repeats):
            d_ms, e_ms, vector = _embed_timed(engine, data)
            if i < warmup or vector is None:
                continue
            detect_ms.append(d_ms)
            embed_ms.append(e_ms)
            total_ms.append(d_ms + e_ms)

    gallery: list[GalleryEntry] = []
    for name, data in gallery_photos:
        face = _best_face(engine, data)
        if face is None:
            continue
        gallery.append(GalleryEntry("MEMBER", 24, "member_A", face.embedding))
    if visitor_photos:
        face = _best_face(engine, visitor_photos[0][1])
        if face is not None:
            gallery.append(GalleryEntry("VISITOR", 1, "visitor_B", face.embedding))

    def classify(photos: list[tuple[str, bytes]], expect: str) -> dict:
        rows = []
        for name, data in photos:
            face = _best_face(engine, data)
            if face is None:
                rows.append({"file": name, "status": "NO_FACE", "ok": expect == "NO_FACE"})
                continue
            result = match_gallery(
                face.embedding,
                gallery,
                profile.live_known_min_similarity,
                profile.live_known_min_margin,
                profile.live_unknown_max_similarity,
            )
            ok = result.status == expect
            rows.append({
                "file": name,
                "status": result.status,
                "reason": result.reason,
                "similarity": result.similarity,
                "margin": result.margin,
                "expect": expect,
                "ok": ok,
            })
        return {
            "n": len(rows),
            "correct": sum(1 for r in rows if r["ok"]),
            "rows": rows,
        }

    # Same-person probes should become KNOWN; unknowns should be UNKNOWN (or UNVERIFIED if ambiguous).
    same_score = classify(same_probes, "KNOWN")
    unknown_score = classify(unknown_photos, "UNKNOWN")
    visitor_score = classify(visitor_photos[1:] if len(visitor_photos) > 1 else visitor_photos, "VISITOR") if visitor_photos else {
        "n": 0, "correct": 0, "rows": [],
    }

    # Pairwise same/diff for threshold calibration (not production thresholds).
    vectors = []
    labels = []
    for name, data in gallery_photos + same_probes:
        face = _best_face(engine, data)
        if face is not None:
            vectors.append(face.embedding)
            labels.append("member_A")
    for name, data in visitor_photos:
        face = _best_face(engine, data)
        if face is not None:
            vectors.append(face.embedding)
            labels.append("visitor_B")
    for name, data in unknown_photos:
        face = _best_face(engine, data)
        if face is not None:
            vectors.append(face.embedding)
            labels.append(f"unk:{name}")

    same_sims, diff_sims = [], []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            sim = cosine_similarity(vectors[i], vectors[j])
            if labels[i] == labels[j] and not labels[i].startswith("unk:"):
                same_sims.append(sim)
            elif labels[i].split(":")[0] != labels[j].split(":")[0]:
                diff_sims.append(sim)

    embed_throughput = (1000.0 / statistics.mean(embed_ms)) if embed_ms else 0.0
    return {
        "profile": profile_key,
        "fingerprint": engine.model_fingerprint,
        "face_model_version": profile.face_model_version,
        "thresholds": {
            "match": profile.match_threshold,
            "uncertain": profile.uncertain_threshold,
            "live_known_min": profile.live_known_min_similarity,
            "live_known_margin": profile.live_known_min_margin,
            "live_unknown_max": profile.live_unknown_max_similarity,
        },
        "latency_ms": {
            "detect_p50": round(_percentile(detect_ms, 50), 1),
            "detect_p95": round(_percentile(detect_ms, 95), 1),
            "embed_p50": round(_percentile(embed_ms, 50), 1),
            "embed_p95": round(_percentile(embed_ms, 95), 1),
            "total_p50": round(_percentile(total_ms, 50), 1),
            "total_p95": round(_percentile(total_ms, 95), 1),
            "embed_mean": round(statistics.mean(embed_ms), 1) if embed_ms else None,
            "n": len(embed_ms),
        },
        "throughput_embed_per_sec": round(embed_throughput, 3),
        "accuracy": {
            "member_known": same_score,
            "visitor": visitor_score,
            "unknown": unknown_score,
        },
        "similarity_calibration": {
            "same_n": len(same_sims),
            "same_p10": round(_percentile(same_sims, 10), 4) if same_sims else None,
            "same_p50": round(_percentile(same_sims, 50), 4) if same_sims else None,
            "diff_n": len(diff_sims),
            "diff_p50": round(_percentile(diff_sims, 50), 4) if diff_sims else None,
            "diff_p90": round(_percentile(diff_sims, 90), 4) if diff_sims else None,
            "suggested_known_min": round(
                (_percentile(same_sims, 10) + _percentile(diff_sims, 90)) / 2, 3
            ) if same_sims and diff_sims else None,
        },
        "cpu": _cpu_sample(),
        "gallery_size": len(gallery),
    }


def decision(r100: dict, mbf: dict) -> dict:
    """Pass when MBF is clearly faster and accuracy is not worse in a way that blocks deploy."""
    r_embed = r100["latency_ms"]["embed_p50"]
    m_embed = mbf["latency_ms"]["embed_p50"]
    speedup = (r_embed / m_embed) if m_embed else 0.0
    r_member = r100["accuracy"]["member_known"]
    m_member = mbf["accuracy"]["member_known"]
    r_unknown = r100["accuracy"]["unknown"]
    m_unknown = mbf["accuracy"]["unknown"]
    member_ok = m_member["n"] == 0 or (m_member["correct"] / max(m_member["n"], 1) >= 0.5)
    # Unknown probes may include the enrolled person (live evidence of member); treat as soft.
    unknown_rate = m_unknown["correct"] / max(m_unknown["n"], 1) if m_unknown["n"] else 1.0
    pass_speed = speedup >= 1.8 and m_embed <= 1500.0
    pass_acc = member_ok
    return {
        "recommend_switch": bool(pass_speed and pass_acc),
        "speedup_embed_p50": round(speedup, 2),
        "member_recall_mbf": round(m_member["correct"] / max(m_member["n"], 1), 3) if m_member["n"] else None,
        "member_recall_r100": round(r_member["correct"] / max(r_member["n"], 1), 3) if r_member["n"] else None,
        "unknown_agree_mbf": round(unknown_rate, 3),
        "notes": [
            "recommend_switch requires ~>=1.8x faster embed p50, p50<=1.5s, and member leave-one-out recall >=50%",
            "unknown probes from live evidence may include the enrolled member; calibrate thresholds from similarity_calibration",
            "do not copy R100 LIVE_* thresholds onto MobileFaceNet",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", default="/app")
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--det-size", type=int, default=320)
    parser.add_argument("--intra-threads", type=int, default=1)
    parser.add_argument("--recognition-threads", type=int, default=2)
    parser.add_argument("--profiles", nargs="+", default=["arcface_r100", "mobilefacenet_w600k"])
    args = parser.parse_args()

    results = {}
    for key in args.profiles:
        print(f"== benchmarking {key} ==")
        results[key] = run_profile(
            key, args.model_root, args.images, args.repeats, args.warmup,
            args.det_size, args.intra_threads, args.recognition_threads,
        )
        lat = results[key]["latency_ms"]
        print(
            f"  embed p50={lat['embed_p50']}ms p95={lat['embed_p95']}ms "
            f"detect p50={lat['detect_p50']}ms gallery={results[key]['gallery_size']}"
        )

    report = {
        "host": _cpu_sample(),
        "config": {
            "det_size": args.det_size,
            "onnx_intra_op_threads": args.intra_threads,
            "onnx_recognition_threads": args.recognition_threads,
            "repeats": args.repeats,
            "images": str(args.images),
        },
        "profiles": results,
        "decision": decision(results["arcface_r100"], results["mobilefacenet_w600k"])
        if "arcface_r100" in results and "mobilefacenet_w600k" in results else None,
        "available_profiles": {k: asdict(v) for k, v in PROFILES.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["decision"], indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
