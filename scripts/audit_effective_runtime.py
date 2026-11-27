#!/usr/bin/env python3
"""Dump effective Face/Fire settings vs selected env keys (no secrets printed).

Run inside the AI container or a venv with `app` importable:

  python scripts/audit_effective_runtime.py
  python scripts/audit_effective_runtime.py --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402

KEYS = [
    "recognizer_profile",
    "model_name",
    "detector_model",
    "recognizer_model",
    "detector_filename",
    "recognizer_filename",
    "face_model_version",
    "det_size",
    "min_face_size",
    "min_recognition_size",
    "min_quality_score",
    "onnx_intra_op_threads",
    "onnx_recognition_threads",
    "providers",
    "live_stream_enabled",
    "live_sample_fps",
    "live_idle_fps",
    "live_gallery_refresh_sec",
    "live_known_min_similarity",
    "live_known_min_margin",
    "live_unknown_max_similarity",
    "live_unknown_confirm_votes",
    "live_unknown_min_hits",
    "live_unknown_stable_sec",
    "live_recognition_job_max_age_sec",
    "live_recognition_reverify_sec",
    "live_recognition_retry_sec",
    "live_recognition_cache_ttl_sec",
    "live_recognition_queue_size",
    "live_report_unverified",
    "live_track_ttl_sec",
    "live_active_hold_sec",
    "live_evidence_interval_sec",
    "live_fire_enabled",
    "live_fire_fps",
    "live_fire_input_size",
    "live_fire_model_filename",
    "live_fire_confidence_threshold",
    "live_fire_fire_confirm_hits",
    "live_fire_alert_labels",
    "live_fire_jpeg_first",
    "live_fire_async_mp4",
    "live_fire_input_mode",
    "live_fire_native_pipeline",
    "fire_onnx_threads",
    "fire_confidence_threshold",
    "match_threshold",
    "uncertain_threshold",
]

ENV_WATCH = [
    "RECOGNIZER_PROFILE",
    "RECOGNIZER_MODEL",
    "RECOGNIZER_FILENAME",
    "LIVE_KNOWN_MIN_SIMILARITY",
    "LIVE_KNOWN_MIN_MARGIN",
    "LIVE_UNKNOWN_MAX_SIMILARITY",
    "LIVE_TRACK_TTL_SEC",
    "LIVE_SAMPLE_FPS",
    "LIVE_FIRE_FPS",
    "LIVE_FIRE_ALERT_LABELS",
    "LIVE_FIRE_CONFIDENCE_THRESHOLD",
    "ONNX_INTRA_OP_THREADS",
    "ONNX_RECOGNITION_THREADS",
    "FIRE_ONNX_THREADS",
    "MIN_FACE_SIZE",
    "MIN_RECOGNITION_SIZE",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    settings = get_settings()
    effective = {key: getattr(settings, key) for key in KEYS}
    effective["settings_name_fingerprint"] = settings.effective_model_fingerprint
    effective["effective_live_fire_confidence"] = settings.effective_live_fire_confidence
    env_view = {key: os.environ.get(key) for key in ENV_WATCH}
    payload = {
        "effective_settings": effective,
        "env_watch": env_view,
        "notes": [
            "When RECOGNIZER_PROFILE is set, profile thresholds overwrite LIVE_KNOWN_* env.",
            "settings_name_fingerprint is NOT the loaded ONNX fingerprint; use /internal/v1/models.",
            "Secrets (tokens, stream keys) are intentionally omitted.",
        ],
    }
    if args.json:
        print(json.dumps(payload, indent=2, default=str))
        return 0
    print("=== Effective settings (get_settings) ===")
    for key, value in effective.items():
        print(f"{key}={value!r}")
    print("\n=== Env watch (may differ from effective when profile wins) ===")
    for key, value in env_view.items():
        print(f"{key}={value!r}")
    for note in payload["notes"]:
        print(f"NOTE: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
