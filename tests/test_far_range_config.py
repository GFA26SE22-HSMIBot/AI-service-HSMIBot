"""Guards for stationary production defaults and live conf override."""
import numpy as np

from app.config import Settings
from app.engine import FaceEngine
from app.tracking import FaceTracker, PRIORITY_NEW


def test_production_face_fire_defaults():
    # Ignore local/.env so this asserts code defaults, not a developer override file.
    s = Settings(_env_file=None)
    assert s.min_face_size == 24
    assert s.min_recognition_size == 32
    assert s.min_quality_score == 0.30
    assert s.det_size == 640
    assert s.live_fire_input_size == 640
    assert s.live_fire_model_filename == "fire_smoke_yolov8n.onnx"
    assert s.fire_confidence_threshold == 0.35  # REST unchanged
    assert s.live_fire_confidence_threshold == 0.1
    assert s.effective_live_fire_confidence == 0.1
    assert s.live_report_unverified is False
    assert s.live_known_min_similarity == 0.45
    assert s.live_known_min_margin == 0.08
    assert s.live_sample_fps == 1.0
    assert s.live_fire_fps == 1.0
    assert s.live_fire_confirm_hits == 3
    assert s.live_fire_fire_confirm_hits == 1
    assert s.live_fire_smoke_confirm_hits == 3
    assert s.live_fire_jpeg_first is True
    assert s.live_fire_async_mp4 is True
    assert s.live_fire_confirm_window_frames == 5
    assert s.live_fire_alert_labels.startswith("fire")
    assert s.live_fire_native_pipeline is False
    assert s.live_fire_input_mode == "letterbox"
    assert s.live_unknown_confirm_votes == 1
    assert s.live_unknown_min_hits == 1
    assert s.live_unknown_stable_sec == 0.0
    assert s.live_recognition_job_max_age_sec == 5.0


def test_live_fire_confidence_zero_reuses_rest():
    s = Settings(_env_file=None, live_fire_confidence_threshold=0.0)
    assert s.effective_live_fire_confidence == s.fire_confidence_threshold


def test_quality_far_face_size_alone_above_030():
    """A sharp 24px crop must clear the production min_quality 0.30 when sharp≈1."""
    frame = np.full((200, 200, 3), 128, dtype=np.uint8)
    for y in range(80, 104):
        for x in range(80, 104):
            frame[y, x] = 0 if (x + y) % 2 == 0 else 255
    q, sharp, size_s, face_size = FaceEngine.quality_components(frame, 80, 80, 104, 104)
    assert face_size == 24
    assert size_s == 0.15
    assert sharp > 0.5
    assert q >= 0.30


def test_detected_but_below_recognition_size_is_unverified_without_arcface():
    """24px face clears detection floor but must not enqueue ArcFace (min_recog=32)."""
    # box 10..34 → size 24
    tr = FaceTracker(0.25, 100.0, min_quality=0.1, min_recognition_size=32, clock=lambda: 1.0)
    face = type("F", (), {"bbox": np.array([10, 10, 34, 34], dtype=np.float32), "quality": 0.8})()
    view = tr.update([face], b"frame")[0]
    assert view.result.status == "UNVERIFIED"
    assert view.result.reason == "BELOW_RECOGNITION_SIZE"
    assert view.recognition_priority is None


def test_recognition_size_gate_allows_32px():
    tr = FaceTracker(0.25, 100.0, min_quality=0.1, min_recognition_size=32, clock=lambda: 1.0)
    face = type("F", (), {"bbox": np.array([10, 10, 42, 42], dtype=np.float32), "quality": 0.8})()
    view = tr.update([face], b"frame")[0]
    assert view.result.reason == "RECOGNITION_PENDING"
    assert view.recognition_priority == PRIORITY_NEW
