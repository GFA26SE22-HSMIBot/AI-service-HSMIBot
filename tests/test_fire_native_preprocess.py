"""Native pad-only preprocess + sliding-window episode tests."""
import numpy as np
import pytest

from app.config import Settings
from app.fire import FireSmokeEngine
from app.fire_episode import EpisodeTracker
from app.fire import FireDetection


def test_letterbox_scale_for_640x400_is_one():
    s = Settings(_env_file=None)
    eng = FireSmokeEngine(s)
    frame = np.zeros((400, 640, 3), dtype=np.uint8)
    blob, scale, pad_x, pad_y = eng._preprocess_letterbox(frame, input_size=640)
    assert scale == pytest.approx(1.0)
    assert blob.shape == (1, 3, 640, 640)
    assert pad_x == 0
    assert pad_y == 120  # (640-400)/2


def test_native_pad_does_not_resize_content():
    s = Settings(_env_file=None, live_fire_stride=32)
    eng = FireSmokeEngine(s)
    eng._input_dynamic = True  # simulate dyn ONNX without loading weights
    frame = np.full((400, 640, 3), 77, dtype=np.uint8)
    blob, scale, pad_x, pad_y, tw, th = eng._preprocess_native(frame)
    assert scale == 1.0
    assert pad_x == 0 and pad_y == 0
    assert tw == 640 and th == 416  # ceil(400/32)*32
    assert blob.shape == (1, 3, 416, 640)
    # Content pixels preserved (RGB channel order in tensor: BGR→RGB so 77 stays).
    content = blob[0, :, :400, :640]
    assert np.allclose(content, 77 / 255.0, atol=1e-5)


def test_native_refuses_fixed_model_without_320_fallback():
    s = Settings(_env_file=None)
    eng = FireSmokeEngine(s)
    eng._input_dynamic = False
    eng._fixed_hw = (640, 640)
    eng.model_name = "fire_smoke_yolov8n.onnx"
    frame = np.zeros((400, 640, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="dynamic ONNX|Refusing automatic fallback"):
        eng._preprocess_native(frame)


def test_fire_requires_three_hits_inside_window():
    tracker = EpisodeTracker(
        fire_confirm_hits=3, window_frames=5, window_sec=5.0, cluster_iou=0.3,
    )
    det = FireDetection("fire", 1, 0.7, (100, 100, 200, 200))
    jpeg = b"\xff\xd8\xff\xd9"
    lifecycle, ep, sample, drop = tracker.update(
        [det], frame_id="0001", jpeg=jpeg, captured_at="t", now=1.0,
    )
    assert drop == "confirm_window=1/3"
    assert sample is None
    lifecycle, ep, sample, drop = tracker.update(
        [det], frame_id="0002", jpeg=jpeg, captured_at="t", now=1.5,
    )
    assert drop == "confirm_window=2/3"
    assert sample is None
    lifecycle, ep, sample, drop = tracker.update(
        [det], frame_id="0003", jpeg=jpeg, captured_at="t", now=2.0,
    )
    assert drop == "none"
    assert sample is not None
    assert lifecycle == "CONFIRMED"
    assert ep is not None and ep.label == "fire"


def test_smoke_detections_are_ignored():
    tracker = EpisodeTracker(
        fire_confirm_hits=1, window_frames=5, window_sec=5.0, cluster_iou=0.3,
    )
    det = FireDetection("smoke", 0, 0.9, (100, 100, 200, 200))
    jpeg = b"\xff\xd8\xff\xd9"
    lifecycle, ep, sample, drop = tracker.update(
        [det], frame_id="0001", jpeg=jpeg, captured_at="t", now=1.0,
    )
    assert sample is None
    assert drop == "no_detection"
    assert lifecycle == "NORMAL"
    assert ep is None


def test_new_episode_not_blocked_by_other_episode_cooldown():
    tracker = EpisodeTracker(
        fire_confirm_hits=1, window_frames=3, window_sec=5.0, cluster_iou=0.3, evidence_interval_sec=60.0,
    )
    jpeg = b"\xff\xd8\xff\xd9"
    a = FireDetection("fire", 1, 0.8, (10, 10, 50, 50))
    b = FireDetection("fire", 1, 0.8, (300, 200, 400, 300))  # far bbox → new episode
    _, ep1, s1, d1 = tracker.update([a], frame_id="0001", jpeg=jpeg, captured_at="t", now=1.0)
    assert s1 is not None and d1 == "none"
    _, ep2, s2, d2 = tracker.update([b], frame_id="0002", jpeg=jpeg, captured_at="t", now=2.0)
    assert s2 is not None and d2 == "none"
    assert ep1 is not None and ep2 is not None
    assert ep1.episode_id != ep2.episode_id
