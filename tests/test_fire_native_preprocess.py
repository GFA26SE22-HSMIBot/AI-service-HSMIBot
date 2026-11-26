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


def test_fire_confirms_on_first_valid_frame():
    tracker = EpisodeTracker(
        fire_confirm_hits=1, smoke_confirm_hits=3, window_frames=5, window_sec=5.0, cluster_iou=0.3,
    )
    det = FireDetection("fire", 1, 0.7, (100, 100, 200, 200))
    jpeg = b"\xff\xd8\xff\xd9"
    lifecycle, ep, sample, drop = tracker.update(
        [det], frame_id="0001", jpeg=jpeg, captured_at="t", now=1.0,
    )
    assert drop == "none"
    assert sample is not None
    assert lifecycle == "CONFIRMED"
    assert ep is not None and ep.label == "fire"


def test_smoke_still_needs_3_of_5():
    tracker = EpisodeTracker(
        fire_confirm_hits=1, smoke_confirm_hits=3, window_frames=5, window_sec=5.0, cluster_iou=0.3,
    )
    det = FireDetection("smoke", 0, 0.6, (100, 100, 200, 200))
    jpeg = b"\xff\xd8\xff\xd9"
    ingest_count = 0
    for i in range(5):
        hits = [det] if i in (0, 1, 3) else []
        _, _, sample, drop = tracker.update(
            hits, frame_id=f"{i:04d}", jpeg=jpeg, captured_at="t", now=float(i),
        )
        if sample is not None:
            ingest_count += 1
    assert ingest_count == 1
    assert tracker.lifecycle == "CONFIRMED"


def test_fire_and_smoke_are_separate_episodes():
    tracker = EpisodeTracker(
        fire_confirm_hits=1, smoke_confirm_hits=3, window_frames=5, window_sec=5.0, cluster_iou=0.3,
    )
    jpeg = b"\xff\xd8\xff\xd9"
    fire = FireDetection("fire", 1, 0.8, (100, 100, 200, 200))
    smoke = FireDetection("smoke", 0, 0.7, (100, 100, 200, 200))  # same bbox, different label
    _, ep_f, s_f, d_f = tracker.update([fire], frame_id="0001", jpeg=jpeg, captured_at="t", now=1.0)
    assert s_f is not None and d_f == "none"
    _, ep_s, s_s, d_s = tracker.update([smoke], frame_id="0002", jpeg=jpeg, captured_at="t", now=2.0)
    assert s_s is None  # smoke still pending
    assert d_s.startswith("confirm_window")
    assert ep_f is not None and ep_s is not None
    assert ep_f.episode_id != ep_s.episode_id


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
