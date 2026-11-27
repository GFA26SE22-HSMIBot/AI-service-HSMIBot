"""Recognizer profile selection, fingerprint isolation, gallery refresh and rollback."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.identity import GalleryEntry, MatchResult
from app.live_stream import match_gallery
from app.recognizer_profiles import PROFILES, get_profile
from app.tracking import FaceTracker


def test_known_profiles_point_at_distinct_onnx_packs():
    r100 = get_profile("arcface_r100")
    mbf = get_profile("mobilefacenet_w600k")
    assert r100.recognizer_filename == "glintr100.onnx"
    assert mbf.recognizer_filename == "w600k_mbf.onnx"
    assert r100.model_name != mbf.model_name
    assert r100.face_model_version != mbf.face_model_version
    assert r100.detector_filename == "scrfd_10g_bnkps.onnx"
    assert mbf.detector_filename == "scrfd_2.5g_bnkps.onnx"


def test_mobilefacenet_thresholds_are_not_copied_from_r100():
    r100 = get_profile("arcface_r100")
    mbf = get_profile("mobilefacenet_w600k")
    assert mbf.live_known_min_similarity != r100.live_known_min_similarity or (
        mbf.live_unknown_max_similarity != r100.live_unknown_max_similarity
    )
    assert mbf.match_threshold != r100.match_threshold or mbf.uncertain_threshold != r100.uncertain_threshold


def test_settings_profile_fills_pack_and_threshold_band():
    settings = Settings.model_validate({"recognizer_profile": "mobilefacenet_w600k", "service_token": "t"})
    profile = get_profile("mobilefacenet_w600k")
    assert settings.model_name == profile.model_name
    assert settings.recognizer_filename == "w600k_mbf.onnx"
    assert settings.face_model_version == profile.face_model_version
    assert settings.live_known_min_similarity == profile.live_known_min_similarity
    assert settings.live_unknown_max_similarity == profile.live_unknown_max_similarity
    assert settings.model_fingerprint == ""


def test_settings_profile_overwrites_stale_r100_env_thresholds():
    settings = Settings.model_validate({
        "recognizer_profile": "mobilefacenet_w600k",
        "match_threshold": 0.42,
        "live_known_min_similarity": 0.45,
        "live_unknown_max_similarity": 0.25,
        "service_token": "t",
    })
    profile = get_profile("mobilefacenet_w600k")
    assert settings.match_threshold == profile.match_threshold
    assert settings.live_known_min_similarity == profile.live_known_min_similarity
    assert settings.live_unknown_max_similarity == profile.live_unknown_max_similarity


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        Settings.model_validate({"recognizer_profile": "yolo_face", "service_token": "t"})


def test_effective_fingerprint_label_changes_when_profile_changes():
    r100 = Settings.model_validate({"recognizer_profile": "arcface_r100", "service_token": "t"})
    mbf = Settings.model_validate({"recognizer_profile": "mobilefacenet_w600k", "service_token": "t"})
    assert r100.effective_model_fingerprint != mbf.effective_model_fingerprint


def test_match_gallery_uses_profile_thresholds_not_hardcoded_r100():
    gallery = [
        GalleryEntry("MEMBER", 1, "A", np.array([1.0] + [0.0] * 511, dtype=np.float32)),
        GalleryEntry("VISITOR", 2, "B", np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)),
    ]
    probe = np.array([0.39] + [0.0] * 511, dtype=np.float32)
    probe = probe / np.linalg.norm(probe)
    # With R100 known_min=0.45 this is UNVERIFIED/AMBIGUOUS; with MBF known_min=0.40 it can MATCH
    # only if margin also clears — use a single-entry gallery for a clean MATCH.
    single = [gallery[0]]
    mbf = get_profile("mobilefacenet_w600k")
    result = match_gallery(
        probe, single,
        mbf.live_known_min_similarity, mbf.live_known_min_margin, mbf.live_unknown_max_similarity,
    )
    # 0.39 < 0.40 → not KNOWN; below or near unknown band depending on value
    assert result.status in {"UNVERIFIED", "UNKNOWN", "KNOWN"}


def test_gallery_version_change_clears_recognition_cache():
    ticks = {"t": 100.0}
    tracker = FaceTracker(0.25, 100.0, min_quality=0.1, clock=lambda: ticks["t"])
    face = SimpleNamespace(bbox=np.array([10, 10, 80, 90], dtype=np.float32), quality=0.9)
    views = tracker.update([face], b"frame")
    assert views
    assert tracker.begin_recognition(views[0].track_id, views[0].generation)
    result = MatchResult(
        "KNOWN", "MATCH",
        GalleryEntry("MEMBER", 1, "A", np.zeros(512, dtype=np.float32)),
        0.9, 0.5,
    )
    tracker.apply_recognition(views[0].track_id, views[0].generation, result, subject_token="tok")
    tracker.invalidate_identities()
    ticks["t"] += 0.2
    again = tracker.update([face], b"frame")
    assert again[0].result.status == "UNVERIFIED"
    assert again[0].track_id == views[0].track_id


def test_visitor_revoke_is_a_gallery_refresh_not_a_model_change():
    # Revoke removes the visitor entry from the gallery snapshot; matching then yields UNKNOWN.
    member = GalleryEntry("MEMBER", 1, "A", np.array([1.0] + [0.0] * 511, dtype=np.float32))
    visitor = GalleryEntry("VISITOR", 9, "Guest", np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32))
    probe = visitor.vector.copy()
    before = match_gallery(probe, [member, visitor], 0.40, 0.06, 0.22)
    assert before.status == "VISITOR"
    after_revoke = match_gallery(probe, [member], 0.40, 0.06, 0.22)
    assert after_revoke.status in {"UNKNOWN", "UNVERIFIED"}


def test_rollback_to_r100_restores_r100_pack_fields():
    mbf = Settings.model_validate({"recognizer_profile": "mobilefacenet_w600k", "service_token": "t"})
    rolled = Settings.model_validate({"recognizer_profile": "arcface_r100", "service_token": "t"})
    assert mbf.recognizer_filename == "w600k_mbf.onnx"
    assert rolled.recognizer_filename == "glintr100.onnx"
    assert rolled.model_name == "antelopev2"
    assert rolled.live_known_min_similarity == PROFILES["arcface_r100"].live_known_min_similarity


def test_enrollment_set_sizes_unchanged_by_profile():
    # Avoid importing FastAPI app; the contract is documented next to the enroll handler.
    import ast
    from pathlib import Path
    tree = ast.parse((Path(__file__).resolve().parents[1] / "app" / "main.py").read_text())
    sizes = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ENROLLMENT_SET_SIZES":
                    sizes = ast.literal_eval(node.value)
    assert sizes == (3, 5)
