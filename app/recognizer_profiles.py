"""Named recognizer packs: SCRFD stays fixed; only ArcFace weights and thresholds change.

Embeddings from different profiles are never comparable. The live fingerprint is the
SHA-256 of the detector+recognizer ONNX files actually loaded, so a profile switch
forces the BE gallery to rebuild from original photos for the new fingerprint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class RecognizerProfile:
    """One deployable recognition pack (detector file shared across profiles)."""

    key: str
    model_name: str
    detector_model: str
    recognizer_model: str
    detector_filename: str
    recognizer_filename: str
    face_model_version: str
    # Enrollment / one-shot match (BE FaceRecognizer path).
    match_threshold: float
    uncertain_threshold: float
    # Live worker decision bands — calibrated per recognizer, never shared across profiles.
    live_known_min_similarity: float
    live_known_min_margin: float
    live_unknown_max_similarity: float


# Pack layout on disk: <MODEL_ROOT>/models/<model_name>/{detector,recognizer}.onnx
# antelopev2 keeps only glintr100; antelopev2_mbf keeps only w600k_mbf so FaceAnalysis
# cannot pick the wrong recognition weights from an ambiguous directory.
PROFILES: Mapping[str, RecognizerProfile] = {
    "arcface_r100": RecognizerProfile(
        key="arcface_r100",
        model_name="antelopev2",
        detector_model="scrfd_10g_kps",
        recognizer_model="arcface_r100",
        detector_filename="scrfd_10g_bnkps.onnx",
        recognizer_filename="glintr100.onnx",
        face_model_version="insightface-antelopev2-scrfd_10g_kps-arcface_r100",
        match_threshold=0.42,
        uncertain_threshold=0.34,
        live_known_min_similarity=0.45,
        live_known_min_margin=0.08,
        live_unknown_max_similarity=0.25,
    ),
    "mobilefacenet_w600k": RecognizerProfile(
        key="mobilefacenet_w600k",
        model_name="antelopev2_mbf",
        detector_model="scrfd_2.5g_kps",
        recognizer_model="mobilefacenet_w600k",
        detector_filename="scrfd_2.5g_bnkps.onnx",
        recognizer_filename="w600k_mbf.onnx",
        face_model_version="insightface-antelopev2-scrfd_2.5g_kps-mobilefacenet_w600k",
        # Starting points from the offline VPS benchmark; override via env after retune.
        match_threshold=0.38,
        uncertain_threshold=0.30,
        live_known_min_similarity=0.40,
        live_known_min_margin=0.06,
        live_unknown_max_similarity=0.22,
    ),
}


def get_profile(key: str) -> RecognizerProfile:
    try:
        return PROFILES[key]
    except KeyError as exc:
        known = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown recognizer profile {key!r}; choose one of: {known}") from exc


def apply_profile(settings, key: str | None) -> None:
    """Mutate Settings fields from a profile. Explicit env overrides keep winning when set after."""
    if not key:
        return
    profile = get_profile(key)
    settings.model_name = profile.model_name
    settings.detector_model = profile.detector_model
    settings.recognizer_model = profile.recognizer_model
    settings.detector_filename = profile.detector_filename
    settings.recognizer_filename = profile.recognizer_filename
    settings.face_model_version = profile.face_model_version
    settings.match_threshold = profile.match_threshold
    settings.uncertain_threshold = profile.uncertain_threshold
    settings.live_known_min_similarity = profile.live_known_min_similarity
    settings.live_known_min_margin = profile.live_known_min_margin
    settings.live_unknown_max_similarity = profile.live_unknown_max_similarity
