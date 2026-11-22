from functools import lru_cache
import hashlib
from typing import Any

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .recognizer_profiles import PROFILES, get_profile


class Settings(BaseSettings):
    app_name: str = "hsmibot-face-ai"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8100
    service_token: str = "change-me"
    # Named pack: arcface_r100 | mobilefacenet_w600k. When set, fills model paths and
    # the matching threshold band. Leave empty to use the explicit fields below (R100 default).
    recognizer_profile: str = ""
    # InsightFace antelopev2 pairs SCRFD-10G-KPS with ArcFace R100/Glint360K.
    # Keep component names and filenames explicit so model selection is visible
    # in diagnostics and the loader is not tied to one model pack.
    model_name: str = "antelopev2"
    detector_model: str = "scrfd_10g_kps"
    recognizer_model: str = "arcface_r100"
    detector_filename: str = "scrfd_10g_bnkps.onnx"
    recognizer_filename: str = "glintr100.onnx"
    # InsightFace resolves packs under <root>/models/<model_name>.
    model_root: str = "/app"
    face_model_version: str = "insightface-antelopev2-scrfd_10g_kps-arcface_r100"
    model_fingerprint: str = ""
    providers: str = "CPUExecutionProvider"
    # SCRFD input edge. Smaller is much faster on CPUs without AVX2 but misses
    # small (far) faces; it does not change the embedding model fingerprint.
    det_size: int = 640
    # 0 keeps the ONNX Runtime default (one thread per visible core), which
    # oversubscribes a container whose CPU quota is below the host core count.
    onnx_intra_op_threads: int = 0
    # Threads for ArcFace only; 0 = same as onnx_intra_op_threads. Lets the live
    # worker keep CPU for detection/tracking while recognition runs beside it.
    onnx_recognition_threads: int = 0
    max_image_size_mb: int = 5
    request_timeout_seconds: int = 10
    max_concurrent_inferences: int = 2
    match_threshold: float = 0.42
    uncertain_threshold: float = 0.34
    min_face_size: int = 40
    min_quality_score: float = 0.35
    enrollment_min_brightness: float = 25.0
    enrollment_max_brightness: float = 240.0
    # TEMP test flag: skip pose/angle/duplicate/identity gates; still need one detectable face + embedding.
    enrollment_relaxed: bool = False
    # TEMP test flag: never reject enroll; always return 5 embeddings (best face or seeded filler).
    enrollment_skip_validation: bool = False
    depth_min_mm: int = 300
    depth_max_mm: int = 1500
    depth_min_valid_ratio: float = 0.60
    ir_min_value: int = 5
    ir_min_valid_ratio: float = 0.60
    ir_target_mean: float = 40.0
    max_templates_per_request: int = 1000
    log_level: str = "INFO"
    fire_enabled: bool = True
    fire_model_root: str = "/app"
    fire_model_name: str = "fire_smoke"
    fire_model_filename: str = "fire_smoke_yolov8n.onnx"
    fire_model_version: str = "rabahdev-fire-smoke-yolov8n-dfire"
    fire_confidence_threshold: float = 0.35
    fire_iou_threshold: float = 0.45
    fire_input_size: int = 640
    # Cap ONNX threads for the fire session so it cannot starve SCRFD/MobileFaceNet.
    fire_onnx_threads: int = 1
    fire_debug: bool = False
    # Live fire/smoke on the shared MJPEG buffer (same stream as face; never opens a second).
    live_fire_enabled: bool = False
    live_fire_fps: float = 1.0
    live_fire_input_size: int = 320
    # Empty = reuse fire_model_filename. Prefer the imgsz=320 export for live CPU budget.
    live_fire_model_filename: str = "fire_smoke_yolov8n_320.onnx"
    live_fire_confirm_hits: int = 2
    live_fire_evidence_interval_sec: float = 60.0
    # Ring buffer for ~10s MP4 evidence (independent of YOLO fps).
    live_fire_evidence_fps: float = 5.0
    live_fire_evidence_seconds: float = 10.0
    # Comma-separated YOLO labels that raise FIRE_DETECTED (sensor smoke stays separate).
    live_fire_alert_labels: str = "fire"
    # Continuous live-camera recognition (MJPEG → this process → Backend). Opt-in.
    live_stream_enabled: bool = False
    live_stream_url: str = ""
    live_stream_key: str = ""
    live_backend_url: str = ""
    live_gateway_key: str = ""
    live_robot_id: int = 0
    live_sample_fps: float = 1.0
    live_gallery_refresh_sec: float = 30.0
    live_reconnect_sec: float = 3.0
    live_report_unverified: bool = False
    live_known_min_similarity: float = 0.45
    live_known_min_margin: float = 0.08
    live_unknown_max_similarity: float = 0.25
    live_track_iou_threshold: float = 0.25
    live_track_ttl_sec: float = 2.0
    # Track matching: besides IoU, a face continues a track when its centre is within this many
    # face sizes of the position predicted from the track's velocity.
    live_track_match_gate: float = 1.0
    live_track_max_size_change: float = 2.0      # a face this many times bigger/smaller is another face
    # Adaptive FPS: sample slowly while the camera sees nobody, at live_sample_fps once a face is
    # (or was just) in view. 0 disables it. Starting values, to be tuned on the target CPU.
    live_idle_fps: float = 0.7
    live_active_hold_sec: float = 5.0
    # Recognition cache: ArcFace is slow, so a verified name is kept per track.
    # Starting values for tuning on the target CPU, not calibrated results.
    live_recognition_reverify_sec: float = 20.0  # re-check an identified person this often
    live_recognition_retry_sec: float = 5.0      # re-check UNKNOWN/UNVERIFIED this often
    live_recognition_cache_ttl_sec: float = 30.0  # a name not re-verified by then reverts to UNVERIFIED
    live_recognition_queue_size: int = 4         # jobs waiting for the single ArcFace worker
    live_recognition_job_max_age_sec: float = 10.0  # drop waiting jobs older than this
    live_identity_gap_sec: float = 3.0           # seen again after this gap: forget the name
    live_track_swap_iou: float = 0.15            # faces overlapping this much may swap IDs
    live_unknown_confirm_votes: int = 2          # agreeing UNKNOWN results before an alert
    live_unknown_min_hits: int = 3
    live_unknown_stable_sec: float = 2.0
    live_evidence_interval_sec: float = 30.0
    live_presence_interval_sec: float = 5.0
    live_unverified_stable_sec: float = 10.0

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    @model_validator(mode="before")
    @classmethod
    def _apply_recognizer_profile(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        key = str(data.get("recognizer_profile") or "").strip()
        if not key:
            return data
        if key not in PROFILES:
            known = ", ".join(sorted(PROFILES))
            raise ValueError(f"RECOGNIZER_PROFILE={key!r} is unknown; choose one of: {known}")
        profile = get_profile(key)
        # Paths and version always come from the profile so the ONNX pack cannot drift.
        data["model_name"] = profile.model_name
        data["detector_model"] = profile.detector_model
        data["recognizer_model"] = profile.recognizer_model
        data["detector_filename"] = profile.detector_filename
        data["recognizer_filename"] = profile.recognizer_filename
        data["face_model_version"] = profile.face_model_version
        # Profile owns the threshold band so R100 values in .env cannot leak onto MobileFaceNet.
        # Retune by editing recognizer_profiles.py or clearing RECOGNIZER_PROFILE and setting fields by hand.
        data["match_threshold"] = profile.match_threshold
        data["uncertain_threshold"] = profile.uncertain_threshold
        data["live_known_min_similarity"] = profile.live_known_min_similarity
        data["live_known_min_margin"] = profile.live_known_min_margin
        data["live_unknown_max_similarity"] = profile.live_unknown_max_similarity
        # Static fingerprint must not survive a profile switch.
        data["model_fingerprint"] = ""
        return data

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def provider_list(self) -> list[str]:
        return [item.strip() for item in self.providers.split(",") if item.strip()]

    @property
    def effective_model_fingerprint(self) -> str:
        if self.model_fingerprint:
            return self.model_fingerprint
        return hashlib.sha256(
            f"{self.model_name}|{self.detector_model}|{self.recognizer_model}|{self.face_model_version}".encode()
        ).hexdigest()


@lru_cache
def get_settings() -> Settings:
    return Settings()
