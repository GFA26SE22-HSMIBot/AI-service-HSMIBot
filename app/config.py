from functools import lru_cache
import hashlib

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "hsmibot-face-ai"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8100
    service_token: str = "change-me"
    # InsightFace buffalo_sc is the minimal model pack containing SCRFD 500M
    # (det_500m.onnx) and ArcFace w600k_mbf. Keep the two component names explicit so the
    # selected models are visible in health/diagnostic responses.
    model_name: str = "buffalo_sc"
    detector_model: str = "scrfd_500m"
    recognizer_model: str = "w600k_mbf"
    # InsightFace resolves packs under <root>/models/<model_name>.
    model_root: str = "/app"
    face_model_version: str = "insightface-buffalo_sc-scrfd_500m-w600k_mbf"
    model_fingerprint: str = ""
    providers: str = "CPUExecutionProvider"
    max_image_size_mb: int = 5
    request_timeout_seconds: int = 10
    max_concurrent_inferences: int = 2
    match_threshold: float = 0.42
    uncertain_threshold: float = 0.34
    min_face_size: int = 40
    min_quality_score: float = 0.35
    depth_min_mm: int = 300
    depth_max_mm: int = 1500
    depth_min_valid_ratio: float = 0.60
    ir_min_value: int = 5
    ir_min_valid_ratio: float = 0.60
    ir_target_mean: float = 40.0
    max_templates_per_request: int = 1000
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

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
