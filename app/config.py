from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "hsmibot-face-ai"
    app_env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8100
    service_token: str = "change-me"
    model_name: str = "buffalo_l"
    model_root: str = "/app/models"
    face_model_version: str = "insightface-buffalo_l"
    providers: str = "CPUExecutionProvider"
    max_image_size_mb: int = 5
    request_timeout_seconds: int = 10
    max_concurrent_inferences: int = 2
    match_threshold: float = 0.42
    uncertain_threshold: float = 0.34
    min_face_size: int = 40
    max_templates_per_request: int = 1000
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    @property
    def max_image_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @property
    def provider_list(self) -> list[str]:
        return [item.strip() for item in self.providers.split(",") if item.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
