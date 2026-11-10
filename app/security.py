import secrets

from fastapi import Header, HTTPException, status

from .config import Settings, get_settings


def service_token_dependency(settings: Settings):
    """Create a request dependency bound to one application instance's settings."""
    def require_bound_service_token(authorization: str | None = Header(default=None)) -> None:
        expected = f"Bearer {settings.service_token}"
        if not authorization or not secrets.compare_digest(authorization, expected):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid service token")
    return require_bound_service_token


def require_service_token(authorization: str | None = Header(default=None)) -> None:
    settings = get_settings()
    expected = f"Bearer {settings.service_token}"
    if not authorization or not secrets.compare_digest(authorization, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid service token")
