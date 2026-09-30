from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central application configuration.
    All values are loaded from environment variables (.env in development).
    Never hardcode secrets — everything flows through here.
    """

    # App metadata
    app_name: str = "Hiring Bazaar AI - Recruitment Intelligence API"
    api_version: str = "0.1.0"
    environment: str = "development"

    # Supabase (left optional for now — Week 1 Day 7 wires these in)
    supabase_url: str | None = None
    supabase_service_role_key: str | None = None
    supabase_anon_key: str | None = None

    # CORS - which frontend origins can call this API
    cors_allowed_origins: list[str] = [
        "http://localhost:3000",  # Next.js dev server
    ]

    # File upload limits
    max_resume_file_size_mb: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings instance — Settings() is only constructed once per process,
    not on every request. Use as a FastAPI dependency: Depends(get_settings).
    """
    return Settings()