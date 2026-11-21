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
    api_version: str = "0.2.0"
    environment: str = "development"  # "production" hides /docs and internal error details

    # Supabase
    supabase_url: str | None = None
    supabase_service_role_key: str | None = None
    supabase_anon_key: str | None = None

    # CORS - which frontend origins can call this API. CORS_ALLOWED_ORIGINS
    # takes comma-separated URLs (https://a.vercel.app,http://localhost:3000)
    # or a JSON list. Kept as a plain string so a hand-typed value can never
    # crash startup the way a list field does on invalid JSON.
    cors_allowed_origins: str = "http://localhost:3000"

    # Load every model at startup (in a background thread) instead of on first use
    warm_up_models: bool = True

    # File upload limits
    max_resume_file_size_mb: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    @property
    def cors_origins(self) -> list[str]:
        """CORS_ALLOWED_ORIGINS as a list: JSON-list or comma-separated, quotes and trailing slashes stripped."""
        raw = self.cors_allowed_origins.strip()
        if raw.startswith("[") and raw.endswith("]"):
            raw = raw[1:-1]
        origins = [part.strip().strip("'\"").rstrip("/") for part in raw.split(",")]
        return [origin for origin in origins if origin]


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings instance — Settings() is only constructed once per process,
    not on every request. Use as a FastAPI dependency: Depends(get_settings).
    """
    return Settings()
