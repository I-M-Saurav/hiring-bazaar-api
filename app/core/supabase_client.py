"""
Supabase client singleton. Uses the service_role key since backend
operations (writing embeddings, computing readiness scores) need to
bypass Row Level Security — RLS is meant to restrict direct client-side
(frontend) access, not our own trusted backend service.
"""

from functools import lru_cache

from supabase import Client, create_client

from app.core.config import get_settings


@lru_cache
def get_supabase_client() -> Client:
    settings = get_settings()

    if not settings.supabase_url or not settings.supabase_service_role_key:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set in .env "
            "before using the Supabase client."
        )

    return create_client(settings.supabase_url, settings.supabase_service_role_key)