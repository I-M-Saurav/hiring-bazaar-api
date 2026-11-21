"""
Authentication and role checks for the API (Supabase Auth, blueprint Section 8).

Token verification
  The frontend signs in with supabase-js and sends the access token as
  "Authorization: Bearer <jwt>". Supabase signs it with the project's
  asymmetric key (ES256); the public keys are published at
  <SUPABASE_URL>/auth/v1/.well-known/jwks.json, so the API verifies tokens
  without holding any secret. Checked: signature, expiry, audience
  ("authenticated") and issuer (<SUPABASE_URL>/auth/v1).

Role
  The role, college and company come from public.users (looked up with the
  verified user id), NOT from claims inside the token. Roles are assigned by
  the signup trigger (always 'candidate') or by scripts/create_staff_user.py,
  so a user cannot grant themselves a role.

Tests override get_token_verifier (to sign with their own key) or
get_current_user (to act as a given user).
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings
from app.repositories.repository import Repository, get_repository

Role = Literal["candidate", "tpo", "recruiter"]
_bearer = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthUser:
    id: str
    email: str | None
    role: Role
    college_id: str | None
    company_id: str | None


class TokenVerifier:
    """Verifies Supabase access tokens against the project's published public keys."""

    ALGORITHMS = ["ES256", "RS256"]

    def __init__(self, supabase_url: str):
        base = supabase_url.rstrip("/")
        self.issuer = f"{base}/auth/v1"
        self._jwks = jwt.PyJWKClient(f"{self.issuer}/.well-known/jwks.json", cache_keys=True)

    def signing_key(self, token: str):
        return self._jwks.get_signing_key_from_jwt(token).key

    def verify(self, token: str) -> dict:
        """Returns the token's claims; raises jwt.PyJWTError if invalid."""
        return jwt.decode(
            token,
            self.signing_key(token),
            algorithms=self.ALGORITHMS,
            audience="authenticated",
            issuer=self.issuer,
            options={"require": ["exp", "sub"]},
        )


@lru_cache
def get_token_verifier() -> TokenVerifier:
    settings = get_settings()
    if not settings.supabase_url:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Authentication is not configured.")
    return TokenVerifier(settings.supabase_url)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail=detail, headers={"WWW-Authenticate": "Bearer"})


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    verifier: TokenVerifier = Depends(get_token_verifier),
    repository: Repository = Depends(get_repository),
) -> AuthUser:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise _unauthorized("Missing bearer token.")
    try:
        claims = await run_in_threadpool(verifier.verify, credentials.credentials)
    except jwt.PyJWTError as exc:
        raise _unauthorized(f"Invalid token: {exc}") from exc

    user = await run_in_threadpool(repository.get_user, claims["sub"])
    if user is None:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "No platform account for this user.")
    return AuthUser(
        id=user["id"],
        email=user.get("email"),
        role=user["role"],
        college_id=user.get("college_id"),
        company_id=user.get("company_id"),
    )


def require_roles(*roles: Role):
    """Dependency factory: the caller must hold one of the given roles."""

    async def dependency(user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if user.role not in roles:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f"This action needs role {' or '.join(roles)}; you are {user.role}.",
            )
        return user

    return dependency


def can_access_candidate(user: AuthUser, candidate: dict) -> bool:
    """Candidates: only themselves. TPOs: candidates of their own college."""
    if user.role == "candidate":
        return candidate["id"] == user.id
    if user.role == "tpo":
        return user.college_id is not None and candidate.get("college_id") == user.college_id
    return False


def can_manage_jd(user: AuthUser, jd: dict) -> bool:
    """The JD's own recruiter, or a TPO of the JD's college."""
    if user.role == "recruiter":
        return jd.get("recruiter_id") == user.id
    if user.role == "tpo":
        return user.college_id is not None and jd.get("college_id") == user.college_id
    return False
