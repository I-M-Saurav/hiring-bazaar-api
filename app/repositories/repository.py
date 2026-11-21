"""
Data access for the API (blueprint Section 7 schema).

Endpoints depend on the Repository protocol, not on Supabase directly:
  - SupabaseRepository is the production implementation (service_role key,
    bypasses RLS - see core/supabase_client.py).
  - Tests swap in an in-memory implementation via FastAPI dependency
    overrides, so the API and the ML layer can be tested without a live
    database.

Every Supabase call goes through _run(), which turns network and
PostgREST failures into RepositoryUnavailableError; the API maps that to
HTTP 503 instead of leaking a stack trace.

The schema is used as-is (no schema changes):
  - candidate_embeddings has no primary key, so storing an embedding
    deletes the candidate's existing rows and inserts a fresh one.
  - candidates has no college_id; it comes from users via the
    candidates.id -> users.id foreign key.
"""

from collections.abc import Callable
from functools import lru_cache
from typing import Any, Protocol, TypeVar

import httpx
from postgrest.exceptions import APIError

from app.core.supabase_client import get_supabase_client

T = TypeVar("T")

OPEN_APPLICATION_STAGES = (
    "shortlisted", "oa_sent", "oa_cleared", "interview_scheduled", "interview_done", "offer_made",
)


class RepositoryUnavailableError(RuntimeError):
    """The database could not be reached or rejected the request."""


class Repository(Protocol):
    def get_user(self, user_id: str) -> dict[str, Any] | None:
        """users row: id, email, role, college_id, company_id."""

    def get_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        """Candidate row plus `email` and `college_id` from users."""

    def get_candidates(self, candidate_ids: list[str]) -> dict[str, dict[str, Any]]:
        """candidate_id -> candidate row (with college_id from users), for the given ids."""

    def list_candidates_for_eligibility(self, college_id: str | None) -> list[dict[str, Any]]:
        """id, cgpa, branch, backlogs for every candidate (optionally one college)."""

    def get_branch_cgpas(self, branch: str, college_id: str | None) -> list[float]:
        """CGPAs of candidates in the same branch (and college, when known)."""

    def count_open_applications(self, candidate_id: str) -> int:
        """Applications not yet accepted or rejected."""

    def list_active_jds(self, college_id: str | None) -> list[dict[str, Any]]:
        """Active job descriptions (for one college when given)."""

    def get_jd(self, jd_id: str) -> dict[str, Any] | None:
        """One job description row."""

    def insert_jd(self, row: dict[str, Any]) -> dict[str, Any]:
        """Inserts a job description and returns the stored row."""

    def replace_candidate_embedding(self, candidate_id: str, embedding: list[float], profile_text: str) -> None:
        """Stores the candidate's (single) embedding row."""

    def search_similar_candidates(self, query_embedding: list[float], k: int) -> list[dict[str, Any]]:
        """HNSW cosine search: rows with candidate_id, similarity, profile_text."""

    def upsert_readiness(self, row: dict[str, Any]) -> None:
        """Writes one readiness_scores row (primary key candidate_id)."""

    def list_college_candidates(self, college_id: str) -> list[dict[str, Any]]:
        """id, name, branch, cgpa, updated_at for every candidate of a college."""

    def list_readiness(self, candidate_ids: list[str]) -> list[dict[str, Any]]:
        """readiness_scores rows for the given candidates."""

    def get_jds(self, jd_ids: list[str]) -> dict[str, dict[str, Any]]:
        """jd_id -> id, title, college_id, recruiter_id, status."""

    def company_names_for_recruiters(self, recruiter_ids: list[str]) -> dict[str, str | None]:
        """recruiter user id -> company name (None when unknown)."""

    def list_applications(
        self, candidate_ids: list[str] | None = None, jd_id: str | None = None
    ) -> list[dict[str, Any]]:
        """applications rows, filtered by candidates and/or one JD."""

    def get_application(self, application_id: str) -> dict[str, Any] | None:
        """One applications row."""

    def insert_applications(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Inserts applications rows and returns them."""

    def update_application(self, application_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        """Updates one application and returns the stored row."""

    def update_candidate(self, candidate_id: str, fields: dict[str, Any]) -> None:
        """Updates the candidate's profile columns."""


_IN_CHUNK = 200  # keep PostgREST URLs short for large in_() filters


def _chunks(items: list[str]) -> list[list[str]]:
    return [items[i:i + _IN_CHUNK] for i in range(0, len(items), _IN_CHUNK)]


class SupabaseRepository:
    def __init__(self) -> None:
        self._client = get_supabase_client()

    @staticmethod
    def _run(operation: Callable[[], T]) -> T:
        try:
            return operation()
        except (httpx.HTTPError, APIError, OSError) as exc:
            raise RepositoryUnavailableError(f"Database request failed: {exc}") from exc

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        response = self._run(lambda: (
            self._client.table("users")
            .select("id, email, role, college_id, company_id")
            .eq("id", user_id)
            .limit(1)
            .execute()
        ))
        return dict(response.data[0]) if response.data else None

    def get_candidate(self, candidate_id: str) -> dict[str, Any] | None:
        response = self._run(lambda: (
            self._client.table("candidates")
            .select("*, users(email, college_id)")
            .eq("id", candidate_id)
            .limit(1)
            .execute()
        ))
        if not response.data:
            return None
        row = dict(response.data[0])
        user = row.pop("users", None) or {}
        row["email"] = user.get("email")
        row["college_id"] = user.get("college_id")
        return row

    def get_candidates(self, candidate_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not candidate_ids:
            return {}
        response = self._run(lambda: (
            self._client.table("candidates")
            .select("id, name, branch, cgpa, backlogs, skills, users(college_id)")
            .in_("id", candidate_ids)
            .execute()
        ))
        rows: dict[str, dict[str, Any]] = {}
        for row in response.data:
            row = dict(row)
            row["college_id"] = (row.pop("users", None) or {}).get("college_id")
            rows[row["id"]] = row
        return rows

    def list_candidates_for_eligibility(self, college_id: str | None) -> list[dict[str, Any]]:
        def query():
            if college_id:
                return (
                    self._client.table("candidates")
                    .select("id, cgpa, branch, backlogs, users!inner(college_id)")
                    .eq("users.college_id", college_id)
                    .execute()
                )
            return self._client.table("candidates").select("id, cgpa, branch, backlogs").execute()
        return list(self._run(query).data)

    def get_branch_cgpas(self, branch: str, college_id: str | None) -> list[float]:
        def query():
            if college_id:
                return (
                    self._client.table("candidates")
                    .select("cgpa, users!inner(college_id)")
                    .eq("branch", branch)
                    .eq("users.college_id", college_id)
                    .execute()
                )
            return self._client.table("candidates").select("cgpa").eq("branch", branch).execute()
        return [float(row["cgpa"]) for row in self._run(query).data if row.get("cgpa") is not None]

    def count_open_applications(self, candidate_id: str) -> int:
        response = self._run(lambda: (
            self._client.table("applications")
            .select("id", count="exact")
            .eq("candidate_id", candidate_id)
            .in_("stage", list(OPEN_APPLICATION_STAGES))
            .execute()
        ))
        return int(response.count or 0)

    def list_active_jds(self, college_id: str | None) -> list[dict[str, Any]]:
        def query():
            q = (
                self._client.table("job_descriptions")
                .select("id, title, description, required_skills, min_cgpa, allowed_branches, max_backlogs, "
                        "package_lpa, location, college_id, recruiter_id, status")
                .eq("status", "active")
            )
            if college_id:
                q = q.eq("college_id", college_id)
            return q.execute()
        return list(self._run(query).data)

    def get_jd(self, jd_id: str) -> dict[str, Any] | None:
        response = self._run(lambda: (
            self._client.table("job_descriptions")
            .select("id, title, description, required_skills, min_cgpa, allowed_branches, "
                    "max_backlogs, college_id, recruiter_id, status")
            .eq("id", jd_id)
            .limit(1)
            .execute()
        ))
        return dict(response.data[0]) if response.data else None

    def insert_jd(self, row: dict[str, Any]) -> dict[str, Any]:
        response = self._run(lambda: self._client.table("job_descriptions").insert(row).execute())
        return dict(response.data[0])

    def replace_candidate_embedding(self, candidate_id: str, embedding: list[float], profile_text: str) -> None:
        self._run(lambda: (
            self._client.table("candidate_embeddings").delete().eq("candidate_id", candidate_id).execute()
        ))
        self._run(lambda: (
            self._client.table("candidate_embeddings")
            .insert({"candidate_id": candidate_id, "embedding": embedding, "profile_text": profile_text})
            .execute()
        ))

    def search_similar_candidates(self, query_embedding: list[float], k: int) -> list[dict[str, Any]]:
        response = self._run(lambda: (
            self._client.rpc("match_candidates", {"query_embedding": query_embedding, "match_count": k}).execute()
        ))
        return list(response.data)

    def upsert_readiness(self, row: dict[str, Any]) -> None:
        self._run(lambda: self._client.table("readiness_scores").upsert(row, on_conflict="candidate_id").execute())

    def list_college_candidates(self, college_id: str) -> list[dict[str, Any]]:
        response = self._run(lambda: (
            self._client.table("candidates")
            .select("id, name, branch, cgpa, updated_at, users!inner(college_id)")
            .eq("users.college_id", college_id)
            .execute()
        ))
        return [{k: v for k, v in row.items() if k != "users"} for row in response.data]

    def list_readiness(self, candidate_ids: list[str]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for chunk in _chunks(candidate_ids):
            rows += self._run(lambda: (
                self._client.table("readiness_scores").select("*").in_("candidate_id", chunk).execute()
            )).data
        return rows

    def get_jds(self, jd_ids: list[str]) -> dict[str, dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for chunk in _chunks(jd_ids):
            for row in self._run(lambda: (
                self._client.table("job_descriptions")
                .select("id, title, college_id, recruiter_id, status")
                .in_("id", chunk)
                .execute()
            )).data:
                rows[row["id"]] = row
        return rows

    def company_names_for_recruiters(self, recruiter_ids: list[str]) -> dict[str, str | None]:
        names: dict[str, str | None] = {}
        for chunk in _chunks([r for r in recruiter_ids if r]):
            for row in self._run(lambda: (
                self._client.table("users").select("id, companies(name)").in_("id", chunk).execute()
            )).data:
                names[row["id"]] = (row.get("companies") or {}).get("name")
        return names

    def list_applications(
        self, candidate_ids: list[str] | None = None, jd_id: str | None = None
    ) -> list[dict[str, Any]]:
        def query(chunk: list[str] | None):
            q = self._client.table("applications").select("*")
            if chunk is not None:
                q = q.in_("candidate_id", chunk)
            if jd_id:
                q = q.eq("jd_id", jd_id)
            return q.execute()

        if candidate_ids is None:
            return list(self._run(lambda: query(None)).data)
        rows: list[dict[str, Any]] = []
        for chunk in _chunks(candidate_ids):
            rows += self._run(lambda: query(chunk)).data
        return rows

    def get_application(self, application_id: str) -> dict[str, Any] | None:
        response = self._run(lambda: (
            self._client.table("applications").select("*").eq("id", application_id).limit(1).execute()
        ))
        return dict(response.data[0]) if response.data else None

    def insert_applications(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        return list(self._run(lambda: self._client.table("applications").insert(rows).execute()).data)

    def update_application(self, application_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        response = self._run(lambda: (
            self._client.table("applications").update(fields).eq("id", application_id).execute()
        ))
        return dict(response.data[0])

    def update_candidate(self, candidate_id: str, fields: dict[str, Any]) -> None:
        self._run(lambda: self._client.table("candidates").update(fields).eq("id", candidate_id).execute())


@lru_cache
def get_supabase_repository() -> SupabaseRepository:
    return SupabaseRepository()


def get_repository() -> Repository:
    """FastAPI dependency. Tests override it with an in-memory implementation."""
    try:
        return get_supabase_repository()
    except RuntimeError as exc:  # missing SUPABASE_* settings
        raise RepositoryUnavailableError(str(exc)) from exc
