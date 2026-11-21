"""
Candidate endpoints (blueprint Section 8):
  POST /api/embed-candidate          build profile text, embed, store in pgvector
  GET  /api/readiness/{candidate_id} three sub-scores + SHAP breakdown + top gaps

Auth: a candidate may act only on themselves; a TPO only on candidates of
their own college (app/core/auth.py). Recruiters cannot call these.

Model inference and Supabase calls are synchronous, so each handler runs its
work in a thread pool instead of blocking the event loop.
"""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, can_access_candidate, require_roles
from app.models.candidate import (
    EmbedCandidateRequest,
    EmbedCandidateResponse,
    ReadinessResponse,
    TargetRolesInfo,
)
from app.models.readiness import ReadinessResult
from app.repositories.repository import Repository, get_repository
from app.services.candidate_profile import build_profile_text, load_readiness_features
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.readiness_service import get_readiness_service

router = APIRouter(prefix="/api", tags=["candidates"])


def _not_found(candidate_id: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Candidate {candidate_id} not found.")


def _forbidden() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="You can access only your own profile, or, as a TPO, your college's candidates.",
    )


@router.post(
    "/embed-candidate",
    response_model=EmbedCandidateResponse,
    summary="Embed a candidate profile (all-MiniLM-L6-v2) and store it for HNSW retrieval",
)
async def embed_candidate(
    request: EmbedCandidateRequest,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("candidate", "tpo")),
) -> EmbedCandidateResponse:
    candidate_id = str(request.candidate_id)

    def work() -> EmbedCandidateResponse:
        candidate = repository.get_candidate(candidate_id)
        if candidate is None:
            raise _not_found(candidate_id)
        if not can_access_candidate(user, candidate):
            raise _forbidden()
        profile_text = build_profile_text(candidate)
        if not profile_text:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Candidate profile has no branch, skills, projects or internships to embed.",
            )
        embedding = get_embedding_service().embed_text(profile_text)
        repository.replace_candidate_embedding(candidate_id, embedding, profile_text)
        return EmbedCandidateResponse(
            success=True,
            candidate_id=candidate_id,
            embedding_dim=EmbeddingService.EMBEDDING_DIM,
            profile_text=profile_text,
        )

    return await run_in_threadpool(work)


def _readiness_row(candidate_id: str, result: ReadinessResult, computed_at: str) -> dict:
    """Maps the result onto the readiness_scores columns (Section 7)."""
    stages = {stage.key: stage for stage in result.stages}
    return {
        "candidate_id": candidate_id,
        "shortlisting_score": stages["shortlisting"].probability,
        "technical_score": stages["technical"].probability,
        "offer_score": stages["offer"].probability,
        "overall_score": result.overall_readiness,
        "shap_shortlisting": [c.model_dump() for c in stages["shortlisting"].contributions],
        "shap_technical": [c.model_dump() for c in stages["technical"].contributions],
        "shap_offer": [c.model_dump() for c in stages["offer"].contributions],
        "top_gaps": [g.model_dump() for g in result.top_gaps],
        "computed_at": computed_at,
    }


@router.get(
    "/readiness/{candidate_id}",
    response_model=ReadinessResponse,
    summary="Compute, store and return a candidate's placement readiness with SHAP explanations",
)
async def get_readiness(
    candidate_id: UUID,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("candidate", "tpo")),
) -> ReadinessResponse:
    cid = str(candidate_id)

    def work() -> ReadinessResponse:
        candidate = repository.get_candidate(cid)
        if candidate is None:
            raise _not_found(cid)
        if not can_access_candidate(user, candidate):
            raise _forbidden()
        try:
            service = get_readiness_service()
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

        features, target_roles = load_readiness_features(repository, candidate)
        result = service.assess(features)
        computed_at = datetime.now(timezone.utc).isoformat()
        repository.upsert_readiness(_readiness_row(cid, result, computed_at))
        return ReadinessResponse(
            candidate_id=cid,
            computed_at=computed_at,
            target_roles=TargetRolesInfo(source=target_roles.source, count=target_roles.count),
            readiness=result,
        )

    return await run_in_threadpool(work)
