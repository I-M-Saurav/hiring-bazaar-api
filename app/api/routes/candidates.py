"""
Candidate endpoints (blueprint Section 8):
  POST /api/embed-candidate          build profile text, embed, store in pgvector
  GET  /api/readiness/{candidate_id} three sub-scores + SHAP breakdown + top gaps

Auth: a candidate may act only on themselves; a TPO only on candidates of
their own college (app/core/auth.py). Recruiters cannot call these.

Model inference and Supabase calls are synchronous, so each handler runs its
work in a thread pool instead of blocking the event loop.
"""

import math
from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, can_access_candidate, require_roles
from app.models.candidate import (
    CandidateProfileUpdate,
    EmbedCandidateRequest,
    ProfileSaveResponse,
    EmbedCandidateResponse,
    MatchedJD,
    MatchedJDsResponse,
    ReadinessResponse,
    TargetRolesInfo,
)
from app.models.readiness import ReadinessResult
from app.repositories.repository import Repository, get_repository
from app.services.candidate_profile import build_profile_text, load_readiness_features, skill_names
from app.services.constraint_filter import constraints_from_jd, ineligibility_reasons
from app.services.embedding_service import EmbeddingService, get_embedding_service
from app.services.feature_engineering import (
    compute_cgpa_percentile_in_branch,
    compute_resume_completeness,
    compute_skill_depth_score,
)
from app.services.profile_text_builder import build_jd_text
from app.services.readiness_service import get_readiness_service
from app.services.reranking_service import get_reranking_service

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
        return _compute_and_store_readiness(repository, candidate)

    return await run_in_threadpool(work)


def _compute_and_store_readiness(repository: Repository, candidate: dict) -> ReadinessResponse:
    """Runs the three models + SHAP for a stored candidate and upserts readiness_scores."""
    try:
        service = get_readiness_service()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

    features, target_roles = load_readiness_features(repository, candidate)
    result = service.assess(features)
    computed_at = datetime.now(timezone.utc).isoformat()
    repository.upsert_readiness(_readiness_row(candidate["id"], result, computed_at))
    return ReadinessResponse(
        candidate_id=candidate["id"],
        computed_at=computed_at,
        target_roles=TargetRolesInfo(source=target_roles.source, count=target_roles.count),
        readiness=result,
    )


@router.put(
    "/candidate/profile",
    response_model=ProfileSaveResponse,
    summary="Save the signed-in candidate's profile, re-embed it and recompute readiness",
)
async def save_profile(
    profile: CandidateProfileUpdate,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("candidate")),
) -> ProfileSaveResponse:
    """
    The write half of resume onboarding (blueprint Section 3.1, step 2): the
    candidate reviews what /api/parse-resume extracted, corrects it, and
    saves. Derived columns (skill_depth_score, resume_completeness,
    cgpa_percentile_in_branch) are computed here, the profile is re-embedded
    so matching sees the new version, and readiness is recomputed.
    """

    def work() -> ProfileSaveResponse:
        existing = repository.get_candidate(user.id)
        if existing is None:
            raise _not_found(user.id)

        skills = list(dict.fromkeys(s.strip() for s in profile.skills if s.strip()))  # de-duplicate, keep order
        projects = [p.model_dump() for p in profile.projects]
        internships = [i.model_dump() for i in profile.internships]
        completeness = compute_resume_completeness({
            "name": profile.name, "email": existing.get("email"), "cgpa": profile.cgpa,
            "skills": skills, "projects": projects, "internships": internships,
        })
        percentile = None
        if profile.cgpa is not None and profile.branch:
            peers = repository.get_branch_cgpas(profile.branch, existing.get("college_id"))
            # The candidate's own previous CGPA is in the peer list if they were
            # already saved in this branch; replace it with the new value.
            if existing.get("branch") == profile.branch and existing.get("cgpa") in peers:
                peers.remove(existing["cgpa"])
            percentile = compute_cgpa_percentile_in_branch(profile.cgpa, peers + [profile.cgpa])

        fields = {
            "name": profile.name.strip(),
            "branch": profile.branch,
            "batch_year": profile.batch_year,
            "cgpa": profile.cgpa,
            "backlogs": profile.backlogs,
            "cp_rating": profile.cp_rating,
            "cp_platform": profile.cp_platform,
            "skills": skills,
            "projects": projects,
            "internships": internships,
            "skill_depth_score": compute_skill_depth_score(skills),
            "resume_completeness": completeness,
            "cgpa_percentile_in_branch": percentile,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        repository.update_candidate(user.id, fields)
        candidate = {**existing, **fields, "id": user.id}

        profile_text = build_profile_text(candidate)
        if profile_text:
            repository.replace_candidate_embedding(user.id, get_embedding_service().embed_text(profile_text), profile_text)

        return ProfileSaveResponse(
            candidate_id=user.id,
            skill_depth_score=fields["skill_depth_score"],
            resume_completeness=completeness,
            cgpa_percentile_in_branch=percentile,
            embedded=bool(profile_text),
            readiness=_compute_and_store_readiness(repository, candidate),
        )

    return await run_in_threadpool(work)


@router.get(
    "/candidate/matched-jds",
    response_model=MatchedJDsResponse,
    summary="Active JDs for the signed-in candidate, with personal match scores and eligibility",
)
async def matched_jds(
    location: str | None = Query(default=None, description="Substring match on the JD location"),
    min_package_lpa: float | None = Query(default=None, ge=0),
    eligible_only: bool = Query(default=False),
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("candidate")),
) -> MatchedJDsResponse:
    """
    The JD feed (blueprint Sections 3.1 and 8). Visible JDs are the active
    ones posted to the candidate's college or to no college in particular.
    Each is scored with the cross-encoder on (JD text, candidate profile
    text), the same pair order /api/match ranks with, so a candidate's view
    and the recruiter's view agree.
    """

    def work() -> MatchedJDsResponse:
        candidate = repository.get_candidate(user.id)
        if candidate is None:
            raise _not_found(user.id)

        jds = [
            jd for jd in repository.list_active_jds(None)
            if jd.get("college_id") in (None, candidate.get("college_id"))
        ]
        if location:
            jds = [jd for jd in jds if location.lower() in (jd.get("location") or "").lower()]
        if min_package_lpa is not None:
            jds = [jd for jd in jds if (jd.get("package_lpa") or 0) >= min_package_lpa]

        reasons = {jd["id"]: ineligibility_reasons(candidate, constraints_from_jd(jd)) for jd in jds}
        if eligible_only:
            jds = [jd for jd in jds if not reasons[jd["id"]]]

        profile_text = build_profile_text(candidate) or "No profile information."
        required = {jd["id"]: skill_names(jd.get("required_skills")) for jd in jds}
        logits = get_reranking_service().score_pairs([
            (build_jd_text(jd["title"], jd.get("description") or "", required[jd["id"]]), profile_text)
            for jd in jds
        ])
        stages = {a["jd_id"]: a["stage"] for a in repository.list_applications(candidate_ids=[user.id])}
        have = {s.lower() for s in skill_names(candidate.get("skills"))}

        feed: list[MatchedJD] = []
        for jd, logit in zip(jds, logits):
            needed = required[jd["id"]]
            matched = [s for s in needed if s.lower() in have]
            feed.append(MatchedJD(
                jd_id=jd["id"],
                title=jd["title"],
                location=jd.get("location"),
                package_lpa=jd.get("package_lpa"),
                match_score=round(100 / (1 + math.exp(-logit)), 2),
                skill_coverage=round(len(matched) / len(needed), 4) if needed else 0.0,
                matched_skills=matched,
                missing_skills=[s for s in needed if s.lower() not in have],
                eligible=not reasons[jd["id"]],
                ineligible_reasons=reasons[jd["id"]],
                application_stage=stages.get(jd["id"]),
            ))
        feed.sort(key=lambda item: item.match_score, reverse=True)
        return MatchedJDsResponse(candidate_id=user.id, total=len(feed), jds=feed)

    return await run_in_threadpool(work)
