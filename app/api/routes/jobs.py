"""
Job description and matching endpoints (blueprint Section 8):
  POST /api/jd     create a JD, store its embedding, preview the eligible pool
  POST /api/match  bi-encoder retrieval -> cross-encoder rerank -> hard constraints

Auth (app/core/auth.py):
  /jd     recruiters only; the JD is always owned by the calling recruiter.
  /match  the JD's own recruiter, or a TPO of the JD's college. When the JD
          belongs to a college, only that college's candidates are returned
          (a hard constraint, applied with the others after ML ranking).
"""

import math

from fastapi import APIRouter, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, can_manage_jd, require_roles
from app.models.matching import (
    AppliedConstraints,
    JDCreateRequest,
    JDCreateResponse,
    MatchedCandidate,
    MatchRequest,
    MatchResponse,
)
from app.repositories.repository import Repository, get_repository
from app.services.candidate_profile import skill_names
from app.services.constraint_filter import MatchConstraints, apply_constraints, is_eligible
from app.services.embedding_service import get_embedding_service
from app.services.matching_service import MatchingService
from app.services.profile_text_builder import build_jd_text

router = APIRouter(prefix="/api", tags=["jobs"])


@router.post(
    "/jd",
    response_model=JDCreateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a job description, embed it and preview how many candidates qualify",
)
async def create_jd(
    request: JDCreateRequest,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("recruiter")),
) -> JDCreateResponse:
    def work() -> JDCreateResponse:
        jd_text = build_jd_text(request.title, request.description, request.required_skills)
        embedding = get_embedding_service().embed_text(jd_text)
        college_id = str(request.college_id) if request.college_id else None
        stored = repository.insert_jd({
            "title": request.title,
            "description": request.description,
            "required_skills": request.required_skills,
            "min_cgpa": request.min_cgpa,
            "allowed_branches": request.allowed_branches,
            "max_backlogs": request.max_backlogs,
            "package_lpa": request.package_lpa,
            "location": request.location,
            "college_id": college_id,
            "recruiter_id": user.id,  # never taken from the request body
            "status": "active",
            "embedding": embedding,
        })
        constraints = MatchConstraints(
            min_cgpa=request.min_cgpa,
            allowed_branches=request.allowed_branches or None,
            max_backlogs=request.max_backlogs,
        )
        pool = repository.list_candidates_for_eligibility(college_id)
        preview = sum(1 for candidate in pool if is_eligible(candidate, constraints))
        return JDCreateResponse(jd_id=str(stored["id"]), preview_match_count=preview)

    return await run_in_threadpool(work)


def _skill_overlap(candidate_skills: list[str], required: list[str]) -> tuple[float, list[str], list[str]]:
    have = {s.lower() for s in candidate_skills}
    matched = [s for s in required if s.lower() in have]
    missing = [s for s in required if s.lower() not in have]
    coverage = len(matched) / len(required) if required else 0.0
    return round(coverage, 4), matched, missing


@router.post(
    "/match",
    response_model=MatchResponse,
    summary="Rank candidates for a JD: bi-encoder retrieval, cross-encoder rerank, hard constraints",
)
async def match_candidates(
    request: MatchRequest,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("tpo", "recruiter")),
) -> MatchResponse:
    jd_id = str(request.jd_id)

    def work() -> MatchResponse:
        jd = repository.get_jd(jd_id)
        if jd is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"JD {jd_id} not found.")
        if not can_manage_jd(user, jd):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only the JD's recruiter or a TPO of its college can run matching for it.",
            )

        required = skill_names(jd.get("required_skills"))
        overrides = request.constraints
        constraints = MatchConstraints(
            min_cgpa=overrides.min_cgpa if overrides and overrides.min_cgpa is not None
            else float(jd.get("min_cgpa") or 0.0),
            allowed_branches=(overrides.branches if overrides and overrides.branches is not None
                              else list(jd.get("allowed_branches") or [])) or None,
            max_backlogs=overrides.max_backlogs if overrides and overrides.max_backlogs is not None
            else int(jd.get("max_backlogs") or 0),
        )

        ranked = MatchingService(repository).match_candidates_to_jd(
            jd_title=jd["title"],
            jd_description=jd.get("description") or "",
            required_skills=required,
            stage1_k=request.stage1_k,
        )
        profiles = repository.get_candidates([r["candidate_id"] for r in ranked])
        eligible = apply_constraints(ranked, profiles, constraints)
        if jd.get("college_id"):
            # A college's JD is matched only against that college's candidates.
            eligible = [r for r in eligible if profiles[r["candidate_id"]].get("college_id") == jd["college_id"]]

        candidates: list[MatchedCandidate] = []
        for rank, result in enumerate(eligible, start=1):
            profile = profiles[result["candidate_id"]]
            coverage, matched, missing = _skill_overlap(skill_names(profile.get("skills")), required)
            candidates.append(MatchedCandidate(
                rank=rank,
                candidate_id=result["candidate_id"],
                name=profile.get("name"),
                branch=profile.get("branch"),
                cgpa=profile.get("cgpa"),
                match_score=round(100 / (1 + math.exp(-result["cross_encoder_score"])), 2),
                cross_encoder_score=round(result["cross_encoder_score"], 4),
                bi_encoder_similarity=round(result["bi_encoder_similarity"], 4),
                skill_coverage=coverage,
                matched_skills=matched,
                missing_skills=missing,
            ))

        return MatchResponse(
            jd_id=jd_id,
            title=jd["title"],
            stage1_k=request.stage1_k,
            retrieved=len(ranked),
            eligible=len(eligible),
            constraints=AppliedConstraints(
                min_cgpa=constraints.min_cgpa,
                branches=constraints.allowed_branches or [],
                max_backlogs=constraints.max_backlogs,
            ),
            candidates=candidates,
        )

    return await run_in_threadpool(work)
