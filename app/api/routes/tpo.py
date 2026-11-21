"""
TPO endpoints (blueprint Sections 3.2 and 8), scoped to the TPO's college:
  GET /api/tpo/batch-analytics   readiness distribution, branch stats,
                                 pipeline conversion, common gaps, flags
  GET /api/tpo/pipeline          every student's applications, by stage
"""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, require_roles
from app.models.pipeline import BatchAnalyticsResponse, PipelineEntry, PipelineResponse, Stage
from app.repositories.repository import Repository, get_repository
from app.services.batch_analytics import compute_batch_analytics
from app.services.pipeline import ALL_STAGES

router = APIRouter(prefix="/api/tpo", tags=["tpo"])


def _college_of(user: AuthUser) -> str:
    if not user.college_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This TPO account is not linked to a college.")
    return user.college_id


@router.get(
    "/batch-analytics",
    response_model=BatchAnalyticsResponse,
    summary="Batch readiness distribution, branch stats, pipeline summary, common gaps and flags",
)
async def batch_analytics(
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("tpo")),
) -> BatchAnalyticsResponse:
    college_id = _college_of(user)

    def work() -> BatchAnalyticsResponse:
        candidates = repository.list_college_candidates(college_id)
        ids = [c["id"] for c in candidates]
        analytics = compute_batch_analytics(
            candidates,
            repository.list_readiness(ids) if ids else [],
            repository.list_applications(candidate_ids=ids) if ids else [],
        )
        return BatchAnalyticsResponse(college_id=college_id, **analytics)

    return await run_in_threadpool(work)


@router.get(
    "/pipeline",
    response_model=PipelineResponse,
    summary="All students across all active companies, by stage",
)
async def pipeline(
    jd_id: str | None = Query(default=None, description="Only this JD"),
    stage: Stage | None = Query(default=None, description="Only this stage"),
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("tpo")),
) -> PipelineResponse:
    college_id = _college_of(user)

    def work() -> PipelineResponse:
        candidates = {c["id"]: c for c in repository.list_college_candidates(college_id)}
        applications = repository.list_applications(candidate_ids=list(candidates), jd_id=jd_id) if candidates else []
        jds = repository.get_jds(sorted({a["jd_id"] for a in applications}))
        companies = repository.company_names_for_recruiters(
            sorted({jd["recruiter_id"] for jd in jds.values() if jd.get("recruiter_id")})
        )

        entries = []
        for a in applications:
            if stage and a["stage"] != stage:
                continue
            jd = jds.get(a["jd_id"], {})
            candidate = candidates[a["candidate_id"]]
            entries.append(PipelineEntry(
                application_id=a["id"],
                candidate_id=a["candidate_id"],
                candidate_name=candidate.get("name"),
                branch=candidate.get("branch"),
                jd_id=a["jd_id"],
                jd_title=jd.get("title"),
                company=companies.get(jd.get("recruiter_id")),
                stage=a["stage"],
                match_score=a.get("match_score"),
                updated_at=a.get("updated_at"),
            ))
        entries.sort(key=lambda e: (ALL_STAGES.index(e.stage), e.updated_at or ""), reverse=False)
        by_stage = {s: sum(1 for e in entries if e.stage == s) for s in ALL_STAGES}
        return PipelineResponse(college_id=college_id, by_stage=by_stage, entries=entries)

    return await run_in_threadpool(work)
