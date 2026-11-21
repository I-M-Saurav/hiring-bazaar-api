"""
Application pipeline endpoints (blueprint Sections 3.2, 3.3 and 8):
  POST  /api/jd/{jd_id}/shortlist       send ranked candidates to the JD's pipeline
  PATCH /api/application/{id}/stage     move an application forward, record feedback

Shortlist is the "TPO reviews -> sends to recruiter in one click" step of
Section 3.2; the blueprint's endpoint list has no route for it, so it is
added here. It creates applications rows (stage 'shortlisted').

Auth: the JD's recruiter, or a TPO of the JD's college (shortlist) / of the
candidate's college (stage updates). Hard constraints are re-checked on
shortlist, so a candidate who fails the JD's rules cannot be pushed in.
"""

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool

from app.core.auth import AuthUser, can_manage_jd, require_roles
from app.models.pipeline import (
    Application,
    ShortlistRequest,
    ShortlistResponse,
    StageUpdateRequest,
)
from app.repositories.repository import Repository, get_repository
from app.services.constraint_filter import constraints_from_jd, ineligibility_reasons
from app.services.pipeline import transition_error

router = APIRouter(prefix="/api", tags=["pipeline"])


def _feedback_list(value: Any) -> list[dict[str, Any]]:
    """interview_feedback is stored as a list of entries; tolerate legacy shapes."""
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def _application(row: dict[str, Any]) -> Application:
    return Application(**{**row, "interview_feedback": _feedback_list(row.get("interview_feedback"))})


@router.post(
    "/jd/{jd_id}/shortlist",
    response_model=ShortlistResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Send ranked candidates to a JD's pipeline (creates 'shortlisted' applications)",
)
async def shortlist(
    jd_id: UUID,
    request: ShortlistRequest,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("tpo", "recruiter")),
) -> ShortlistResponse:
    jid = str(jd_id)

    def work() -> ShortlistResponse:
        jd = repository.get_jd(jid)
        if jd is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"JD {jid} not found.")
        if not can_manage_jd(user, jd):
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the JD's recruiter or a TPO of its college can shortlist for it.")
        if jd.get("status") != "active":
            raise HTTPException(status.HTTP_409_CONFLICT, f"The JD is {jd.get('status')}; only active JDs take shortlists.")

        items = {str(item.candidate_id): item for item in request.candidates}
        profiles = repository.get_candidates(list(items))
        constraints = constraints_from_jd(jd)
        problems: dict[str, list[str]] = {}
        for cid in items:
            profile = profiles.get(cid)
            if profile is None:
                problems[cid] = ["candidate not found"]
                continue
            reasons = ineligibility_reasons(profile, constraints)
            if jd.get("college_id") and profile.get("college_id") != jd["college_id"]:
                reasons.append("not in the JD's college")
            if reasons:
                problems[cid] = reasons
        if problems:
            # All or nothing: a partial shortlist would be easy to miss.
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_ENTITY,
                {"message": "Some candidates cannot be shortlisted for this JD.", "candidates": problems},
            )

        existing = {a["candidate_id"] for a in repository.list_applications(candidate_ids=list(items), jd_id=jid)}
        now = datetime.now(timezone.utc).isoformat()
        created = repository.insert_applications([
            {
                "candidate_id": cid,
                "jd_id": jid,
                "match_score": item.match_score,
                "stage": "shortlisted",
                "shortlisted_by": user.id,
                "created_at": now,
                "updated_at": now,
            }
            for cid, item in items.items() if cid not in existing
        ])
        return ShortlistResponse(
            jd_id=jid,
            created=[row["id"] for row in created],
            already_shortlisted=sorted(cid for cid in items if cid in existing),
        )

    return await run_in_threadpool(work)


@router.patch(
    "/application/{application_id}/stage",
    response_model=Application,
    summary="Move an application to a new stage and optionally record interview feedback",
)
async def update_stage(
    application_id: UUID,
    request: StageUpdateRequest,
    repository: Repository = Depends(get_repository),
    user: AuthUser = Depends(require_roles("tpo", "recruiter")),
) -> Application:
    aid = str(application_id)

    def work() -> Application:
        application = repository.get_application(aid)
        if application is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Application {aid} not found.")

        if user.role == "recruiter":
            jd = repository.get_jd(application["jd_id"]) or {}
            allowed = jd.get("recruiter_id") == user.id
        else:
            candidate = repository.get_candidate(application["candidate_id"]) or {}
            allowed = user.college_id is not None and candidate.get("college_id") == user.college_id
        if not allowed:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                "Only the JD's recruiter or a TPO of the candidate's college can update this application.",
            )

        error = transition_error(application["stage"], request.stage)
        if error:
            raise HTTPException(status.HTTP_409_CONFLICT, error)
        if request.offer_lpa is not None and request.stage not in ("offer_made", "accepted"):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "offer_lpa can be set only with offer_made or accepted.")

        now = datetime.now(timezone.utc).isoformat()
        fields: dict[str, Any] = {"stage": request.stage, "updated_at": now}
        if request.feedback is not None:
            fields["interview_feedback"] = _feedback_list(application.get("interview_feedback")) + [{
                "stage": request.stage,
                "by": user.id,
                "role": user.role,
                "at": now,
                "notes": request.feedback,
            }]
        if request.offer_lpa is not None:
            fields["offer_lpa"] = request.offer_lpa
        return _application(repository.update_application(aid, fields))

    return await run_in_threadpool(work)
