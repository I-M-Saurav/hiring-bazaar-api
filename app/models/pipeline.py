"""Models for shortlists, application stages, the TPO pipeline and batch analytics (Section 8)."""

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

Stage = Literal[
    "shortlisted", "oa_sent", "oa_cleared", "interview_scheduled",
    "interview_done", "offer_made", "accepted", "rejected",
]


# --- Shortlist (TPO/recruiter sends ranked candidates for a JD) ---------------
class ShortlistItem(BaseModel):
    candidate_id: UUID
    match_score: float | None = Field(default=None, description="Score from /api/match, kept on the application")


class ShortlistRequest(BaseModel):
    candidates: list[ShortlistItem] = Field(min_length=1, max_length=200)


class ShortlistResponse(BaseModel):
    jd_id: str
    created: list[str] = Field(description="New application ids")
    already_shortlisted: list[str] = Field(description="Candidate ids that already had an application for this JD")


# --- Stage updates -----------------------------------------------------------
class StageUpdateRequest(BaseModel):
    stage: Stage
    feedback: dict[str, Any] | None = Field(
        default=None, description="Interview notes, appended to interview_feedback with author and time"
    )
    offer_lpa: float | None = Field(default=None, ge=0, description="Only with stage offer_made or accepted")


class Application(BaseModel):
    id: str
    candidate_id: str
    jd_id: str
    stage: Stage
    match_score: float | None = None
    offer_lpa: float | None = None
    interview_feedback: list[dict[str, Any]] = Field(default_factory=list)
    shortlisted_by: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


# --- TPO pipeline -------------------------------------------------------------
class PipelineEntry(BaseModel):
    application_id: str
    candidate_id: str
    candidate_name: str | None
    branch: str | None
    jd_id: str
    jd_title: str | None
    company: str | None
    stage: Stage
    match_score: float | None
    updated_at: str | None


class PipelineResponse(BaseModel):
    college_id: str
    by_stage: dict[str, int]
    entries: list[PipelineEntry]


# --- TPO batch analytics ----------------------------------------------------------
class ReadinessDistribution(BaseModel):
    ready: int = Field(description="overall score > 70")
    needs_prep: int = Field(description="overall score 40-70")
    behind: int = Field(description="overall score < 40")
    not_assessed: int


class BranchStats(BaseModel):
    branch: str
    candidates: int
    assessed: int
    mean_overall: float | None
    mean_shortlisting: float | None
    mean_technical: float | None
    mean_offer: float | None


class PipelineSummary(BaseModel):
    total_applications: int
    by_stage: dict[str, int]
    shortlist_to_interview_rate: float | None
    interview_to_offer_rate: float | None
    offer_acceptance_rate: float | None


class CommonGap(BaseModel):
    feature: str
    label: str
    candidates: int = Field(description="Assessed candidates with this among their top gaps")
    share: float | None


class CandidateFlag(BaseModel):
    candidate_id: str
    name: str | None
    flag: Literal["not_assessed", "stale_profile", "technical_bottleneck"]
    detail: str


class BatchAnalyticsResponse(BaseModel):
    college_id: str
    total_candidates: int
    readiness_distribution: ReadinessDistribution
    mean_overall: float | None
    by_branch: list[BranchStats]
    pipeline: PipelineSummary
    common_gaps: list[CommonGap]
    flags: list[CandidateFlag]
