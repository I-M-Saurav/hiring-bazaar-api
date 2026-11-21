"""Request/response models for candidate endpoints (blueprint Section 8)."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.readiness import ReadinessResult


class EmbedCandidateRequest(BaseModel):
    candidate_id: UUID


class EmbedCandidateResponse(BaseModel):
    success: bool
    candidate_id: str
    embedding_dim: int
    profile_text: str = Field(description="The text that was embedded and stored")


class TargetRolesInfo(BaseModel):
    source: Literal["college_active_jds", "all_active_jds", "reference_roles"] = Field(
        description="Which JD set the skill-match and branch-eligibility features were measured against"
    )
    count: int


class MatchedJD(BaseModel):
    jd_id: str
    title: str
    location: str | None
    package_lpa: float | None
    match_score: float = Field(description="Cross-encoder relevance of the candidate to the JD, 0-100 (sigmoid)")
    skill_coverage: float = Field(description="Share of the JD's required skills the candidate lists (0-1)")
    matched_skills: list[str]
    missing_skills: list[str]
    eligible: bool
    ineligible_reasons: list[str] = Field(description="Hard rules the candidate fails, in words")
    application_stage: str | None = Field(description="Current stage if the candidate already has an application")


class MatchedJDsResponse(BaseModel):
    candidate_id: str
    total: int
    jds: list[MatchedJD]


class ReadinessResponse(BaseModel):
    candidate_id: str
    computed_at: str
    target_roles: TargetRolesInfo
    readiness: ReadinessResult
