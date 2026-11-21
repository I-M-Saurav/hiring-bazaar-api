"""Request/response models for candidate endpoints (blueprint Section 8)."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.readiness import ReadinessResult


class EmbedCandidateRequest(BaseModel):
    candidate_id: UUID


class ProjectInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    year: int | None = Field(default=None, ge=1990, le=2100)
    tech_stack: list[str] = Field(default_factory=list, max_length=30)


class InternshipInput(BaseModel):
    company: str = Field(min_length=1, max_length=200)
    role: str | None = Field(default=None, max_length=200)
    tier: int | None = Field(
        default=None, ge=1, le=3, description="companies.tier convention: 1 FAANG/top-tier, 2 product, 3 service"
    )
    year: int | None = Field(default=None, ge=1990, le=2100)
    duration_months: int | None = Field(default=None, ge=0, le=60)


class CandidateProfileUpdate(BaseModel):
    """The candidate's reviewed profile (usually pre-filled from /api/parse-resume)."""
    name: str = Field(min_length=1, max_length=200)
    branch: str | None = Field(default=None, max_length=100)
    batch_year: int | None = Field(default=None, ge=1990, le=2100)
    cgpa: float | None = Field(default=None, ge=0, le=10)
    backlogs: int = Field(default=0, ge=0, le=100)
    cp_rating: int | None = Field(default=None, ge=0, le=4000, description="Codeforces/LeetCode rating")
    cp_platform: str | None = Field(default=None, max_length=50)
    skills: list[str] = Field(default_factory=list, max_length=100)
    projects: list[ProjectInput] = Field(default_factory=list, max_length=20)
    internships: list[InternshipInput] = Field(default_factory=list, max_length=20)


class ProfileSaveResponse(BaseModel):
    candidate_id: str
    skill_depth_score: float
    resume_completeness: float
    cgpa_percentile_in_branch: float | None
    embedded: bool = Field(description="Whether the profile text was re-embedded for matching")
    readiness: "ReadinessResponse"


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


ProfileSaveResponse.model_rebuild()
