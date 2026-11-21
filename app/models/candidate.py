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


class ReadinessResponse(BaseModel):
    candidate_id: str
    computed_at: str
    target_roles: TargetRolesInfo
    readiness: ReadinessResult
