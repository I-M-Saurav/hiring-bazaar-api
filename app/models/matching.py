"""Request/response models for POST /api/match and POST /api/jd (blueprint Section 8)."""

from uuid import UUID

from pydantic import BaseModel, Field


class ConstraintsInput(BaseModel):
    """Hard eligibility rules (Stage 3). Omitted fields fall back to the JD's own values."""
    min_cgpa: float | None = Field(default=None, ge=0, le=10)
    branches: list[str] | None = Field(default=None, description="Allowed branches; empty = all")
    max_backlogs: int | None = Field(default=None, ge=0)


class MatchRequest(BaseModel):
    jd_id: UUID
    constraints: ConstraintsInput | None = None
    stage1_k: int = Field(
        default=25, ge=1, le=100,
        description="Bi-encoder shortlist size reranked by the cross-encoder (blueprint K=25). "
        "The offline evaluation found Stage 1 recall is the bottleneck; larger K trends better.",
    )


class AppliedConstraints(BaseModel):
    min_cgpa: float
    branches: list[str]
    max_backlogs: int


class MatchedCandidate(BaseModel):
    rank: int
    candidate_id: str
    name: str | None
    branch: str | None
    cgpa: float | None
    match_score: float = Field(
        description="Cross-encoder relevance mapped to 0-100 with a sigmoid. A ranking score, not a "
        "calibrated probability"
    )
    cross_encoder_score: float = Field(description="Raw cross-encoder logit (Stage 2)")
    bi_encoder_similarity: float = Field(description="Cosine similarity from Stage 1 retrieval")
    skill_coverage: float = Field(description="Share of the JD's required skills the candidate lists (0-1)")
    matched_skills: list[str]
    missing_skills: list[str]


class MatchResponse(BaseModel):
    jd_id: str
    title: str
    stage1_k: int
    retrieved: int = Field(description="Candidates returned by Stage 1 and reranked by Stage 2")
    eligible: int = Field(description="Candidates left after the Stage 3 hard constraints")
    constraints: AppliedConstraints
    candidates: list[MatchedCandidate]


class JDCreateRequest(BaseModel):
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    required_skills: list[str] = Field(default_factory=list)
    min_cgpa: float = Field(default=0.0, ge=0, le=10)
    allowed_branches: list[str] = Field(default_factory=list, description="Empty = open to all branches")
    max_backlogs: int = Field(default=0, ge=0)
    package_lpa: float | None = Field(default=None, ge=0)
    location: str | None = None
    college_id: UUID | None = Field(default=None, description="College the JD is posted to")


class JDCreateResponse(BaseModel):
    jd_id: str
    preview_match_count: int = Field(
        description="Candidates in the pool (the JD's college, when set) who pass its hard constraints"
    )
