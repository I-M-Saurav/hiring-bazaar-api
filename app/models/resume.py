from typing import Literal

from pydantic import BaseModel, Field


class SkillEvidence(BaseModel):
    skill: str
    method: Literal["pattern", "semantic"] = Field(
        description="pattern = vocabulary alias match; semantic = bi-encoder similarity to the vocabulary"
    )
    evidence: str = Field(description="Resume text the skill was found in (the phrase, for semantic matches)")
    score: float | None = Field(default=None, description="Cosine similarity, semantic matches only")


class ParsedProject(BaseModel):
    title: str | None
    organization: str | None
    description: str
    year: int | None
    dates: str | None
    tech_stack: list[str]


class ParsedInternship(BaseModel):
    role: str | None
    company: str | None
    tier: int | None = Field(
        description="companies.tier convention: 1 FAANG/top-tier, 2 product, 3 service; "
        "None when the company is not in the curated list"
    )
    year: int | None
    dates: str | None
    duration_months: int | None
    description: str


class ParsedResumeResponse(BaseModel):
    """
    Response shape for POST /api/parse-resume: the structured candidate
    profile of blueprint Section 5.1.
    """

    name: str | None = Field(default=None, description="Candidate's full name")
    email: str | None = Field(default=None, description="Candidate's email address")
    phone: str | None = Field(default=None, description="Candidate's phone number")
    cgpa: float | None = Field(default=None, ge=0.0, le=10.0, description="CGPA on a 10-point scale")
    branch: str | None = Field(default=None, description="Branch code (CSE, ECE, Electrical, ...)")
    graduation_year: int | None = Field(default=None, description="Expected/actual graduation year")
    skills: list[str] = Field(default_factory=list, description="Extracted skills, canonical form")
    skill_evidence: list[SkillEvidence] = Field(default_factory=list)
    unrecognised_skill_phrases: list[str] = Field(
        default_factory=list,
        description="Skills-section phrases that matched no vocabulary skill (not counted in skills)",
    )
    projects: list[ParsedProject] = Field(default_factory=list)
    internships: list[ParsedInternship] = Field(default_factory=list)
    cp_handles: dict[str, str | int] = Field(
        default_factory=dict,
        description="e.g. {'codeforces': 'handle', 'codeforces_rating': 1655, 'codechef_rating': 1791}",
    )
    sections_found: list[str] = Field(default_factory=list)
    resume_completeness_score: float = Field(description="Share of the 6 expected sections present (0-1)")
    page_count: int = Field(description="Number of pages in the source PDF")


class ParseErrorResponse(BaseModel):
    detail: str
