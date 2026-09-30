from pydantic import BaseModel, Field


class ParsedResumeResponse(BaseModel):
    """
    Response shape for POST /api/parse-resume.
    Mirrors the structured candidate profile from Section 5.1 of the
    blueprint (subset for now — projects/internships/cp_handles are
    added in a later iteration of the parser).
    """

    name: str | None = Field(default=None, description="Candidate's full name")
    email: str | None = Field(default=None, description="Candidate's email address")
    phone: str | None = Field(default=None, description="Candidate's phone number")
    cgpa: float | None = Field(default=None, ge=0.0, le=10.0, description="CGPA on a 10-point scale")
    graduation_year: int | None = Field(default=None, description="Expected/actual graduation year")
    skills: list[str] = Field(default_factory=list, description="Extracted skills, canonical form")
    page_count: int = Field(description="Number of pages in the source PDF")


class ParseErrorResponse(BaseModel):
    detail: str