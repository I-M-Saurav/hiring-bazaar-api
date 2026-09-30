"""
Builds the natural-language text representation of a candidate profile
that gets fed into the bi-encoder for embedding.

Why this matters: sentence-transformer models are trained on natural
language, not structured JSON. Converting a candidate's structured data
into a coherent text description (rather than embedding raw JSON or a
comma-separated skill list) produces semantically richer embeddings —
the model can pick up on relationships between skills, role context,
and project descriptions the way it would in any other sentence.
"""


def build_candidate_profile_text(
    name: str | None,
    skills: list[str],
    branch: str | None = None,
    projects: list[dict] | None = None,
    internships: list[dict] | None = None,
) -> str:
    parts: list[str] = []

    if branch:
        parts.append(f"Candidate is a {branch} student.")

    if skills:
        parts.append(f"Skills: {', '.join(skills)}.")

    if projects:
        for project in projects:
            title = project.get("title", "")
            description = project.get("description", "")
            tech_stack = project.get("tech_stack", [])
            tech_str = f" Technologies used: {', '.join(tech_stack)}." if tech_stack else ""
            parts.append(f"Project - {title}: {description}.{tech_str}")

    if internships:
        for internship in internships:
            company = internship.get("company", "")
            parts.append(f"Interned at {company}.")

    return " ".join(parts)


def build_jd_text(title: str, description: str, required_skills: list[str]) -> str:
    """
    Builds the text representation of a job description for embedding.
    Symmetric to build_candidate_profile_text — both sides of the
    matching pipeline (candidate and JD) need to be embedded in a
    comparable "shape" of text for cosine similarity to be meaningful.
    """
    parts = [f"Job title: {title}.", description]
    if required_skills:
        parts.append(f"Required skills: {', '.join(required_skills)}.")
    return " ".join(parts)