"""
Turns stored rows (blueprint Section 7 schema) into the inputs the ML
layer needs: profile text for embeddings, and CandidateFeatures for the
readiness models.

JSONB columns are read defensively, because the schema allows either
form:
  candidates.skills          list of names, or list of {"name": ..., "weight": ...}
  candidates.projects        list of {"title", "description", "year", "tech_stack"}
  candidates.internships     list of {"company", "tier", ...}; tier = companies.tier
                             (1 = FAANG ... 3 = service), inverted by
                             compute_internship_tier
  job_descriptions.required_skills   list of names (or {"name": ...})
"""

from dataclasses import dataclass
from typing import Any

from app.repositories.repository import Repository
from app.services.feature_engineering import CandidateFeatures, TargetJD, build_candidate_features
from app.services.profile_text_builder import build_candidate_profile_text
from app.services.synthetic_data_generator import TARGET_JD_POOL


def skill_names(value: Any) -> list[str]:
    """Skill names from a JSONB list of strings or of {"name": ...} objects."""
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            names.append(item.strip())
        elif isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip():
            names.append(item["name"].strip())
    return names


def _dict_list(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def build_profile_text(candidate: dict[str, Any]) -> str:
    """The text embedded for matching (same builder the evaluation used)."""
    return build_candidate_profile_text(
        name=candidate.get("name"),
        skills=skill_names(candidate.get("skills")),
        branch=candidate.get("branch"),
        projects=_dict_list(candidate.get("projects")),
        internships=_dict_list(candidate.get("internships")),
    )


def target_jd_from_row(row: dict[str, Any]) -> TargetJD:
    return TargetJD(
        required_skills=tuple(skill_names(row.get("required_skills"))),
        allowed_branches=tuple(row.get("allowed_branches") or ()),
    )


@dataclass(frozen=True)
class TargetRoles:
    source: str  # "college_active_jds" | "all_active_jds" | "reference_roles"
    count: int


def _target_jds(repository: Repository, college_id: str | None) -> tuple[list[TargetJD], TargetRoles]:
    """
    The JDs a candidate's readiness is measured against: their college's
    active JDs; else all active JDs; else the reference role set the models
    were trained with (so a new deployment with no JDs still gets a
    meaningful score, and the response says which set was used).
    """
    if college_id:
        rows = repository.list_active_jds(college_id)
        if rows:
            return [target_jd_from_row(r) for r in rows], TargetRoles("college_active_jds", len(rows))
    rows = repository.list_active_jds(None)
    if rows:
        return [target_jd_from_row(r) for r in rows], TargetRoles("all_active_jds", len(rows))
    return list(TARGET_JD_POOL), TargetRoles("reference_roles", len(TARGET_JD_POOL))


def load_readiness_features(
    repository: Repository, candidate: dict[str, Any]
) -> tuple[CandidateFeatures, TargetRoles]:
    skills = skill_names(candidate.get("skills"))
    projects = _dict_list(candidate.get("projects"))
    internships = _dict_list(candidate.get("internships"))
    parsed = candidate.get("parsed_profile") if isinstance(candidate.get("parsed_profile"), dict) else {}

    branch = candidate.get("branch")
    college_id = candidate.get("college_id")
    cgpa = candidate.get("cgpa")
    branch_cgpas = repository.get_branch_cgpas(branch, college_id) if branch else []

    # Resume completeness: the six sections, from stored columns with the
    # parser's output as a fallback for fields not copied into columns.
    sections_present = {
        "name": candidate.get("name") or parsed.get("name"),
        "email": candidate.get("email") or parsed.get("email"),
        "cgpa": cgpa if cgpa is not None else parsed.get("cgpa"),
        "skills": skills,
        "projects": projects,
        "internships": internships,
    }

    target_jds, target_roles = _target_jds(repository, college_id)
    features = build_candidate_features(
        # Missing CGPA: no peer comparison is possible, so the percentile is
        # neutral (0.5); the missing CGPA section still lowers resume
        # completeness.
        cgpa=float(cgpa) if cgpa is not None else 0.0,
        branch_cgpas=branch_cgpas if cgpa is not None else [],
        skills=skills,
        cf_rating=candidate.get("cp_rating"),
        projects=projects,
        internships=internships,
        parsed_profile=sections_present,
        jd_skills=[],
        active_applications_count=repository.count_open_applications(candidate["id"]),
        branch=branch,
        target_jds=target_jds,
    )
    return features, target_roles
