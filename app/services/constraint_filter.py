"""
Stage 3 of the matching pipeline (Section 5.2): hard constraint filter.

Applied AFTER ML ranking (bi-encoder + cross-encoder), not mixed into
it. CGPA cutoffs, branch restrictions, and backlog limits are legal/
policy decisions set by the recruiter — not relevance signals. Mixing
deterministic business rules into a learned ranking model would distort
the model's learned representations, so this stays a separate,
non-ML, rule-based filtering step.
"""

from dataclasses import dataclass

from app.services.feature_engineering import normalize_branch


@dataclass
class MatchConstraints:
    min_cgpa: float = 0.0
    allowed_branches: list[str] | None = None  # None or empty = no restriction
    max_backlogs: int = 0


def ineligibility_reasons(profile: dict, constraints: MatchConstraints) -> list[str]:
    """
    Every hard rule the candidate fails, in words (empty = eligible). A
    missing CGPA cannot be verified against a cutoff, so it fails any
    positive min_cgpa. Branch names are compared via normalize_branch
    ("Computer Science" == "CSE").
    """
    reasons: list[str] = []
    cgpa = profile.get("cgpa")
    if constraints.min_cgpa > 0:
        if cgpa is None:
            reasons.append(f"CGPA not on profile; the cutoff is {constraints.min_cgpa:g}")
        elif cgpa < constraints.min_cgpa:
            reasons.append(f"CGPA {cgpa:g} is below the {constraints.min_cgpa:g} cutoff")

    if constraints.allowed_branches:
        allowed = {normalize_branch(b) for b in constraints.allowed_branches}
        if normalize_branch(profile.get("branch")) not in allowed:
            reasons.append(f"open only to {', '.join(constraints.allowed_branches)}")

    backlogs = profile.get("backlogs") or 0
    if backlogs > constraints.max_backlogs:
        reasons.append(f"{backlogs} backlog(s); at most {constraints.max_backlogs} allowed")

    return reasons


def is_eligible(profile: dict, constraints: MatchConstraints) -> bool:
    """One candidate against the hard rules (see ineligibility_reasons)."""
    return not ineligibility_reasons(profile, constraints)


def constraints_from_jd(jd: dict) -> MatchConstraints:
    """The hard rules stored on a job_descriptions row."""
    return MatchConstraints(
        min_cgpa=float(jd.get("min_cgpa") or 0.0),
        allowed_branches=list(jd.get("allowed_branches") or []) or None,
        max_backlogs=int(jd.get("max_backlogs") or 0),
    )


def apply_constraints(
    ranked_candidates: list[dict],
    candidate_profiles: dict[str, dict],
    constraints: MatchConstraints,
) -> list[dict]:
    """
    Filters an already-ranked candidate list against hard eligibility
    rules. Order from the ML ranking stages is preserved — this only
    removes ineligible candidates, it never re-ranks.

    Args:
        ranked_candidates: output of MatchingService.match_candidates_to_jd()
        candidate_profiles: dict mapping candidate_id -> candidate row
                             data (must include 'cgpa', 'branch', 'backlogs')
        constraints: the JD's eligibility rules
    """
    filtered = []
    for candidate in ranked_candidates:
        profile = candidate_profiles.get(candidate["candidate_id"])
        if profile is None:
            # No profile data available — cannot verify eligibility, skip
            continue
        if is_eligible(profile, constraints):
            filtered.append(candidate)
    return filtered
