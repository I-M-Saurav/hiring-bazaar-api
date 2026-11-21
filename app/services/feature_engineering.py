"""
Feature engineering pipeline (Section 5.4 of the blueprint).

Converts a raw candidate profile into the 8 engineered features that
feed the three XGBoost readiness models. Every feature here is a
deliberate domain-informed decision, not a raw passthrough of profile
data — e.g. CGPA is converted to a branch-relative percentile because
absolute CGPA isn't comparable across branches with different grading
norms.
"""

from dataclasses import dataclass, asdict


# Skill seniority weights (Section 5.4) — used for skill_depth_score.
# Trivial skills barely move the score; genuinely differentiating skills
# (system design, distributed systems, competitive programming) weight
# heavily, since they're harder to fake and signal real depth.
SKILL_WEIGHTS: dict[str, float] = {
    # Trivial
    "ms word": 0.05, "powerpoint": 0.05, "excel": 0.1,
    # Basic
    "python": 0.4, "java": 0.4, "c++": 0.45, "html": 0.25, "css": 0.25,
    "c": 0.3, "javascript": 0.4, "typescript": 0.45,
    # Intermediate
    "react": 0.6, "node.js": 0.6, "sql": 0.55, "git": 0.4, "rest api": 0.5,
    "mysql": 0.5, "mongodb": 0.55, "next.js": 0.6, "express": 0.55,
    "django": 0.55, "flask": 0.5, "fastapi": 0.55,
    # Advanced
    "system design": 0.85, "kubernetes": 0.85, "aws": 0.75,
    "distributed systems": 0.9, "machine learning": 0.7, "docker": 0.7,
    "microservices": 0.75, "graphql": 0.6,
    # Expert proxy
    "competitive programming": 0.95, "raft consensus": 0.95,
    "compiler design": 0.9, "deep learning": 0.8, "xgboost": 0.75,
    "pytorch": 0.75, "tensorflow": 0.75,
}

DEFAULT_SKILL_WEIGHT = 0.3  # unrecognized skills get a moderate default

# companies.tier in the schema: 1 = FAANG/top-tier, 2 = product company,
# 3 = service company (lower number = stronger company). The model feature
# is the reverse ordinal so that higher = stronger: 3 = FAANG, 2 = product,
# 1 = service, 0 = no internship.
INTERNSHIP_TIER_MAX = 3


@dataclass(frozen=True)
class TargetJD:
    """
    A job description a candidate's readiness is measured against. Readiness
    is stored once per candidate (readiness_scores), so the JD-dependent
    shortlisting features (jd_skill_coverage_ratio, branch_match) are
    computed over the set of JDs the candidate is targeting - in practice
    the college's active JDs.
    """
    required_skills: tuple[str, ...]
    allowed_branches: tuple[str, ...] = ()  # empty = open to every branch


@dataclass
class CandidateFeatures:
    cgpa_percentile_in_branch: float
    skill_depth_score: float
    cp_rating_normalized: float
    project_recency_score: float
    internship_tier: int
    resume_completeness: float
    jd_skill_coverage_ratio: float
    active_applications_count: float
    # Section 5.5 Sub-Model 1 feature (not one of the eight in Section 5.4):
    # share of target JDs whose branch filter admits this candidate.
    branch_match: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_feature_vector(self) -> list[float]:
        """Ordered list — must match the column order used at training time."""
        return [
            self.cgpa_percentile_in_branch,
            self.skill_depth_score,
            self.cp_rating_normalized,
            self.project_recency_score,
            self.internship_tier,
            self.resume_completeness,
            self.jd_skill_coverage_ratio,
            self.active_applications_count,
            self.branch_match,
        ]


def compute_skill_depth_score(skills: list[str]) -> float:
    """
    Seniority-weighted average of a candidate's skills (Section 5.4).
    Not a raw count — "MS Word" and "Kubernetes" carry very different
    signal value, so this reflects depth, not breadth.
    """
    if not skills:
        return 0.0
    total = sum(SKILL_WEIGHTS.get(s.lower(), DEFAULT_SKILL_WEIGHT) for s in skills)
    return round(total / len(skills), 4)


def compute_cp_rating_normalized(cf_rating: int | None, lc_rating: int | None = None) -> float:
    """
    Normalizes competitive programming rating to 0-1.
    Uses Codeforces rating bands as the primary reference (per blueprint
    example: CF Expert ~1600 -> 0.7, CF Master ~2000 -> 0.9).
    A simple min-max style normalization against a realistic ceiling of
    2400 (CF Grandmaster territory) — ratings above this are rare and
    clipped to 1.0.
    """
    rating = max(cf_rating or 0, lc_rating or 0)
    if rating <= 0:
        return 0.0
    normalized = rating / 2400.0
    return round(min(normalized, 1.0), 4)


def compute_project_recency_score(
    projects: list[dict], current_year: int = 2026
) -> float:
    """
    Recent projects weight more heavily than old ones (Section 5.4) —
    a 2026 ML project signals more current relevance than a 2021 one.
    Uses exponential decay per year of age. relevance is assumed 1.0
    per project here (JD-specific relevance weighting happens at match
    time via jd_skill_coverage_ratio, not baked into this feature).
    """
    if not projects:
        return 0.0

    DECAY_RATE = 0.15  # tunable: higher = faster falloff for older projects
    total = 0.0
    for project in projects:
        year = project.get("year", current_year)
        age = max(current_year - year, 0)
        decay = pow(1 - DECAY_RATE, age)
        total += decay

    # Normalize by project count so candidates with many old projects
    # aren't unfairly boosted over candidates with fewer, recent ones
    return round(total / len(projects), 4)


def compute_internship_tier(internships: list[dict]) -> int:
    """
    Ordinal encoding (Section 5.4) of the BEST internship held, where
    higher = stronger: 3 = FAANG/top-tier, 2 = product company,
    1 = service company, 0 = no internship. A FAANG internship signals
    more than a service-company one, even if the candidate held both.

    Input dicts carry the schema's companies.tier (1 = strongest), so each
    is inverted to 4 - tier before taking the max. An internship with a
    missing or unrecognised tier still counts as an internship and gets
    the lowest non-zero strength (1).
    """
    if not internships:
        return 0
    strengths = []
    for internship in internships:
        company_tier = internship.get("tier")
        if company_tier in (1, 2, 3):
            strengths.append(INTERNSHIP_TIER_MAX + 1 - company_tier)
        else:
            strengths.append(1)
    return max(strengths)


def compute_resume_completeness(parsed_profile: dict) -> float:
    """
    Structural quality signal (Section 5.4): what fraction of expected
    resume sections are actually present. Missing sections indicate
    either inexperience or poor resume presentation — both worth
    penalizing lightly, since a strong candidate with a poorly
    structured resume is a genuine risk for automated ATS shortlisting.
    """
    expected_sections = ["name", "email", "cgpa", "skills", "projects", "internships"]
    present = sum(1 for section in expected_sections if parsed_profile.get(section))
    return round(present / len(expected_sections), 4)


def compute_jd_skill_coverage_ratio(candidate_skills: list[str], jd_skills: list[str]) -> float:
    """
    Direct fit measure for a SPECIFIC JD (Section 5.4) — what fraction
    of the JD's required skills does this candidate actually have.
    Case-insensitive set intersection.
    """
    if not jd_skills:
        return 0.0
    candidate_set = {s.lower() for s in candidate_skills}
    jd_set = {s.lower() for s in jd_skills}
    overlap = candidate_set & jd_set
    return round(len(overlap) / len(jd_set), 4)


def compute_target_jd_coverage(candidate_skills: list[str], target_jds: list[TargetJD]) -> float:
    """
    jd_skill_coverage_ratio over a SET of JDs: the mean of the per-JD
    coverage ratio across target JDs that list required skills. Used for
    per-candidate readiness; per-JD matching uses
    compute_jd_skill_coverage_ratio directly. Returns 0.0 when no target JD
    lists skills.
    """
    ratios = [
        compute_jd_skill_coverage_ratio(candidate_skills, list(jd.required_skills))
        for jd in target_jds if jd.required_skills
    ]
    return round(sum(ratios) / len(ratios), 4) if ratios else 0.0


_BRANCH_ALIASES: dict[str, str] = {
    "cse": "CSE", "cs": "CSE", "computer science": "CSE",
    "computer science and engineering": "CSE", "computer science & engineering": "CSE",
    "ece": "ECE", "electronics and communication": "ECE", "electronics & communication": "ECE",
    "electronics and communication engineering": "ECE", "electronics & communication engineering": "ECE",
    "ee": "Electrical", "eee": "Electrical", "electrical": "Electrical", "electrical engineering": "Electrical",
    "me": "Mechanical", "mechanical": "Mechanical", "mechanical engineering": "Mechanical",
    "ce": "Civil", "civil": "Civil", "civil engineering": "Civil",
    "che": "Chemical", "chemical": "Chemical", "chemical engineering": "Chemical",
}


def normalize_branch(branch: str | None) -> str:
    """
    Canonical branch code, so "Computer Science", "CSE" and "computer science
    and engineering" compare equal. Unknown names are returned stripped and
    lower-cased, so they still match themselves. Used by branch_match and by
    the constraint filter: any comparison of branch names must go through it.
    """
    key = " ".join((branch or "").strip().lower().split())
    return _BRANCH_ALIASES.get(key, key)


def compute_branch_match(branch: str | None, target_jds: list[TargetJD]) -> float:
    """
    Share of target JDs whose branch filter admits this candidate (Section
    5.5, Sub-Model 1). A JD with no branch filter admits everyone. With no
    target JDs there is no restriction to measure, so it returns 1.0.

    This is a readiness signal ("how many companies can even shortlist
    you"), not a matching-ranking input: hard branch filters for a specific
    JD are still applied only by constraint_filter, after ML ranking.
    """
    if not target_jds:
        return 1.0
    candidate_branch = normalize_branch(branch)
    open_to_candidate = sum(
        1 for jd in target_jds
        if not jd.allowed_branches
        or candidate_branch in {normalize_branch(b) for b in jd.allowed_branches}
    )
    return round(open_to_candidate / len(target_jds), 4)


def compute_active_applications_normalized(count: int, max_expected: int = 10) -> float:
    """
    More active applications = more shots at eventual placement (Section
    5.4) — normalized against a realistic ceiling (10 concurrent active
    applications is already a lot for one student).
    """
    return round(min(count / max_expected, 1.0), 4)


def compute_cgpa_percentile_in_branch(cgpa: float, branch_cgpas: list[float]) -> float:
    """
    CGPA relative to peers in the SAME branch (Section 5.4) — not
    absolute, since grading norms differ meaningfully by branch (8.0 in
    CS is not equivalent to 8.0 in Civil). Returns the fraction of
    branch peers this candidate outperforms.
    """
    if not branch_cgpas:
        return 0.5  # no peer data available — neutral default
    below_or_equal = sum(1 for c in branch_cgpas if c <= cgpa)
    return round(below_or_equal / len(branch_cgpas), 4)


def build_candidate_features(
    cgpa: float,
    branch_cgpas: list[float],
    skills: list[str],
    cf_rating: int | None,
    projects: list[dict],
    internships: list[dict],
    parsed_profile: dict,
    jd_skills: list[str],
    active_applications_count: int,
    current_year: int = 2026,
    branch: str | None = None,
    target_jds: list[TargetJD] | None = None,
) -> CandidateFeatures:
    """
    Orchestrates all feature computations into one CandidateFeatures object.

    Per-JD use (matching): pass jd_skills; branch_match stays 1.0.
    Readiness use: pass branch and target_jds (the college's active JDs);
    jd_skill_coverage_ratio and branch_match are then computed over that set
    and jd_skills is ignored.
    """
    if target_jds is not None:
        coverage = compute_target_jd_coverage(skills, target_jds)
        branch_match = compute_branch_match(branch, target_jds)
    else:
        coverage = compute_jd_skill_coverage_ratio(skills, jd_skills)
        branch_match = 1.0
    return CandidateFeatures(
        cgpa_percentile_in_branch=compute_cgpa_percentile_in_branch(cgpa, branch_cgpas),
        skill_depth_score=compute_skill_depth_score(skills),
        cp_rating_normalized=compute_cp_rating_normalized(cf_rating),
        project_recency_score=compute_project_recency_score(projects, current_year),
        internship_tier=compute_internship_tier(internships),
        resume_completeness=compute_resume_completeness(parsed_profile),
        jd_skill_coverage_ratio=coverage,
        active_applications_count=compute_active_applications_normalized(active_applications_count),
        branch_match=branch_match,
    )