"""
Synthetic training data generator (Section 10 of the blueprint).

Generates candidate profiles with season-level placement-funnel labels:
shortlisted (by at least one target company) -> technical_cleared ->
offer_made. Labels are drawn from logistic probability functions of the
candidate's features - simulation-based data augmentation, used to
bootstrap training data before real labelled outcomes exist.

Design rules (calibration pass 5):

1. Each stage's label depends ONLY on the features that stage's sub-model
   uses (Section 5.5 of the blueprint):
     shortlisting : cgpa standing in branch, resume completeness,
                    JD skill coverage, branch match
     technical    : CP rating, skill depth, project recency, internship tier
     offer        : technical score, internship tier, resume completeness,
                    active applications
   Shortlisting deliberately does not see skill depth: an ATS/HR screen
   reads CGPA and keyword matches, not how deep the skills are. That is
   what produces the blueprint's "CGPA gets you shortlisted, technical
   rounds are the bottleneck" pattern.

2. JD-dependent shortlisting features are measured against a simulated
   set of target JDs (TARGET_JD_POOL, a season's worth of roles with
   required skills and branch filters), using the same feature functions
   as inference. Readiness is stored once per candidate, so these are
   averages over the target set.

3. CGPA is branch-dependent. Each branch has its own grading
   distribution, and the label depends on standing WITHIN the branch
   (latent z-score), not absolute CGPA.

4. Every feature is computed with the inference-time functions in
   app/services/feature_engineering.py (no train/serve skew).

5. The true per-candidate probabilities (p_shortlist, ...) are kept for
   diagnostics only (oracle ROC-AUC). Never use them as model features.

6. All three uniform draws are made for every candidate, so the random
   stream (and therefore every feature) does not depend on the
   coefficients. This lets app/ml/calibrate_synthetic_data.py fit the
   coefficients against fixed features.

Calibration (Section 10), fitted by app/ml/calibrate_synthetic_data.py.
On a 20k-row sample (goal -> achieved):
  placement score | cgpa>8.5, skill_depth>0.7   0.91 -> 0.83
  placement score | cgpa>8.5, skill_depth<0.3   0.54 -> 0.43  (CGPA trap)
  placement score | cgpa<7.5, cp_rating>1600    0.78 -> 0.70  (skills rescue)
  placement score | cgpa<7.0, skill_depth<0.3   0.18 -> 0.30
  P(tech_clear | shortlisted, cp>1400)          0.82 -> 0.83
  P(tech_clear | shortlisted, cp==0)            0.31 -> 0.33
  P(shortlisted | CGPA trap)                    0.85 -> 0.91  (Sections 3.1/5.6)
"Placement score" is the overall score (geometric mean of the three stage
probabilities), the scale of the blueprint's Section 5.6 example. The
placement rows keep the right order but are compressed toward the middle:
widening them costs the stage-level targets, and the remaining gap is a
tension inside the blueprint's targets, not a fitting failure. Reading
"placed" as the end-to-end product was rejected: it collapses the funnel.
See the calibration script for details.
"""

import math
import random
from dataclasses import dataclass, field

from app.services.feature_engineering import (
    TargetJD,
    compute_active_applications_normalized,
    compute_branch_match,
    compute_cgpa_percentile_in_branch,
    compute_cp_rating_normalized,
    compute_project_recency_score,
    compute_resume_completeness,
    compute_skill_depth_score,
    compute_target_jd_coverage,
)

CURRENT_YEAR = 2026

# Branch grading norms: (mean CGPA, std dev). Different means are what
# make raw CGPA misleading across branches - a 7.6 in Civil is a stronger
# relative result than a 7.6 in CSE.
BRANCH_CGPA_DISTRIBUTION: dict[str, tuple[float, float]] = {
    "CSE": (8.0, 0.85),
    "ECE": (7.8, 0.9),
    "Electrical": (7.6, 0.95),
    "Chemical": (7.4, 0.95),
    "Mechanical": (7.3, 1.0),
    "Civil": (7.1, 1.0),
}
BRANCHES = list(BRANCH_CGPA_DISTRIBUTION)

SKILL_POOL_BY_TIER = {
    "trivial": ["ms word", "excel", "powerpoint"],
    "basic": ["python", "java", "c++", "html", "css", "c"],
    "intermediate": ["react", "node.js", "sql", "git", "mysql", "mongodb"],
    "advanced": ["system design", "aws", "docker", "machine learning", "kubernetes"],
    "expert": ["competitive programming", "distributed systems", "deep learning"],
}

_TECH_BRANCHES = ("CSE", "ECE", "Electrical")

# A season's worth of target roles at a college: required skills drawn from
# the same vocabulary candidates use, plus branch filters. Core-engineering
# roles are open only to their branch, most software roles to circuit
# branches, analytics/consulting roles to everyone.
TARGET_JD_POOL: tuple[TargetJD, ...] = (
    TargetJD(("java", "c++", "sql", "git", "system design"), _TECH_BRANCHES),
    TargetJD(("html", "css", "react", "node.js", "git"), ("CSE", "ECE")),
    TargetJD(("java", "sql", "docker", "aws", "node.js"), _TECH_BRANCHES),
    TargetJD(("python", "machine learning", "deep learning", "sql")),
    TargetJD(("excel", "sql", "python", "powerpoint")),
    TargetJD(("aws", "docker", "kubernetes", "git"), ("CSE", "ECE")),
    TargetJD(("c++", "competitive programming", "python")),
    TargetJD(("c", "python", "excel"), ("Electrical", "ECE")),
    TargetJD(("excel", "ms word", "python"), ("Mechanical",)),
    TargetJD(("excel", "ms word", "powerpoint"), ("Civil",)),
    TargetJD(("excel", "python"), ("Chemical",)),
    TargetJD(("excel", "powerpoint", "sql")),
    TargetJD(("c", "c++", "python"), ("ECE", "Electrical")),
    TargetJD(("distributed systems", "system design", "java", "kubernetes"), ("CSE",)),
    TargetJD(("react", "node.js", "mongodb", "mysql", "git")),
    TargetJD(("excel", "powerpoint", "python")),
)

# Logistic coefficients per funnel stage. Fitted by
# app/ml/calibrate_synthetic_data.py on a 20k-row sample; paste its output
# here whenever the generator's features change.
SHORTLIST_COEFS = {
    "intercept": -3.76,
    "cgpa_standing": 3.83,
    "jd_skill_coverage": 3.57,
    "resume_completeness": 1.77,
    "branch_match": 0.75,
}
TECHNICAL_COEFS = {
    "intercept": -2.71,
    "cp_rating": 2.93,
    "skill_depth": 3.37,
    "project_recency": 0.5,
    "internship_tier": 0.5,
}
OFFER_COEFS = {
    "intercept": -1.97,
    "technical_score": 3.91,
    "internship_tier": 0.5,
    "resume_completeness": 0.5,
    "active_applications": 0.5,
}


@dataclass
class SyntheticCandidate:
    branch: str
    cgpa: float
    skills: list[str]
    cf_rating: int
    project_count: int
    project_years: list[int]
    internship_tier: int  # 0 = none, 1-3 = tier (ordinal, higher = better)
    active_applications: int
    # Engineered features (identical functions to inference time)
    skill_depth_score: float
    cp_rating_normalized: float
    project_recency_score: float
    resume_completeness: float
    active_applications_normalized: float
    jd_skill_coverage_ratio: float
    branch_match: float
    # Latent standing within branch (0-1). Drives the label; the model
    # only sees its empirical estimate, cgpa_percentile_in_branch.
    cgpa_standing: float
    # True stage probabilities - diagnostics only, never model features
    p_shortlist: float
    p_technical: float
    p_offer: float
    # Labels
    shortlisted: bool
    technical_cleared: bool
    offer_made: bool
    # Filled in by generate_dataset() once the whole pool exists
    cgpa_percentile_in_branch: float = field(default=0.5)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sample_skills(rng: random.Random) -> list[str]:
    """
    Samples a skill profile from one of three archetypes: weak (mostly
    trivial/basic), average (mixed), strong (advanced/expert heavy). This
    produces the skill_depth_score spread the calibration targets need.
    """
    archetype = rng.choices(["weak", "average", "strong"], weights=[0.3, 0.45, 0.25])[0]

    if archetype == "weak":
        pool = SKILL_POOL_BY_TIER["trivial"] + SKILL_POOL_BY_TIER["basic"]
        n = rng.randint(1, 3)
    elif archetype == "average":
        pool = SKILL_POOL_BY_TIER["basic"] + SKILL_POOL_BY_TIER["intermediate"]
        n = rng.randint(3, 6)
    else:
        pool = (
            SKILL_POOL_BY_TIER["intermediate"]
            + SKILL_POOL_BY_TIER["advanced"]
            + SKILL_POOL_BY_TIER["expert"]
        )
        n = rng.randint(4, 8)

    return rng.sample(pool, min(n, len(pool)))


def _sample_cf_rating(rng: random.Random, skill_depth: float) -> int:
    """
    CP rating correlated with skill depth (strong profiles are more likely
    to have a CP presence) with enough noise that it is not a
    deterministic function of skills.
    """
    has_cp_profile = rng.random() < (0.15 + skill_depth * 0.5)
    if not has_cp_profile:
        return 0
    rating = int(900 + skill_depth * 1200 + rng.gauss(0, 200))
    return min(max(rating, 0), 2400)


def _sample_internship_tier(rng: random.Random, skill_depth: float) -> int:
    """
    Internship strength ordinal (0 = none, 1 = service, 2 = product,
    3 = FAANG/top-tier), correlated with skill depth: stronger profiles
    are more likely to land an internship, and a better one. Noise keeps
    it a separate signal rather than a copy of skill_depth.
    """
    if rng.random() >= 0.2 + 0.6 * skill_depth:
        return 0
    return rng.choices(
        [1, 2, 3],
        weights=[1.2 - skill_depth, 0.6, 0.1 + 1.2 * skill_depth],
    )[0]


def _sample_parsed_profile(
    rng: random.Random, skills: list[str], project_count: int, internship_tier: int
) -> dict:
    """
    Simulates which resume sections the parser would find, so that
    resume_completeness is computed exactly as at inference time (a
    fraction of 6 sections) instead of an arbitrary uniform number.
    """
    return {
        "name": rng.random() < 0.98,
        "email": rng.random() < 0.96,
        "cgpa": rng.random() < 0.85,
        "skills": bool(skills),
        "projects": project_count > 0,
        "internships": internship_tier > 0,
    }


def shortlist_probability(
    cgpa_standing: float, jd_skill_coverage: float, resume_completeness: float, branch_match: float
) -> float:
    c = SHORTLIST_COEFS
    return _sigmoid(
        c["intercept"]
        + c["cgpa_standing"] * cgpa_standing
        + c["jd_skill_coverage"] * jd_skill_coverage
        + c["resume_completeness"] * resume_completeness
        + c["branch_match"] * branch_match
    )


def technical_probability(
    cp_rating_normalized: float, skill_depth: float, project_recency: float, internship_tier: int
) -> float:
    c = TECHNICAL_COEFS
    return _sigmoid(
        c["intercept"]
        + c["cp_rating"] * cp_rating_normalized
        + c["skill_depth"] * skill_depth
        + c["project_recency"] * project_recency
        + c["internship_tier"] * internship_tier / 3.0
    )


def offer_probability(
    technical_score: float, internship_tier: int, resume_completeness: float, active_applications_normalized: float
) -> float:
    c = OFFER_COEFS
    return _sigmoid(
        c["intercept"]
        + c["technical_score"] * technical_score
        + c["internship_tier"] * internship_tier / 3.0
        + c["resume_completeness"] * resume_completeness
        + c["active_applications"] * active_applications_normalized
    )


def generate_synthetic_candidate(rng: random.Random, current_year: int = CURRENT_YEAR) -> SyntheticCandidate:
    branch = rng.choice(BRANCHES)
    mean, std = BRANCH_CGPA_DISTRIBUTION[branch]
    z = rng.gauss(0.0, 1.0)
    cgpa = round(min(max(mean + std * z, 5.0), 10.0), 2)
    cgpa_standing = _normal_cdf(z)

    skills = _sample_skills(rng)
    skill_depth = compute_skill_depth_score(skills)
    cf_rating = _sample_cf_rating(rng, skill_depth)
    cp_normalized = compute_cp_rating_normalized(cf_rating)

    project_count = rng.choices([0, 1, 2, 3, 4], weights=[0.15, 0.25, 0.3, 0.2, 0.1])[0]
    project_years = [rng.randint(current_year - 3, current_year) for _ in range(project_count)]
    project_recency = compute_project_recency_score([{"year": y} for y in project_years], current_year)

    internship_tier = _sample_internship_tier(rng, skill_depth)
    active_applications = rng.randint(0, 8)
    active_applications_norm = compute_active_applications_normalized(active_applications)

    parsed_profile = _sample_parsed_profile(rng, skills, project_count, internship_tier)
    resume_completeness = compute_resume_completeness(parsed_profile)

    jd_coverage = compute_target_jd_coverage(skills, list(TARGET_JD_POOL))
    branch_match = compute_branch_match(branch, list(TARGET_JD_POOL))

    # Funnel: each stage's label is drawn only if the previous stage passed.
    p_shortlist = shortlist_probability(cgpa_standing, jd_coverage, resume_completeness, branch_match)
    p_technical = technical_probability(cp_normalized, skill_depth, project_recency, internship_tier)
    # The offer stage sees the technical round's score; p_technical is
    # that score's simulated stand-in (Sub-Model 2's output at inference).
    p_offer = offer_probability(p_technical, internship_tier, resume_completeness, active_applications_norm)

    # Draw all three uniforms unconditionally (design rule 6)
    u_shortlist, u_technical, u_offer = rng.random(), rng.random(), rng.random()
    shortlisted = u_shortlist < p_shortlist
    technical_cleared = shortlisted and u_technical < p_technical
    offer_made = technical_cleared and u_offer < p_offer

    return SyntheticCandidate(
        branch=branch,
        cgpa=cgpa,
        skills=skills,
        cf_rating=cf_rating,
        project_count=project_count,
        project_years=project_years,
        internship_tier=internship_tier,
        active_applications=active_applications,
        skill_depth_score=skill_depth,
        cp_rating_normalized=cp_normalized,
        project_recency_score=project_recency,
        resume_completeness=resume_completeness,
        active_applications_normalized=active_applications_norm,
        jd_skill_coverage_ratio=jd_coverage,
        branch_match=branch_match,
        cgpa_standing=round(cgpa_standing, 4),
        p_shortlist=round(p_shortlist, 4),
        p_technical=round(p_technical, 4),
        p_offer=round(p_offer, 4),
        shortlisted=shortlisted,
        technical_cleared=technical_cleared,
        offer_made=offer_made,
    )


def generate_dataset(n: int = 4000, seed: int = 42) -> list[SyntheticCandidate]:
    """
    Generates n synthetic candidates with a fixed seed for reproducibility,
    then computes each candidate's empirical CGPA percentile against the
    other candidates in the same branch, the same way the API computes it
    against a college's real candidate pool.
    """
    rng = random.Random(seed)
    candidates = [generate_synthetic_candidate(rng) for _ in range(n)]

    cgpas_by_branch: dict[str, list[float]] = {}
    for c in candidates:
        cgpas_by_branch.setdefault(c.branch, []).append(c.cgpa)
    for c in candidates:
        c.cgpa_percentile_in_branch = compute_cgpa_percentile_in_branch(c.cgpa, cgpas_by_branch[c.branch])

    return candidates
