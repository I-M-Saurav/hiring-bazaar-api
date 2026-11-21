"""
Synthetic training data generator (Section 10 of the blueprint).

Generates candidate profiles with placement-funnel labels (shortlisted ->
technical_cleared -> offer_made). Labels are drawn from logistic
probability functions of the candidate's features - simulation-based
data augmentation, used to bootstrap training data before real labelled
outcomes exist.

Design rules (revised in calibration pass 4):

1. Each stage's label depends ONLY on the features that stage's
   sub-model is allowed to see (Section 5.5):
     shortlisting : cgpa standing in branch, skill depth, internship tier,
                    resume completeness
     technical    : CP rating, skill depth, project recency, internship tier
     offer        : internship tier, active applications, technical score,
                    resume completeness
   Pass 3 drove the shortlisting label with CP rating, which Sub-Model 1
   deliberately excludes, and ignored internship tier / completeness, so
   two of its four features were pure noise. That capped achievable
   ROC-AUC (CP excluded) at ~0.69; pass 4 raises the ceiling to ~0.79.

2. CGPA is branch-dependent. Each branch has its own grading
   distribution, and the label depends on a candidate's standing WITHIN
   their branch (latent z-score), not on absolute CGPA. This is the
   generative assumption behind the cgpa_percentile_in_branch feature.

3. Every feature is computed with the same functions the API uses at
   inference time (app/services/feature_engineering.py), so training and
   serving features cannot drift apart (no train/serve skew).

4. The true per-candidate probabilities are kept (p_shortlist, ...) for
   diagnostics only - they give the Bayes-optimal "oracle" ROC-AUC, the
   ceiling any model could reach on this data. They must never be used
   as model features.

Calibration targets (Section 10; "placed" is measured as shortlisted):
  P(placed | cgpa>8.5, skill_depth>0.7)  = 0.91
  P(placed | cgpa>8.5, skill_depth<0.3)  = 0.54  (the CGPA trap)
  P(placed | cgpa<7.5, cp_rating>1600)   = 0.78  (skills rescue)
  P(placed | cgpa<7.0, skill_depth<0.3)  = 0.18
  P(tech_clear | shortlisted, cp>1400)   = 0.82
  P(tech_clear | shortlisted, cp==0)     = 0.31
"""

import math
import random
from dataclasses import dataclass, field

from app.services.feature_engineering import (
    compute_active_applications_normalized,
    compute_cgpa_percentile_in_branch,
    compute_cp_rating_normalized,
    compute_project_recency_score,
    compute_resume_completeness,
    compute_skill_depth_score,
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

# Logistic coefficients per funnel stage (calibration pass 4, tuned on a
# 20k-row sample so subgroup rates are not small-n noise).
#
# skill_x_low_cgpa is a deliberate interaction: skill depth counts for more
# when CGPA standing is low ("skills rescue"). The Section 10 targets
# cannot all be met by an additive model - solving the subgroup equations
# needs this term. It is also the kind of non-additive structure tree
# ensembles (XGBoost) pick up and a linear model cannot.
SHORTLIST_COEFS = {
    "intercept": -5.0,
    "cgpa_standing": 3.2,
    "skill_depth": 3.2,
    "skill_x_low_cgpa": 3.2,
    "internship_tier": 1.4,
    "resume_completeness": 1.6,
}
TECHNICAL_COEFS = {
    "intercept": -2.5,
    "cp_rating": 3.3,
    "skill_depth": 1.6,
    "project_recency": 0.8,
    "internship_tier": 0.8,
}
OFFER_COEFS = {
    "intercept": -2.2,
    "technical_score": 2.0,
    "internship_tier": 1.4,
    "resume_completeness": 1.0,
    "active_applications": 1.0,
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
    cgpa_standing: float, skill_depth: float, internship_tier: int, resume_completeness: float
) -> float:
    c = SHORTLIST_COEFS
    return _sigmoid(
        c["intercept"]
        + c["cgpa_standing"] * cgpa_standing
        + c["skill_depth"] * skill_depth
        + c["skill_x_low_cgpa"] * skill_depth * (1.0 - cgpa_standing)
        + c["internship_tier"] * internship_tier / 3.0
        + c["resume_completeness"] * resume_completeness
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

    # Funnel: each stage's label is drawn only if the previous stage passed.
    p_shortlist = shortlist_probability(cgpa_standing, skill_depth, internship_tier, resume_completeness)
    p_technical = technical_probability(cp_normalized, skill_depth, project_recency, internship_tier)
    # The offer stage sees the technical round's score; p_technical is
    # that score's simulated stand-in (Sub-Model 2's output at inference).
    p_offer = offer_probability(p_technical, internship_tier, resume_completeness, active_applications_norm)

    shortlisted = rng.random() < p_shortlist
    technical_cleared = shortlisted and rng.random() < p_technical
    offer_made = technical_cleared and rng.random() < p_offer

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
