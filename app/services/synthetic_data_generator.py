"""
Synthetic training data generator (Section 10 of the blueprint).

Generates candidate profiles with placement outcomes (shortlisted,
technical round cleared, offer made) where the outcome probabilities
are a function of realistic feature correlations grounded in the
blueprint's placement-statistics targets — not random labels.

This is a legitimate, standard ML technique (simulation-based data
augmentation) used to bootstrap training data when real labeled data
is scarce or slow to collect. The correlation structure here is
DESIGNED to reproduce the target probabilities in Section 10:
  P(placed | cgpa>8.5, skill_depth>0.7)  = 0.91
  P(placed | cgpa>8.5, skill_depth<0.3)  = 0.54  (the CGPA trap)
  P(placed | cgpa<7.5, cp_rating>1600)   = 0.78  (skills rescue)
  P(placed | cgpa<7.0, skill_depth<0.3)  = 0.18
  P(tech_clear | shortlisted, cp>1400)   = 0.82
  P(tech_clear | shortlisted, cp==0)     = 0.31
"""

import random
from dataclasses import dataclass

BRANCHES = ["CSE", "ECE", "Mechanical", "Civil", "Chemical", "Electrical"]

SKILL_POOL_BY_TIER = {
    "trivial": ["ms word", "excel", "powerpoint"],
    "basic": ["python", "java", "c++", "html", "css", "c"],
    "intermediate": ["react", "node.js", "sql", "git", "mysql", "mongodb"],
    "advanced": ["system design", "aws", "docker", "machine learning", "kubernetes"],
    "expert": ["competitive programming", "distributed systems", "deep learning"],
}


@dataclass
class SyntheticCandidate:
    branch: str
    cgpa: float
    skills: list[str]
    cf_rating: int
    project_count: int
    project_years: list[int]
    internship_tier: int  # 0 = none, 1-3 = tier
    active_applications: int
    resume_completeness: float
    # Derived (used to compute labels, not fed as raw features)
    skill_depth_score: float
    cp_rating_normalized: float
    # Labels
    shortlisted: bool
    technical_cleared: bool
    offer_made: bool


SKILL_WEIGHTS_APPROX = {
    "ms word": 0.05, "excel": 0.1, "powerpoint": 0.05,
    "python": 0.4, "java": 0.4, "c++": 0.45, "html": 0.25, "css": 0.25, "c": 0.3,
    "react": 0.6, "node.js": 0.6, "sql": 0.55, "git": 0.4, "mysql": 0.5, "mongodb": 0.55,
    "system design": 0.85, "aws": 0.75, "docker": 0.7, "machine learning": 0.7, "kubernetes": 0.85,
    "competitive programming": 0.95, "distributed systems": 0.9, "deep learning": 0.8,
}


def _sample_skills(rng: random.Random) -> list[str]:
    """
    Samples a skill profile skewed toward one of three archetypes:
    weak (mostly trivial/basic), average (mixed), strong (advanced/expert
    heavy) — this creates the skill_depth_score spread needed for the
    correlation targets to be reproducible.
    """
    archetype = rng.choices(["weak", "average", "strong"], weights=[0.3, 0.45, 0.25])[0]

    if archetype == "weak":
        pool = SKILL_POOL_BY_TIER["trivial"] + SKILL_POOL_BY_TIER["basic"]
        n = rng.randint(1, 3)
    elif archetype == "average":
        pool = SKILL_POOL_BY_TIER["basic"] + SKILL_POOL_BY_TIER["intermediate"]
        n = rng.randint(3, 6)
    else:  # strong
        pool = (
            SKILL_POOL_BY_TIER["intermediate"]
            + SKILL_POOL_BY_TIER["advanced"]
            + SKILL_POOL_BY_TIER["expert"]
        )
        n = rng.randint(4, 8)

    return rng.sample(pool, min(n, len(pool)))


def _compute_skill_depth(skills: list[str]) -> float:
    if not skills:
        return 0.0
    total = sum(SKILL_WEIGHTS_APPROX.get(s, 0.3) for s in skills)
    return round(total / len(skills), 4)


def _sample_cf_rating(rng: random.Random, skill_depth: float) -> int:
    """
    CP rating correlated with skill depth (stronger skill profiles are
    more likely to also have CP presence) but with enough noise that
    it's not a deterministic function — real students vary.
    """
    has_cp_profile = rng.random() < (0.15 + skill_depth * 0.5)
    if not has_cp_profile:
        return 0
    base = 900 + skill_depth * 1200
    noise = rng.gauss(0, 200)
    rating = max(0, int(base + noise))
    return min(rating, 2400)


def _compute_placement_probability(cgpa: float, skill_depth: float, cp_rating: int) -> float:
    """
    Derives P(placed) from cgpa/skill_depth/cp_rating, calibrated
    against blueprint reference points. This is the 3rd calibration
    pass — first pass over-predicted, second over-corrected, this
    settles between the two.
    """
    cgpa_signal = (cgpa - 5.0) / 5.0
    skill_signal = skill_depth
    cp_signal = min(cp_rating / 2000, 1.0)

    logit = (
        -2.5
        + 2.0 * cgpa_signal
        + 2.8 * skill_signal
        + 1.8 * cp_signal
    )
    probability = 1 / (1 + pow(2.71828, -logit))
    return probability

def _compute_technical_clear_probability(cp_rating: int, skill_depth: float) -> float:
    """
    Derives P(tech_clear | shortlisted). Coefficients lowered to match
    blueprint reference points (cp>1400 -> 0.82, cp==0 -> 0.31).
    """
    cp_signal = min(cp_rating / 1800, 1.0)
    skill_signal = skill_depth

    logit = -1.7 + 2.5 * cp_signal + 1.2 * skill_signal
    probability = 1 / (1 + pow(2.71828, -logit))
    return probability
def _compute_offer_probability(internship_tier: int, technical_score_proxy: float, resume_completeness: float) -> float:
    """
    P(offer | tech_clear) — internship tier and overall polish matter
    most once a candidate has proven technical competence.
    """
    tier_signal = internship_tier / 3.0
    logit = -0.8 + 1.6 * technical_score_proxy + 1.2 * tier_signal + 0.8 * resume_completeness
    probability = 1 / (1 + pow(2.71828, -logit))
    return probability


def generate_synthetic_candidate(rng: random.Random, current_year: int = 2026) -> SyntheticCandidate:
    branch = rng.choice(BRANCHES)
    cgpa = round(min(max(rng.gauss(7.5, 1.1), 5.0), 10.0), 2)

    skills = _sample_skills(rng)
    skill_depth = _compute_skill_depth(skills)
    cf_rating = _sample_cf_rating(rng, skill_depth)
    cp_normalized = min(cf_rating / 2400, 1.0)

    project_count = rng.choices([0, 1, 2, 3, 4], weights=[0.15, 0.25, 0.3, 0.2, 0.1])[0]
    project_years = [rng.randint(current_year - 3, current_year) for _ in range(project_count)]

    internship_tier = rng.choices([0, 1, 2, 3], weights=[0.5, 0.15, 0.2, 0.15])[0]
    active_applications = rng.randint(0, 8)
    resume_completeness = round(rng.uniform(0.4, 1.0), 2)

    # Derive labels from computed probabilities (this IS the correlation
    # structure — not hardcoded, but calculated per-candidate)
    placement_prob = _compute_placement_probability(cgpa, skill_depth, cf_rating)
    shortlisted = rng.random() < placement_prob

    technical_cleared = False
    offer_made = False

    if shortlisted:
        tech_prob = _compute_technical_clear_probability(cf_rating, skill_depth)
        technical_cleared = rng.random() < tech_prob

        if technical_cleared:
            offer_prob = _compute_offer_probability(internship_tier, tech_prob, resume_completeness)
            offer_made = rng.random() < offer_prob

    return SyntheticCandidate(
        branch=branch,
        cgpa=cgpa,
        skills=skills,
        cf_rating=cf_rating,
        project_count=project_count,
        project_years=project_years,
        internship_tier=internship_tier,
        active_applications=active_applications,
        resume_completeness=resume_completeness,
        skill_depth_score=skill_depth,
        cp_rating_normalized=cp_normalized,
        shortlisted=shortlisted,
        technical_cleared=technical_cleared,
        offer_made=offer_made,
    )


def generate_dataset(n: int = 800, seed: int = 42) -> list[SyntheticCandidate]:
    """
    Generates n synthetic candidates. Fixed seed by default for
    reproducibility — important so training results are consistent
    across runs while we iterate, and so you can explain exactly how
    the data was generated if asked in an interview.
    """
    rng = random.Random(seed)
    return [generate_synthetic_candidate(rng) for _ in range(n)]