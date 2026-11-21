"""
Fits the synthetic generator's logistic coefficients to the blueprint's
calibration targets (Section 10), instead of hand-tuning them.

How it works
------------
1. Generate a large sample (20k rows). Its features do not depend on the
   coefficients (the generator draws every random number unconditionally),
   so they are computed once.
2. For any coefficient vector, compute each target's EXPECTED value from
   the stage probabilities. This is smooth in the coefficients, unlike
   sampled labels, so a gradient-based optimiser (L-BFGS-B) can minimise
   the weighted squared error plus a small L2 penalty on the coefficients.
3. Feature coefficients are bounded to [MIN_EFFECT, MAX_COEF]. Every feature
   is defined so that more is better (a negative weight would tell students
   the opposite of the truth), and each listed feature must have a real
   effect - a zero weight would make it pure noise for the sub-model, the
   exact failure that made the first Sub-Model 1 weak.
4. Write the fitted values into the generator, regenerate through the real
   generator and report the SAMPLED rates, which checks the numpy formulas
   below match the generator's.

Targets and weights
-------------------
- The four "placed" targets of Section 10 are matched by the subgroup mean
  of the OVERALL PLACEMENT SCORE, the geometric mean of the three stage
  probabilities (readiness_service). The blueprint's own Section 5.6
  example (stages 88/41/58, overall 62) is on this scale: the geometric
  mean is 59, the product 21. Reading "placed" as the end-to-end product
  was tried first and is not achievable with meaningful stages: 0.91 end
  to end needs ~0.97 at every stage, and the fit collapsed the funnel
  (most coefficients at their bounds, the offer stage passed almost
  everyone, resume completeness got zero weight).
- The two stage-level technical targets (weight 2) are explicit
  conditional statements.
- Narrative target (weight 1): the CGPA-trap group is shortlisted at about
  0.85, matching Section 5.6 (88/100) and Section 3.1 ("your CGPA will get
  you shortlisted").
- Sanity targets (weight 0.5, not from the blueprint) keep every stage a
  real decision with both classes present: shortlist rate ~0.60,
  technical clear rate among shortlisted ~0.50, offer rate among
  technical-cleared ~0.65.

Run from hiring-bazaar-api with the venv active:
    python app/ml/calibrate_synthetic_data.py
then paste the printed coefficient dicts into synthetic_data_generator.py.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
from scipy.optimize import minimize

from app.services import synthetic_data_generator as gen

SAMPLE_SIZE = 20_000
SAMPLE_SEED = 7  # different from the training seed (42)


@dataclass(frozen=True)
class Target:
    name: str
    value: float
    weight: float
    source: str


TARGETS = (
    Target("placement score | cgpa>8.5, skill>0.7", 0.91, 1.0, "Section 10"),
    Target("placement score | cgpa>8.5, skill<0.3 (trap)", 0.54, 1.0, "Section 10"),
    Target("placement score | cgpa<7.5, cp>1600 (rescue)", 0.78, 1.0, "Section 10"),
    Target("placement score | cgpa<7.0, skill<0.3", 0.18, 1.0, "Section 10"),
    Target("tech_clear | shortlisted, cp>1400", 0.82, 2.0, "Section 10"),
    Target("tech_clear | shortlisted, cp==0", 0.31, 2.0, "Section 10"),
    Target("shortlisted | cgpa>8.5, skill<0.3 (trap)", 0.85, 1.0, "Sections 3.1 / 5.6"),
    Target("shortlisted overall", 0.60, 0.5, "sanity"),
    Target("tech_clear | shortlisted overall", 0.50, 0.5, "sanity"),
    Target("offer | tech_clear overall", 0.65, 0.5, "sanity"),
)
L2_PENALTY = 1e-4
MIN_EFFECT = 0.5
MAX_COEF = 8.0

STAGES = (
    ("SHORTLIST_COEFS", ("intercept", "cgpa_standing", "jd_skill_coverage", "resume_completeness", "branch_match")),
    ("TECHNICAL_COEFS", ("intercept", "cp_rating", "skill_depth", "project_recency", "internship_tier")),
    ("OFFER_COEFS", ("intercept", "technical_score", "internship_tier", "resume_completeness", "active_applications")),
)
PARAM_INDEX = [(stage, key) for stage, keys in STAGES for key in keys]
BOUNDS = [(-12.0, 6.0) if key == "intercept" else (MIN_EFFECT, MAX_COEF) for _, key in PARAM_INDEX]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


class Sample:
    """Feature arrays for a fixed generated sample."""

    def __init__(self, candidates: list[gen.SyntheticCandidate]):
        def col(name: str) -> np.ndarray:
            return np.array([getattr(c, name) for c in candidates], dtype=float)

        self.cgpa = col("cgpa")
        self.cf_rating = col("cf_rating")
        self.standing = col("cgpa_standing")
        self.coverage = col("jd_skill_coverage_ratio")
        self.completeness = col("resume_completeness")
        self.branch_match = col("branch_match")
        self.cp = col("cp_rating_normalized")
        self.skill = col("skill_depth_score")
        self.recency = col("project_recency_score")
        self.tier = col("internship_tier") / 3.0
        self.apps = col("active_applications_normalized")

        self.groups = {
            "hi_cgpa_hi_skill": (self.cgpa > 8.5) & (self.skill > 0.7),
            "trap": (self.cgpa > 8.5) & (self.skill < 0.3),
            "rescue": (self.cgpa < 7.5) & (self.cf_rating > 1600),
            "lo_lo": (self.cgpa < 7.0) & (self.skill < 0.3),
            "cp_high": self.cf_rating > 1400,
            "cp_zero": self.cf_rating == 0,
        }

    def stage_probabilities(self, coefs: dict[str, dict[str, float]]) -> tuple[np.ndarray, ...]:
        s, t, o = coefs["SHORTLIST_COEFS"], coefs["TECHNICAL_COEFS"], coefs["OFFER_COEFS"]
        p1 = _sigmoid(s["intercept"] + s["cgpa_standing"] * self.standing
                      + s["jd_skill_coverage"] * self.coverage
                      + s["resume_completeness"] * self.completeness
                      + s["branch_match"] * self.branch_match)
        p2 = _sigmoid(t["intercept"] + t["cp_rating"] * self.cp + t["skill_depth"] * self.skill
                      + t["project_recency"] * self.recency + t["internship_tier"] * self.tier)
        p3 = _sigmoid(o["intercept"] + o["technical_score"] * p2 + o["internship_tier"] * self.tier
                      + o["resume_completeness"] * self.completeness + o["active_applications"] * self.apps)
        return p1, p2, p3

    def expected_rates(self, coefs: dict[str, dict[str, float]]) -> list[float]:
        p1, p2, p3 = self.stage_probabilities(coefs)
        placed = np.cbrt(p1 * p2 * p3)  # overall placement score (geometric mean)
        g = self.groups

        def tech_given_shortlisted(mask: np.ndarray) -> float:
            return float((p1[mask] * p2[mask]).sum() / p1[mask].sum())

        return [
            float(placed[g["hi_cgpa_hi_skill"]].mean()),
            float(placed[g["trap"]].mean()),
            float(placed[g["rescue"]].mean()),
            float(placed[g["lo_lo"]].mean()),
            tech_given_shortlisted(g["cp_high"]),
            tech_given_shortlisted(g["cp_zero"]),
            float(p1[g["trap"]].mean()),
            float(p1.mean()),
            float((p1 * p2).sum() / p1.sum()),
            float((p1 * p2 * p3).sum() / (p1 * p2).sum()),
        ]


def vector_to_coefs(x: np.ndarray) -> dict[str, dict[str, float]]:
    coefs: dict[str, dict[str, float]] = {stage: {} for stage, _ in STAGES}
    for (stage, key), value in zip(PARAM_INDEX, x):
        coefs[stage][key] = float(value)
    return coefs


def current_vector() -> np.ndarray:
    return np.array([getattr(gen, stage)[key] for stage, key in PARAM_INDEX], dtype=float)


def sampled_rates(candidates: list[gen.SyntheticCandidate]) -> list[float]:
    """
    Rates measured on the generator's own output. The placement score has no
    sampled label, so those four rows use the generator's stored stage
    probabilities (p_shortlist, ...), which checks the numpy formulas above
    against the generator. The other rows use sampled labels.
    """
    def mean_score(subset: list) -> float:
        return float(np.mean([np.cbrt(c.p_shortlist * c.p_technical * c.p_offer) for c in subset]))

    def rate(subset: list, label) -> float:
        return sum(1 for c in subset if label(c)) / len(subset) if subset else float("nan")

    shortlisted = [c for c in candidates if c.shortlisted]
    cleared = [c for c in shortlisted if c.technical_cleared]
    return [
        mean_score([c for c in candidates if c.cgpa > 8.5 and c.skill_depth_score > 0.7]),
        mean_score([c for c in candidates if c.cgpa > 8.5 and c.skill_depth_score < 0.3]),
        mean_score([c for c in candidates if c.cgpa < 7.5 and c.cf_rating > 1600]),
        mean_score([c for c in candidates if c.cgpa < 7.0 and c.skill_depth_score < 0.3]),
        rate([c for c in shortlisted if c.cf_rating > 1400], lambda c: c.technical_cleared),
        rate([c for c in shortlisted if c.cf_rating == 0], lambda c: c.technical_cleared),
        rate([c for c in candidates if c.cgpa > 8.5 and c.skill_depth_score < 0.3], lambda c: c.shortlisted),
        rate(candidates, lambda c: c.shortlisted),
        rate(shortlisted, lambda c: c.technical_cleared),
        rate(cleared, lambda c: c.offer_made),
    ]


def main() -> None:
    print(f"Generating {SAMPLE_SIZE} candidates (seed {SAMPLE_SEED})...")
    sample = Sample(gen.generate_dataset(SAMPLE_SIZE, SAMPLE_SEED))
    print("Subgroup sizes:", {k: int(v.sum()) for k, v in sample.groups.items()}, "\n")

    targets = np.array([t.value for t in TARGETS])
    weights = np.array([t.weight for t in TARGETS])

    def loss(x: np.ndarray) -> float:
        rates = np.array(sample.expected_rates(vector_to_coefs(x)))
        coef_norm = sum(v ** 2 for (_, key), v in zip(PARAM_INDEX, x) if key != "intercept")
        return float(np.sum(weights * (rates - targets) ** 2) + L2_PENALTY * coef_norm)

    start = np.clip(current_vector(), [b[0] for b in BOUNDS], [b[1] for b in BOUNDS])
    result = minimize(loss, start, method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": 2000})
    fitted = vector_to_coefs(result.x)
    print(f"Optimiser: {result.message} | loss {loss(start):.4f} -> {result.fun:.4f}\n")

    # Install the fitted coefficients and regenerate through the real generator
    for stage, _ in STAGES:
        getattr(gen, stage).update({k: round(v, 2) for k, v in fitted[stage].items()})
    candidates = gen.generate_dataset(SAMPLE_SIZE, SAMPLE_SEED)
    expected = Sample(candidates).expected_rates({stage: getattr(gen, stage) for stage, _ in STAGES})
    sampled = sampled_rates(candidates)

    print(f"{'target':<48}{'goal':>6}{'expected':>10}{'sampled':>9}  source")
    for target, e, s in zip(TARGETS, expected, sampled):
        flag = "" if abs(s - target.value) <= 0.05 else "  <-- off by more than 0.05"
        print(f"{target.name:<48}{target.value:>6.2f}{e:>10.2f}{s:>9.2f}  {target.source}{flag}")

    print("\nPaste into synthetic_data_generator.py:\n")
    for stage, keys in STAGES:
        print(f"{stage} = {{")
        for key in keys:
            print(f'    "{key}": {getattr(gen, stage)[key]},')
        print("}")


if __name__ == "__main__":
    main()
