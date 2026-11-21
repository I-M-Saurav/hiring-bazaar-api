"""
Placement readiness with SHAP explanations (Sections 5.5 and 5.6).

Runs the three XGBoost sub-models as a funnel:
    shortlisting -> technical round -> offer
and explains every stage with SHAP TreeExplainer.

How the explanation works
-------------------------
1. Per stage, TreeExplainer gives exact Shapley values in log-odds space:
   reference_margin + sum(shap_i) == model margin. The reference is the
   average candidate in the training data, so every number reads as
   "compared to a typical candidate".

2. Log-odds are not readable, so each stage's SHAP values are mapped to
   percentage points of probability by splitting the stage's total change
   (p - p_reference) in proportion to each feature's log-odds share. The
   points still add up exactly to the stage's probability. Because the
   logistic link is monotonic, every feature keeps its sign.

3. Overall placement score = geometric mean of the three stage
   probabilities = cube root of the end-to-end probability
   P(shortlist) x P(technical | shortlisted) x P(offer | technical cleared).
   - It ranks candidates exactly like the end-to-end probability (a
     monotonic transform of it), so no hand-picked weights are involved.
   - It reads as "the pass rate you would need at every stage to have this
     overall chance", on the same 0-100 scale as the stage scores. The
     blueprint's Section 5.6 example (88/41/58 -> 62) and the TPO buckets
     (>70 ready, 40-70 needs prep, <40 behind) assume this scale; the raw
     product (21 in that example) does not fit them.
   - The raw end-to-end probability is reported too.
   Gaps are ranked by their effect on this overall score. Because
   log(score) = mean of log(stage probability), each stage's change in
   log-probability is split across its features by the same SHAP shares,
   summed per feature across stages (internship tier and resume
   completeness act in several), and the total change in the score (in
   points, vs the reference candidate) is split by those log shares. The
   result is exactly additive.
   A first-order product rule (stage points x other stages' probabilities)
   was tried first and rejected: for a weak candidate every effect shrinks
   towards zero, so actionable gaps fell below the reporting threshold.

4. technical_score (an input of the offer model) is Sub-Model 2's output,
   so its gap is reported as "technical-round readiness" and its
   recommendation points to the technical-round features.

The models are trained on simulated data (see synthetic_data_generator),
so the explanations describe the patterns that simulation encodes.
"""

import math
from functools import lru_cache

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from app.ml.model_registry import OFFER, SHORTLISTING, SUB_MODELS, TECHNICAL, SubModelSpec
from app.models.readiness import (
    FeatureContribution,
    FeatureImpact,
    ReadinessGap,
    ReadinessResult,
    StageExplanation,
)
from app.services.feature_engineering import CandidateFeatures

CP_RATING_CEILING = 2400  # matches compute_cp_rating_normalized
MAX_ACTIVE_APPLICATIONS = 10  # matches compute_active_applications_normalized
TOP_N_GAPS = 3
TOP_N_STRENGTHS = 3
MIN_REPORTED_POINTS = 0.5  # ignore impacts below half a percentage point

FEATURE_LABELS: dict[str, str] = {
    "cgpa_percentile_in_branch": "CGPA standing in branch",
    "skill_depth_score": "Skill depth",
    "cp_rating_normalized": "Competitive programming",
    "project_recency_score": "Project recency",
    "internship_tier": "Internship experience",
    "resume_completeness": "Resume completeness",
    "jd_skill_coverage_ratio": "Skill match with target roles",
    "branch_match": "Branch eligibility",
    "active_applications_normalized": "Active applications",
    "technical_score": "Technical-round readiness",
}

# Features a student cannot change meaningfully within a placement season.
NOT_ACTIONABLE = {"cgpa_percentile_in_branch", "branch_match"}

INTERNSHIP_TIER_NAMES = {0: "no internship", 1: "service company", 2: "product company", 3: "top-tier / FAANG"}


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _display_value(feature: str, value: float) -> str:
    if feature == "cgpa_percentile_in_branch":
        return f"{_ordinal(round(value * 100))} percentile in branch"
    if feature == "skill_depth_score":
        return f"{value:.2f} on a 0-1 scale"
    if feature == "cp_rating_normalized":
        return "no rating" if value <= 0 else f"about {round(value * CP_RATING_CEILING)} rating"
    if feature == "project_recency_score":
        return "no projects" if value <= 0 else f"{value:.2f} (1.0 = all projects this year)"
    if feature == "internship_tier":
        return INTERNSHIP_TIER_NAMES.get(int(value), str(value))
    if feature == "resume_completeness":
        return f"{round(value * 6)} of 6 sections"
    if feature == "jd_skill_coverage_ratio":
        return f"{value * 100:.0f}% of target roles' required skills on average"
    if feature == "branch_match":
        return f"eligible for {value * 100:.0f}% of target roles"
    if feature == "active_applications_normalized":
        return f"{round(value * MAX_ACTIVE_APPLICATIONS)} active applications"
    if feature == "technical_score":
        return f"{value * 100:.0f}% predicted technical-round clearance"
    return f"{value:.2f}"


def _recommendation(feature: str, value: float) -> str:
    if feature == "skill_depth_score":
        return (
            "Deepen rather than broaden your skills: build one substantial project with an advanced "
            "skill (system design, cloud, ML, distributed systems). Skill depth is an average, so "
            "listing basic tools like MS Office lowers it."
        )
    if feature == "cp_rating_normalized":
        if value <= 0:
            return "Start a competitive programming record: take part in Codeforces or LeetCode contests regularly."
        return (
            f"Push your competitive programming rating above about {round(value * CP_RATING_CEILING) + 200} "
            "with regular contests and topic-wise practice."
        )
    if feature == "project_recency_score":
        if value <= 0:
            return "Add at least one project to your resume, ideally built this year."
        return "Add a recent project: older projects count for less than ones built this year."
    if feature == "internship_tier":
        if value <= 0:
            return "Pursue an internship. Any internship helps, and product or top-tier companies count most."
        return "Aim for a stronger next internship (product or top-tier company)."
    if feature == "resume_completeness":
        return (
            "Complete your resume: make sure name, email, CGPA, skills, projects and internships "
            "each have a clear section the parser can find."
        )
    if feature == "jd_skill_coverage_ratio":
        return (
            "Close the keyword gap with your target roles: learn and list the skills their JDs ask for "
            "most often, backed by a project that uses them. Resume screens match these keywords."
        )
    if feature == "branch_match":
        return (
            "Many target roles filter out your branch. Prioritise the roles open to it, and show "
            "cross-branch skills (software, analytics) for the ones that are."
        )
    if feature == "active_applications_normalized":
        return "Apply to more relevant roles; more active applications mean more chances to convert."
    if feature == "technical_score":
        return (
            "Technical-round readiness is holding back your offer chances. Work on the technical-round "
            "factors: competitive programming, skill depth and recent projects."
        )
    if feature == "cgpa_percentile_in_branch":
        return (
            "CGPA is hard to move quickly. Keep it from slipping, and offset it with skill depth and "
            "projects, which can compensate for a lower CGPA."
        )
    return "Improve this factor."


STAGE_NOUNS = {
    SHORTLISTING.key: "resume shortlisting",
    TECHNICAL.key: "technical rounds",
    OFFER.key: "offer conversion",
}
ON_TRACK_PROBABILITY = 80.0


def _headline_recommendation(stages: list[StageExplanation], gaps: list[ReadinessGap]) -> str:
    """
    The single "Top recommendation" of blueprint Section 5.6: name the
    bottleneck stage (lowest probability relative to the reference
    candidate) and what to fix first inside that stage.
    """
    relative = {s.key: s.probability / max(s.reference_probability, 1e-6) for s in stages}
    by_key = {s.key: s for s in stages}
    bottleneck = by_key[min(relative, key=relative.get)]
    strongest = by_key[max(relative, key=relative.get)]

    if min(s.probability for s in stages) >= ON_TRACK_PROBABILITY:
        return (
            "You are on track at every stage. Keep your strengths current (recent projects, "
            "contest activity) through placement season."
        )

    # Priorities: the actionable features pulling the bottleneck stage down
    # the most, by that stage's own points; else the overall top gaps.
    stage_drags = [
        c for c in sorted(bottleneck.contributions, key=lambda c: c.points)
        if c.points <= -MIN_REPORTED_POINTS and c.feature not in NOT_ACTIONABLE
    ]
    priorities = [c.label.lower() for c in stage_drags[:2]] or [g.label.lower() for g in gaps[:2]]
    priority_text = f" Priority: {' and '.join(priorities)}." if priorities else ""

    if relative[bottleneck.key] >= 1:
        return (
            f"You are ahead of a typical candidate at every stage. Your weakest stage is "
            f"{STAGE_NOUNS[bottleneck.key]} ({bottleneck.probability:.0f}%).{priority_text}"
        )

    if strongest.key != bottleneck.key and relative[strongest.key] > 1:
        opening = f"Your {STAGE_NOUNS[strongest.key]} chances are good ({strongest.probability:.0f}%). But"
    else:
        opening = "Overall,"
    sentence = (
        f"{opening} {STAGE_NOUNS[bottleneck.key]} will be your bottleneck ({bottleneck.probability:.0f}% vs "
        f"{bottleneck.reference_probability:.0f}% for a typical candidate).{priority_text}"
    )
    return sentence[0].upper() + sentence[1:]


def _model_inputs(features: CandidateFeatures) -> dict[str, float]:
    """Maps the engineered features onto the model column names."""
    return {
        "cgpa_percentile_in_branch": features.cgpa_percentile_in_branch,
        "skill_depth_score": features.skill_depth_score,
        "cp_rating_normalized": features.cp_rating_normalized,
        "project_recency_score": features.project_recency_score,
        "internship_tier": float(features.internship_tier),
        "resume_completeness": features.resume_completeness,
        "jd_skill_coverage_ratio": features.jd_skill_coverage_ratio,
        "branch_match": features.branch_match,
        # CandidateFeatures stores the already-normalised count under this name
        "active_applications_normalized": features.active_applications_count,
    }


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class _ExplainedSubModel:
    def __init__(self, spec: SubModelSpec):
        if not spec.model_path.exists():
            raise FileNotFoundError(
                f"{spec.model_path} not found. Train it first, e.g. python app/ml/train_{spec.key}_model.py"
            )
        self.spec = spec
        self.booster = xgb.Booster()
        self.booster.load_model(str(spec.model_path))
        if tuple(self.booster.feature_names or ()) != spec.feature_columns:
            raise ValueError(
                f"{spec.model_filename} was trained with features {self.booster.feature_names}, "
                f"but the registry expects {list(spec.feature_columns)}. Retrain the model."
            )
        self.explainer = shap.TreeExplainer(self.booster)
        # Reference = XGBoost's own bias term (the last column of its native
        # TreeSHAP output), which is constant across rows. shap's
        # explainer.expected_value can differ from it slightly on this
        # xgboost/shap version pair (0.389 vs 0.399 log-odds was observed),
        # which breaks reference + sum(shap) == margin. The per-feature SHAP
        # values themselves match XGBoost's native ones exactly.
        probe = pd.DataFrame([[0.0] * len(spec.feature_columns)], columns=list(spec.feature_columns))
        self.reference_margin = float(self.booster.predict(xgb.DMatrix(probe), pred_contribs=True)[0][-1])

    def explain(self, inputs: dict[str, float]) -> tuple[float, float, dict[str, float], dict[str, float]]:
        """
        Returns (probability, reference_probability, points, log_contributions):
          points            per feature, probability scale (0-1); sums to p - p_reference
          log_contributions per feature; sums to log(p) - log(p_reference)
        """
        row = pd.DataFrame([[inputs[c] for c in self.spec.feature_columns]], columns=list(self.spec.feature_columns))
        margin = float(self.booster.predict(xgb.DMatrix(row), output_margin=True)[0])
        shap_values = np.asarray(self.explainer.shap_values(row)).reshape(-1)
        additivity_error = abs(self.reference_margin + float(shap_values.sum()) - margin)
        if additivity_error > 1e-3:
            raise RuntimeError(
                f"SHAP additivity check failed for {self.spec.key}: error {additivity_error:.4f} log-odds"
            )

        probability = _sigmoid(margin)
        reference_probability = _sigmoid(self.reference_margin)
        total_log_odds = margin - self.reference_margin
        if abs(total_log_odds) > 1e-9:
            scale = (probability - reference_probability) / total_log_odds
            log_scale = (math.log(probability) - math.log(reference_probability)) / total_log_odds
        else:  # no net change: fall back to the local slopes at this point
            scale = probability * (1 - probability)
            log_scale = 1 - probability
        points = {c: float(v * scale) for c, v in zip(self.spec.feature_columns, shap_values)}
        log_contributions = {c: float(v * log_scale) for c, v in zip(self.spec.feature_columns, shap_values)}
        return probability, reference_probability, points, log_contributions


class ReadinessService:
    def __init__(self):
        self._models = {spec.key: _ExplainedSubModel(spec) for spec in SUB_MODELS}

    def assess(self, features: CandidateFeatures) -> ReadinessResult:
        inputs = _model_inputs(features)

        stage_outputs: dict[str, tuple[float, float, dict[str, float], dict[str, float]]] = {}
        stage_outputs[SHORTLISTING.key] = self._models[SHORTLISTING.key].explain(inputs)
        stage_outputs[TECHNICAL.key] = self._models[TECHNICAL.key].explain(inputs)
        inputs["technical_score"] = stage_outputs[TECHNICAL.key][0]
        stage_outputs[OFFER.key] = self._models[OFFER.key].explain(inputs)

        end_to_end = float(np.prod([out[0] for out in stage_outputs.values()]))
        end_to_end_reference = float(np.prod([out[1] for out in stage_outputs.values()]))
        n_stages = len(stage_outputs)
        overall = end_to_end ** (1 / n_stages)  # geometric mean of stage probabilities
        overall_reference = end_to_end_reference ** (1 / n_stages)

        # Per-feature share of log(overall) - log(overall_reference): each stage's
        # log contributions summed over stages, divided by the number of stages.
        log_share: dict[str, float] = {}
        for _, _, _, log_contributions in stage_outputs.values():
            for feature, value in log_contributions.items():
                log_share[feature] = log_share.get(feature, 0.0) + value / n_stages
        total_log = math.log(overall) - math.log(overall_reference)
        overall_scale = (overall - overall_reference) / total_log if abs(total_log) > 1e-9 else overall
        overall_effect = {f: v * overall_scale for f, v in log_share.items()}

        stages: list[StageExplanation] = []
        feature_stages: dict[str, list[str]] = {}
        for spec in SUB_MODELS:
            probability, reference_probability, points, _ = stage_outputs[spec.key]
            contributions = []
            for feature, pts in points.items():
                contributions.append(FeatureContribution(
                    feature=feature,
                    label=FEATURE_LABELS[feature],
                    value=round(inputs[feature], 4),
                    value_display=_display_value(feature, inputs[feature]),
                    points=round(pts * 100, 2),
                ))
                feature_stages.setdefault(feature, []).append(spec.display_name)
            contributions.sort(key=lambda c: abs(c.points), reverse=True)
            stages.append(StageExplanation(
                key=spec.key,
                name=spec.display_name,
                probability=round(probability * 100, 2),
                reference_probability=round(reference_probability * 100, 2),
                contributions=contributions,
            ))

        def impact(feature: str) -> dict:
            return {
                "feature": feature,
                "label": FEATURE_LABELS[feature],
                "value_display": _display_value(feature, inputs[feature]),
                "overall_points": round(overall_effect[feature] * 100, 2),
                "stages": feature_stages[feature],
            }

        ranked = sorted(overall_effect, key=overall_effect.get)
        negative = [f for f in ranked if overall_effect[f] * 100 <= -MIN_REPORTED_POINTS]
        # Blueprint Section 7: top_gaps = "top 3 actionable improvements".
        # Hard-to-change drags (CGPA) stay visible in feature_impacts.
        gap_features = [f for f in negative if f not in NOT_ACTIONABLE][:TOP_N_GAPS]
        gaps = [
            ReadinessGap(
                **impact(f),
                actionable=f not in NOT_ACTIONABLE,
                recommendation=_recommendation(f, inputs[f]),
            )
            for f in gap_features
        ]
        strengths = [
            FeatureImpact(**impact(f))
            for f in reversed(ranked) if overall_effect[f] * 100 >= MIN_REPORTED_POINTS
        ][:TOP_N_STRENGTHS]

        return ReadinessResult(
            recommendation=_headline_recommendation(stages, gaps),
            overall_readiness=round(overall * 100, 2),
            reference_overall_readiness=round(overall_reference * 100, 2),
            end_to_end_probability=round(end_to_end * 100, 2),
            stages=stages,
            feature_impacts=[FeatureImpact(**impact(f)) for f in ranked],
            top_gaps=gaps,
            strengths=strengths,
            reference=(
                "Points are measured against the average candidate in the training data "
                f"(reference stage probabilities: "
                + ", ".join(f"{s.name.lower()} {s.reference_probability:.0f}%" for s in stages)
                + ")."
            ),
            disclaimer=(
                "Models are trained on simulated placement data calibrated to placement statistics, "
                "not on real outcomes. Treat scores as guidance, not a prediction."
            ),
        )


@lru_cache
def get_readiness_service() -> ReadinessService:
    """Singleton: models and explainers load once per process."""
    return ReadinessService()
