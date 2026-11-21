"""
Pydantic response models for placement readiness with SHAP explanations
(Sections 5.5 and 5.6). Returned by readiness_service and, from Week 3
step 6, by GET /api/readiness/{candidate_id}.

All probabilities and points are on a 0-100 scale.
"""

from pydantic import BaseModel, Field


class FeatureContribution(BaseModel):
    feature: str = Field(description="Model feature name")
    label: str = Field(description="Human-readable feature name")
    value: float = Field(description="The candidate's feature value")
    value_display: str = Field(description="The value phrased for a person")
    points: float = Field(
        description="Percentage points this feature moved this stage's probability "
        "relative to the reference candidate (SHAP, mapped from log-odds)"
    )


class StageExplanation(BaseModel):
    key: str
    name: str
    probability: float = Field(description="This candidate's probability of passing this stage")
    reference_probability: float = Field(description="Probability for the reference candidate")
    contributions: list[FeatureContribution] = Field(description="Sorted by absolute impact")


class FeatureImpact(BaseModel):
    feature: str
    label: str
    value_display: str
    overall_points: float = Field(
        description="This feature's share of (overall placement score - reference score), "
        "summed over every stage that uses it. Shares are taken in log space, so all "
        "features' overall_points add up exactly to that difference"
    )
    stages: list[str] = Field(description="Stages where this feature acts")


class ReadinessGap(FeatureImpact):
    actionable: bool = Field(description="False for features a student cannot change quickly")
    recommendation: str


class ReadinessResult(BaseModel):
    recommendation: str = Field(
        description="Top recommendation (blueprint Section 5.6): the bottleneck stage and what to fix first"
    )
    overall_readiness: float = Field(
        description="Overall placement score: geometric mean of the three stage probabilities "
        "(the cube root of end_to_end_probability). Stored as readiness_scores.overall_score"
    )
    reference_overall_readiness: float = Field(description="Overall placement score of the reference candidate")
    end_to_end_probability: float = Field(
        description="P(shortlisted) x P(technical | shortlisted) x P(offer | technical)"
    )
    stages: list[StageExplanation]
    feature_impacts: list[FeatureImpact] = Field(
        description="Every feature's effect on overall readiness, most negative first"
    )
    top_gaps: list[ReadinessGap] = Field(
        description="Top 3 actionable improvements (blueprint Section 7), most damaging first. "
        "Hard-to-change drags such as CGPA appear only in feature_impacts"
    )
    strengths: list[FeatureImpact]
    reference: str = Field(description="What the points are measured against")
    disclaimer: str
