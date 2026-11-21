"""
Single source of truth for the three readiness sub-models (Section 5.5):
which features each one uses, in what order, and where it is saved.

Both the training scripts and the inference service (readiness_service)
import from here, so the feature order a model was trained with and the
order it is fed at inference cannot drift apart.
"""

from dataclasses import dataclass
from pathlib import Path

TRAINED_MODELS_DIR = Path(__file__).parent / "trained_models"


@dataclass(frozen=True)
class SubModelSpec:
    key: str
    display_name: str
    feature_columns: tuple[str, ...]
    target_column: str
    oracle_column: str  # simulator's true probability - diagnostics only
    model_filename: str

    @property
    def model_path(self) -> Path:
        return TRAINED_MODELS_DIR / self.model_filename


SHORTLISTING = SubModelSpec(
    key="shortlisting",
    display_name="Resume shortlisting",
    # Blueprint Section 5.5. jd_skill_coverage_ratio and branch_match are
    # measured over the candidate's target JDs (the college's active JDs).
    feature_columns=(
        "cgpa_percentile_in_branch",
        "resume_completeness",
        "jd_skill_coverage_ratio",
        "branch_match",
    ),
    target_column="shortlisted",
    oracle_column="p_shortlist",
    model_filename="shortlisting_model.json",
)

TECHNICAL = SubModelSpec(
    key="technical",
    display_name="Technical round",
    feature_columns=(
        "cp_rating_normalized",
        "skill_depth_score",
        "project_recency_score",
        "internship_tier",
    ),
    target_column="technical_cleared",
    oracle_column="p_technical",
    model_filename="technical_model.json",
)

# technical_score is Sub-Model 2's predicted probability (stacking).
OFFER = SubModelSpec(
    key="offer",
    display_name="Offer conversion",
    feature_columns=(
        "technical_score",
        "internship_tier",
        "resume_completeness",
        "active_applications_normalized",
    ),
    target_column="offer_made",
    oracle_column="p_offer",
    model_filename="offer_model.json",
)

SUB_MODELS: tuple[SubModelSpec, ...] = (SHORTLISTING, TECHNICAL, OFFER)
