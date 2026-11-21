"""
Exports generated synthetic candidates to CSV for model training.
Kept separate from generation logic so the generator stays pure
(testable without file I/O side effects).

Column groups:
  raw profile fields   - branch, cgpa, cf_rating, project_count, ...
  engineered features  - what the sub-models train on (Section 5.4)
  diagnostics          - cgpa_standing and p_* are the simulator's latent
                         values; used only to report the oracle ROC-AUC,
                         never as model features
  labels               - shortlisted, technical_cleared, offer_made
"""

import csv
from dataclasses import asdict
from pathlib import Path

from app.services.synthetic_data_generator import SyntheticCandidate

FIELDNAMES = [
    # raw profile fields
    "branch", "cgpa", "cf_rating", "project_count", "active_applications",
    # engineered features
    "cgpa_percentile_in_branch", "skill_depth_score", "cp_rating_normalized",
    "project_recency_score", "internship_tier", "resume_completeness",
    "active_applications_normalized", "jd_skill_coverage_ratio", "branch_match",
    # diagnostics (never model features)
    "cgpa_standing", "p_shortlist", "p_technical", "p_offer",
    # labels
    "shortlisted", "technical_cleared", "offer_made",
]
LABEL_COLUMNS = {"shortlisted", "technical_cleared", "offer_made"}


def export_to_csv(candidates: list[SyntheticCandidate], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for c in candidates:
            row = asdict(c)
            writer.writerow({
                name: int(row[name]) if name in LABEL_COLUMNS else row[name]
                for name in FIELDNAMES
            })
