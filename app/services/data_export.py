"""
Exports generated synthetic candidates to CSV for model training.
Kept separate from generation logic so the generator stays pure
(testable without file I/O side effects).
"""

import csv
from pathlib import Path

from app.services.synthetic_data_generator import SyntheticCandidate


def export_to_csv(candidates: list[SyntheticCandidate], output_path: str) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "branch", "cgpa", "skill_depth_score", "cp_rating_normalized",
        "cf_rating", "project_count", "internship_tier",
        "active_applications", "resume_completeness",
        "shortlisted", "technical_cleared", "offer_made",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in candidates:
            writer.writerow({
                "branch": c.branch,
                "cgpa": c.cgpa,
                "skill_depth_score": c.skill_depth_score,
                "cp_rating_normalized": c.cp_rating_normalized,
                "cf_rating": c.cf_rating,
                "project_count": c.project_count,
                "internship_tier": c.internship_tier,
                "active_applications": c.active_applications,
                "resume_completeness": c.resume_completeness,
                "shortlisted": int(c.shortlisted),
                "technical_cleared": int(c.technical_cleared),
                "offer_made": int(c.offer_made),
            })