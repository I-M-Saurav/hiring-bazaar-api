"""
Generates the training dataset and reports it against the calibration
targets (same definitions as app/ml/calibrate_synthetic_data.py).

Run from hiring-bazaar-api with the venv active:
    python tests/test_synthetic_data_manual.py
"""

import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.ml.calibrate_synthetic_data import TARGETS, sampled_rates
from app.services.data_export import export_to_csv
from app.services.synthetic_data_generator import BRANCHES, generate_dataset

if __name__ == "__main__":
    dataset = generate_dataset(n=4000, seed=42)
    print(f"Generated {len(dataset)} synthetic candidates\n")

    def rate(subset, label_fn):
        return sum(1 for c in subset if label_fn(c)) / len(subset) if subset else 0.0

    print("=" * 78)
    print("CALIBRATION TARGETS (Section 10; subgroups with small n are noisy)")
    print("=" * 78)
    for target, achieved in zip(TARGETS, sampled_rates(dataset)):
        print(f"  {target.name:<48} {achieved:5.2f}  (goal {target.value:.2f}, {target.source})")

    print()
    print("=" * 78)
    print("BRANCHES (why CGPA is a percentile, and how branch filters bite)")
    print("=" * 78)
    for branch in BRANCHES:
        members = [c for c in dataset if c.branch == branch]
        print(f"  {branch:<11} n={len(members):<4} mean CGPA {mean(c.cgpa for c in members):.2f}"
              f"  branch_match {members[0].branch_match:.2f}"
              f"  shortlist rate {rate(members, lambda c: c.shortlisted):.2f}")

    print()
    print("=" * 78)
    print("FUNNEL")
    print("=" * 78)
    shortlisted = [c for c in dataset if c.shortlisted]
    cleared = [c for c in shortlisted if c.technical_cleared]
    print(f"  Shortlist rate:                        {rate(dataset, lambda c: c.shortlisted):.2%}")
    print(f"  Technical clear rate (of shortlisted): {rate(shortlisted, lambda c: c.technical_cleared):.2%}")
    print(f"  Offer rate (of technical cleared):     {rate(cleared, lambda c: c.offer_made):.2%}")

    export_to_csv(dataset, "data/synthetic_candidates.csv")
    print(f"\nSaved {len(dataset)} candidates to data/synthetic_candidates.csv")
