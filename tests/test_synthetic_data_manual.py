import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.data_export import export_to_csv
from app.services.synthetic_data_generator import BRANCHES, generate_dataset

if __name__ == "__main__":
    dataset = generate_dataset(n=800, seed=42)

    print(f"Generated {len(dataset)} synthetic candidates\n")

    def rate(subset, label_fn):
        if not subset:
            return 0.0
        return sum(1 for c in subset if label_fn(c)) / len(subset)

    print("=" * 60)
    print("VALIDATING TARGET CORRELATIONS (Section 10):")
    print("('placed' = shortlisted; small-n subgroups are noisy at 800 rows)")
    print("=" * 60)

    high_cgpa_high_skill = [c for c in dataset if c.cgpa > 8.5 and c.skill_depth_score > 0.7]
    print(f"P(placed | cgpa>8.5, skill_depth>0.7) = {rate(high_cgpa_high_skill, lambda c: c.shortlisted):.2f}"
          f"  (target: 0.91, n={len(high_cgpa_high_skill)})")

    high_cgpa_low_skill = [c for c in dataset if c.cgpa > 8.5 and c.skill_depth_score < 0.3]
    print(f"P(placed | cgpa>8.5, skill_depth<0.3) = {rate(high_cgpa_low_skill, lambda c: c.shortlisted):.2f}"
          f"  (target: 0.54, n={len(high_cgpa_low_skill)})")

    low_cgpa_high_cp = [c for c in dataset if c.cgpa < 7.5 and c.cf_rating > 1600]
    print(f"P(placed | cgpa<7.5, cp>1600)          = {rate(low_cgpa_high_cp, lambda c: c.shortlisted):.2f}"
          f"  (target: 0.78, n={len(low_cgpa_high_cp)})")

    low_cgpa_low_skill = [c for c in dataset if c.cgpa < 7.0 and c.skill_depth_score < 0.3]
    print(f"P(placed | cgpa<7.0, skill_depth<0.3) = {rate(low_cgpa_low_skill, lambda c: c.shortlisted):.2f}"
          f"  (target: 0.18, n={len(low_cgpa_low_skill)})")

    shortlisted_high_cp = [c for c in dataset if c.shortlisted and c.cf_rating > 1400]
    print(f"P(tech_clear | shortlisted, cp>1400)  = {rate(shortlisted_high_cp, lambda c: c.technical_cleared):.2f}"
          f"  (target: 0.82, n={len(shortlisted_high_cp)})")

    shortlisted_no_cp = [c for c in dataset if c.shortlisted and c.cf_rating == 0]
    print(f"P(tech_clear | shortlisted, cp==0)    = {rate(shortlisted_no_cp, lambda c: c.technical_cleared):.2f}"
          f"  (target: 0.31, n={len(shortlisted_no_cp)})")

    print()
    print("=" * 60)
    print("BRANCH GRADING NORMS (why CGPA is converted to a percentile):")
    print("=" * 60)
    for branch in BRANCHES:
        members = [c for c in dataset if c.branch == branch]
        print(f"  {branch:<11} n={len(members):<4} mean CGPA {mean(c.cgpa for c in members):.2f}"
              f"  shortlist rate {rate(members, lambda c: c.shortlisted):.2f}")

    print()
    print("=" * 60)
    print("OVERALL DATASET STATS:")
    print("=" * 60)
    print(f"Shortlist rate: {rate(dataset, lambda c: c.shortlisted):.2%}")
    print(f"Technical clear rate (of shortlisted): {rate([c for c in dataset if c.shortlisted], lambda c: c.technical_cleared):.2%}")
    print(f"Offer rate (of technical_cleared): {rate([c for c in dataset if c.technical_cleared], lambda c: c.offer_made):.2%}")

    export_to_csv(dataset, "data/synthetic_candidates.csv")
    print(f"\nSaved {len(dataset)} candidates to data/synthetic_candidates.csv")
