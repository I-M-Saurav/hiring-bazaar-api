"""
Manual check of the readiness service on contrasting profiles.

Verifies two invariants for every profile:
  - each stage's SHAP points add up to (probability - reference probability)
  - overall readiness == product of the three stage probabilities
then prints the explanation so it can be read like the UI would show it.

Run from hiring-bazaar-api with the venv active (train all three models first):
    python tests/test_readiness_manual.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.feature_engineering import build_candidate_features
from app.services.readiness_service import get_readiness_service

BRANCH_CGPAS = [6.2, 6.8, 7.0, 7.1, 7.4, 7.6, 7.9, 8.1, 8.3, 8.6, 8.9, 9.2]
FULL_PROFILE = {"name": "x", "email": "x@x.com", "cgpa": 8.0, "skills": True, "projects": True, "internships": True}

PROFILES = {
    "CGPA trap: 9.2 CGPA, trivial skills, no CP/projects/internship": dict(
        cgpa=9.2, skills=["MS Word", "Excel", "PowerPoint", "C"], cf_rating=None,
        projects=[], internships=[],
        parsed_profile={"name": "x", "email": "x@x.com", "cgpa": 9.2, "skills": True},
        active_applications_count=2,
    ),
    "Skills rescue: 7.1 CGPA, strong skills, CP 1650, product internship": dict(
        cgpa=7.1, skills=["Python", "React", "System Design", "Docker", "AWS", "Machine Learning"],
        cf_rating=1650, projects=[{"year": 2026}, {"year": 2025}],
        internships=[{"tier": 2}], parsed_profile=FULL_PROFILE, active_applications_count=5,
    ),
    "Strong all-round: 8.9 CGPA, deep skills, CP 2000, FAANG internship": dict(
        cgpa=8.9, skills=["Distributed Systems", "System Design", "Kubernetes", "Competitive Programming"],
        cf_rating=2000, projects=[{"year": 2026}, {"year": 2026}],
        internships=[{"tier": 1}], parsed_profile=FULL_PROFILE, active_applications_count=6,
    ),
    "Weak: 6.5 CGPA, basic skills, nothing else, sparse resume": dict(
        cgpa=6.5, skills=["HTML", "CSS"], cf_rating=None, projects=[], internships=[],
        parsed_profile={"name": "x", "skills": True}, active_applications_count=0,
    ),
}


def check_invariants(result) -> None:
    for stage in result.stages:
        total = sum(c.points for c in stage.contributions)
        expected = stage.probability - stage.reference_probability
        assert abs(total - expected) < 0.1, f"{stage.key}: points {total:.2f} != {expected:.2f}"
    product = 1.0
    for stage in result.stages:
        product *= stage.probability / 100
    assert abs(product * 100 - result.overall_readiness) < 0.05, "overall != product of stages"
    impact_total = sum(i.overall_points for i in result.feature_impacts)
    expected_total = result.overall_readiness - result.reference_overall_readiness
    assert abs(impact_total - expected_total) < 0.1, f"impacts {impact_total:.2f} != {expected_total:.2f}"


if __name__ == "__main__":
    service = get_readiness_service()

    for title, kwargs in PROFILES.items():
        features = build_candidate_features(branch_cgpas=BRANCH_CGPAS, jd_skills=[], **kwargs)
        result = service.assess(features)
        check_invariants(result)

        print("=" * 78)
        print(title)
        print("=" * 78)
        print(f"OVERALL READINESS: {result.overall_readiness:.1f}%  (reference {result.reference_overall_readiness:.1f}%)")
        for stage in result.stages:
            print(f"  {stage.name:<20} {stage.probability:5.1f}%  (reference {stage.reference_probability:.1f}%)")
            for c in stage.contributions:
                print(f"      {c.points:+6.1f} pts  {c.label:<27} {c.value_display}")
        print(f"  Recommendation: {result.recommendation}")
        print("  Top gaps (effect on overall readiness):")
        for gap in result.top_gaps:
            flag = "" if gap.actionable else "  [hard to change]"
            print(f"    {gap.overall_points:+6.1f} pts  {gap.label} - {gap.value_display}{flag}")
            print(f"               -> {gap.recommendation}")
        print("  Strengths:")
        for s in result.strengths:
            print(f"    {s.overall_points:+6.1f} pts  {s.label} - {s.value_display}")
        print()

    print("Invariants held for all profiles: stage points sum to (p - reference), overall = product,\n"
          "feature impacts sum to (overall - reference overall).")
