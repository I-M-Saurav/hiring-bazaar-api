import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.feature_engineering import build_candidate_features

if __name__ == "__main__":
    # Scenario from the blueprint: high CGPA, low skill depth (the "CGPA trap")
    features_high_cgpa_low_skill = build_candidate_features(
        cgpa=9.2,
        branch_cgpas=[6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.2, 6.8, 7.2, 8.8],
        skills=["MS Word", "Excel", "HTML"],
        cf_rating=None,
        projects=[],
        internships=[],
        parsed_profile={"name": "A", "email": "a@x.com", "cgpa": 9.2, "skills": True, "projects": False, "internships": False},
        jd_skills=["Python", "React", "System Design"],
        active_applications_count=2,
    )

    # Scenario: lower CGPA, strong CP + skills (the "skills rescue" case)
    features_low_cgpa_high_skill = build_candidate_features(
        cgpa=7.1,
        branch_cgpas=[6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.2, 6.8, 7.2, 8.8],
        skills=["React", "Node.js", "C++", "System Design", "Competitive Programming"],
        cf_rating=1650,
        projects=[{"year": 2026}, {"year": 2025}],
        internships=[{"tier": 2}],
        parsed_profile={"name": "B", "email": "b@x.com", "cgpa": 7.1, "skills": True, "projects": True, "internships": True},
        jd_skills=["Python", "React", "System Design"],
        active_applications_count=5,
    )

    print("=" * 60)
    print("HIGH CGPA, LOW SKILL DEPTH (the CGPA trap):")
    print("=" * 60)
    for k, v in features_high_cgpa_low_skill.to_dict().items():
        print(f"  {k}: {v}")

    print()
    print("=" * 60)
    print("LOWER CGPA, HIGH SKILL DEPTH (skills rescue):")
    print("=" * 60)
    for k, v in features_low_cgpa_high_skill.to_dict().items():
        print(f"  {k}: {v}")