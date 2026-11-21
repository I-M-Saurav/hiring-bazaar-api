"""
Prints the full parsed profile for the sample resume (blueprint Section 5.1).

Run from hiring-bazaar-api with the venv active:
    python tests/test_parser_manual.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.resume_parser import ResumeParser

if __name__ == "__main__":
    pdf_path = "tests/sample_resumes/23116088_Placement_sde_2026-09-20_15_42_13.pdf"
    result = ResumeParser().parse(pdf_path)

    print("=" * 70)
    print("PARSED PROFILE")
    print("=" * 70)
    for key in ("name", "email", "phone", "cgpa", "branch", "graduation_year", "page_count",
                "sections_found", "resume_completeness_score", "cp_handles"):
        print(f"  {key:<26} {result[key]}")

    print(f"\n  Skills ({len(result['skills'])}):")
    for evidence in result["skill_evidence"]:
        score = f" {evidence['score']:.2f}" if evidence["score"] is not None else ""
        print(f"    - {evidence['skill']:<24} [{evidence['method']}{score}]  {evidence['evidence'][:60]}")
    if result["unrecognised_skill_phrases"]:
        print(f"  Unrecognised skill phrases: {result['unrecognised_skill_phrases']}")

    print(f"\n  Projects ({len(result['projects'])}):")
    for project in result["projects"]:
        print(f"    - {project['title']}  ({project['dates']})  tech: {project['tech_stack']}")

    print(f"\n  Internships ({len(result['internships'])}):")
    for internship in result["internships"]:
        print(f"    - {internship['role']} @ {internship['company']}  tier {internship['tier']}  "
              f"{internship['duration_months']} months ({internship['dates']})")
    print("=" * 70)
