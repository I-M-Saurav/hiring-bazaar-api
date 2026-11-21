"""
Calibration probe for SEMANTIC_THRESHOLD in app/services/skill_extractor.py.

Embeds phrases that SHOULD map to a vocabulary skill (synonyms,
spelling variants) and phrases that should NOT (human languages, soft
skills, tools missing from the vocabulary), and prints each phrase's
closest vocabulary alias and cosine similarity.

Result when the threshold was chosen (2026-11-21, all-MiniLM-L6-v2):
  positives: 21 of 25 at or above 0.72 (misses are vague phrases:
             "k8s orchestration" 0.64, "Linux shell" 0.67, "object
             detection" 0.71, "continuous deployment" 0.44)
  negatives: highest 0.67 ("jQuery" -> JavaScript), so 0 of 25 pass
A miss leaves a phrase in unrecognised_skill_phrases; a false match would
invent a skill, which is worse - hence a threshold above every negative.

This is a small hand-made probe, not a measured precision figure. Precision
on real resumes comes from tests/eval_skill_extraction.py.

Run from hiring-bazaar-api with the venv active:
    python tests/test_semantic_skill_threshold_manual.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.skill_extractor import SEMANTIC_THRESHOLD, SemanticSkillMatcher

POSITIVES = [
    "ReactJS framework", "Postgres DB", "Amazon cloud", "tensor flow", "scikit", "Golang programming",
    "k8s orchestration", "Mongo database", "Node", "Express js", "Natural Language Processing (NLP)",
    "Neural networks", "REST APIs", "Restful web services", "pytorch lightning",
    "Data structures and algorithms", "object detection", "Docker containers", "continuous deployment",
    "Github Actions", "Jupyter notebooks", "Vue 3", "next js 14", "Fast API", "Linux shell",
]
NEGATIVES = [
    "English", "Hindi", "Team leadership", "Public speaking", "MS Office", "Problem solving",
    "Communication", "Event management", "Photoshop", "AutoCAD", "MATLAB", "Excel", "Tableau",
    "Power BI", "SAP", "Salesforce", "Selenium", "JIRA", "Hadoop", "Spark", "Kotlin", "Swift",
    "Bootstrap", "jQuery", "PHP",
]

if __name__ == "__main__":
    matcher = SemanticSkillMatcher()
    for title, phrases, should_match in (("SHOULD MATCH", POSITIVES, True), ("SHOULD NOT MATCH", NEGATIVES, False)):
        print(f"{title} (threshold {SEMANTIC_THRESHOLD})")
        results = matcher.best_matches(phrases)
        passed = 0
        for phrase, skill, score in sorted(results, key=lambda r: -r[2]):
            accepted = score >= SEMANTIC_THRESHOLD
            passed += accepted == should_match
            print(f"  {'ok ' if accepted == should_match else 'X  '} {phrase:<34} -> {skill:<24} {score:.3f}")
        print(f"  {passed}/{len(phrases)} as intended\n")
