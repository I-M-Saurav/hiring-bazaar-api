import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.matching_service import MatchingService

if __name__ == "__main__":
    matcher = MatchingService()

    results = matcher.match_candidates_to_jd(
        jd_title="Machine Learning Engineer",
        jd_description=(
            "We are looking for a machine learning engineer to build and "
            "deploy deep learning models for computer vision applications."
        ),
        required_skills=["Python", "Machine Learning", "Deep Learning", "PyTorch"],
    )

    print("=" * 70)
    print("FINAL RANKED CANDIDATES (after two-stage matching):")
    print("=" * 70)
    for rank, r in enumerate(results, start=1):
        print(f"{rank}. cross_encoder_score={r['cross_encoder_score']:.4f}  "
              f"bi_encoder_similarity={r['bi_encoder_similarity']:.4f}")
        print(f"   candidate_id: {r['candidate_id']}")
        print(f"   profile: {r['profile_text']}")
        print()
        