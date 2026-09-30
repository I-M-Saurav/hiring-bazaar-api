import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.matching_service import MatchingService

if __name__ == "__main__":
    matcher = MatchingService()

    # A JD clearly aligned with Rahul's ML skillset — we expect him to
    # rank highest, followed by Saurav (has XGBoost), then the others.
    results = matcher.retrieve_top_k_candidates(
        jd_title="Machine Learning Engineer",
        jd_description=(
            "We are looking for a machine learning engineer to build and "
            "deploy deep learning models for computer vision applications."
        ),
        required_skills=["Python", "Machine Learning", "Deep Learning", "PyTorch"],
        k=10,
    )

    print("=" * 60)
    print("TOP MATCHED CANDIDATES (by cosine similarity):")
    print("=" * 60)
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. similarity={result.similarity:.4f}")
        print(f"   candidate_id: {result.candidate_id}")
        print(f"   profile: {result.profile_text}")
        print()