import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.supabase_client import get_supabase_client
from app.services.matching_service import MatchingService
from app.services.constraint_filter import MatchConstraints, apply_constraints

if __name__ == "__main__":
    matcher = MatchingService()
    client = get_supabase_client()

    ranked = matcher.match_candidates_to_jd(
        jd_title="Machine Learning Engineer",
        jd_description=(
            "We are looking for a machine learning engineer to build and "
            "deploy deep learning models for computer vision applications."
        ),
        required_skills=["Python", "Machine Learning", "Deep Learning", "PyTorch"],
    )

    print(f"Before constraints: {len(ranked)} candidates\n")

    # Fetch full candidate profiles (cgpa, branch, backlogs) for filtering
    candidate_ids = [c["candidate_id"] for c in ranked]
    profiles_response = (
        client.table("candidates")
        .select("id, cgpa, branch, backlogs")
        .in_("id", candidate_ids)
        .execute()
    )
    candidate_profiles = {row["id"]: row for row in profiles_response.data}

    # Apply a CGPA cutoff of 7.0 — should eliminate Ananya (6.8) and Rahul (7.2 passes)
    constraints = MatchConstraints(min_cgpa=7.0)
    filtered = apply_constraints(ranked, candidate_profiles, constraints)

    print(f"After constraints (min_cgpa=7.0): {len(filtered)} candidates\n")
    print("=" * 60)
    for rank, r in enumerate(filtered, start=1):
        profile = candidate_profiles[r["candidate_id"]]
        print(f"{rank}. cross_encoder_score={r['cross_encoder_score']:.4f}  "
              f"cgpa={profile['cgpa']}")
        print(f"   {r['profile_text']}")
        print()