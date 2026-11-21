"""
Runs the Week 3 endpoints against the LIVE Supabase project (real pgvector
HNSW index, real match_candidates() RPC, real tables).

Uses the candidates already in the database (seeded by
tests/test_seed_candidates.py). It creates one JD titled "[TEST] ...",
and always deletes it at the end. readiness_scores rows are then
recomputed so the stored rows reflect the database without the test JD.

Auth: this test is about database I/O, so it acts as specific users by
overriding get_current_user (a recruiter for /jd and /match, each candidate
for their own embedding and readiness). Token verification and the role
rules are covered by tests/test_api_endpoints_manual.py. The "recruiter" is
an existing users row (job_descriptions.recruiter_id references users), used
only for the lifetime of the test JD.

Run from hiring-bazaar-api with the venv active:
    python tests/test_api_live_manual.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from app.core.auth import AuthUser, get_current_user
from app.core.supabase_client import get_supabase_client
from app.main import app


def act_as(user_id: str, role: str) -> None:
    app.dependency_overrides[get_current_user] = lambda: AuthUser(
        id=user_id, email=None, role=role, college_id=None, company_id=None
    )


def check(condition: bool, message: str) -> None:
    print(("  PASS  " if condition else "  FAIL  ") + message)
    if not condition:
        raise SystemExit(1)


if __name__ == "__main__":
    db = get_supabase_client()
    client = TestClient(app)
    candidates = {row["name"]: row["id"] for row in db.table("candidates").select("id, name").execute().data}
    print(f"Candidates in the database: {', '.join(candidates)}\n")
    check(len(candidates) > 0, "database has candidates to work with")

    recruiter_id = next(iter(candidates.values()))
    jd_id: str | None = None
    try:
        print("POST /api/jd")
        act_as(recruiter_id, "recruiter")
        r = client.post("/api/jd", json={
            "title": "[TEST] Machine Learning Engineer",
            "description": "Build and deploy deep learning models for computer vision applications.",
            "required_skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch"],
            "min_cgpa": 7.0,
        })
        check(r.status_code == 201, f"201 Created (got {r.status_code}: {r.text[:200]})")
        jd_id = r.json()["jd_id"]
        print(f"        jd_id {jd_id}, preview_match_count {r.json()['preview_match_count']}")

        print("\nPOST /api/embed-candidate")
        for name, cid in candidates.items():
            act_as(cid, "candidate")
            r = client.post("/api/embed-candidate", json={"candidate_id": cid})
            check(r.status_code == 200 and r.json()["embedding_dim"] == 384, f"embedded {name}")
        rows = db.table("candidate_embeddings").select("candidate_id").execute().data
        check(len(rows) == len(candidates), f"one embedding row per candidate ({len(rows)})")

        print("\nPOST /api/match  (live HNSW retrieval)")
        act_as(recruiter_id, "recruiter")
        r = client.post("/api/match", json={"jd_id": jd_id})
        check(r.status_code == 200, f"200 OK (got {r.status_code}: {r.text[:200]})")
        body = r.json()
        for c in body["candidates"]:
            print(f"        #{c['rank']} {c['name']:<13} cgpa {c['cgpa']:<6} match {c['match_score']:5.1f}  "
                  f"ce {c['cross_encoder_score']:+.2f}  bi {c['bi_encoder_similarity']:.2f}  "
                  f"coverage {c['skill_coverage']:.2f}")
        print(f"        retrieved {body['retrieved']}, eligible {body['eligible']} (min CGPA 7.0)")
        check(all(c["cgpa"] >= 7.0 for c in body["candidates"]), "every returned candidate meets the CGPA cutoff")

        print("\nGET /api/readiness/{id}  (with the test JD active)")
        cid = next(iter(candidates.values()))
        act_as(cid, "candidate")
        r = client.get(f"/api/readiness/{cid}")
        check(r.status_code == 200, f"200 OK (got {r.status_code}: {r.text[:200]})")
        print(f"        target roles: {r.json()['target_roles']}")
    finally:
        if jd_id:
            db.table("job_descriptions").delete().eq("id", jd_id).execute()
            print(f"\nDeleted test JD {jd_id}")

    print("\nGET /api/readiness/{id}  (final rows, no test JD)")
    for name, cid in candidates.items():
        act_as(cid, "candidate")
        r = client.get(f"/api/readiness/{cid}")
        check(r.status_code == 200, f"200 OK for {name}")
        rd = r.json()["readiness"]
        stages = {s["key"]: s["probability"] for s in rd["stages"]}
        print(f"        overall {rd['overall_readiness']:5.1f} | shortlisting {stages['shortlisting']:4.0f}% "
              f"technical {stages['technical']:4.0f}% offer {stages['offer']:4.0f}% | {r.json()['target_roles']['source']}")
    stored = db.table("readiness_scores").select("candidate_id, overall_score, top_gaps").execute().data
    check(len(stored) == len(candidates), f"readiness_scores has one row per candidate ({len(stored)})")
    check(not db.table("job_descriptions").select("id").like("title", "[TEST]%").execute().data,
          "no [TEST] JDs left behind")
    print("\nAll live checks passed.")
