"""
Checks PUT /api/candidate/profile: a candidate saves their reviewed profile,
derived columns are computed, the profile is re-embedded and readiness is
recomputed in the same call.

Run from hiring-bazaar-api with the venv active (train all three models first):
    python tests/test_profile_endpoint_manual.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from app.core.auth import get_token_verifier
from app.main import app
from app.repositories.repository import get_repository
from tests.test_api_endpoints_manual import COLLEGE, StaticKeyVerifier, check, token_for
from tests.test_pipeline_endpoints_manual import PipelineRepository

if __name__ == "__main__":
    repo = PipelineRepository()
    repo.add_candidate("p@x.com", name="Peer", branch="CSE", cgpa=8.0)
    me = repo.add_candidate("me@x.com", name="Me", branch="CSE", cgpa=7.0)
    tpo = repo.add_user("t@x.com", "tpo", COLLEGE)
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_token_verifier] = lambda: StaticKeyVerifier()
    client = TestClient(app)

    body = {
        "name": "Saurav Kumar", "branch": "CSE", "cgpa": 8.5, "backlogs": 0,
        "cp_rating": 1655, "cp_platform": "codeforces",
        "skills": ["Python", "Go", "React", "Python", "System Design"],
        "projects": [{"title": "Raft KV store", "description": "Distributed KV store in Go with Raft",
                      "year": 2026, "tech_stack": ["Go"]}],
        "internships": [{"company": "Hiring Bazaar", "role": "SDE Intern", "tier": 2, "year": 2026, "duration_months": 2}],
    }

    print("PUT /api/candidate/profile")
    check(client.put("/api/candidate/profile", json=body).status_code == 401, "no token -> 401")
    check(client.put("/api/candidate/profile", json=body, headers=token_for(tpo)).status_code == 403, "TPO -> 403")
    check(client.put("/api/candidate/profile", json={**body, "cgpa": 11}, headers=token_for(me)).status_code == 422,
          "CGPA above 10 -> 422")
    r = client.put("/api/candidate/profile", json=body, headers=token_for(me))
    check(r.status_code == 200, f"candidate saves own profile (got {r.status_code})")
    data, stored = r.json(), repo.candidates[me]
    check(stored["skills"] == ["Python", "Go", "React", "System Design"], "skills de-duplicated, order kept")
    check(data["cgpa_percentile_in_branch"] == 1.0, "percentile counts the new CGPA once; the old 7.0 is replaced")
    check(data["resume_completeness"] == 1.0, "completeness from the saved sections")
    check(me in repo.embeddings and "Raft KV store" in repo.embeddings[me][1], "profile re-embedded with its project")
    check(me in repo.readiness, "readiness recomputed and stored")
    print(f"        overall {data['readiness']['readiness']['overall_readiness']:.1f}: "
          f"{data['readiness']['readiness']['recommendation']}")
    print("\nAll profile checks passed.")
