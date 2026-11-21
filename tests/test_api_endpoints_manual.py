"""
End-to-end check of the Week 3 endpoints through FastAPI's TestClient.

Real ML (bi-encoder, cross-encoder, three XGBoost models + SHAP); the
database is replaced by an in-memory repository via a dependency override,
so this runs without Supabase. InMemoryRepository.search_similar_candidates
does exact cosine search, which the production HNSW index approximates.

The last check uses the REAL repository: with Supabase unreachable the API
must answer 503, not crash.

Run from hiring-bazaar-api with the venv active (train all three models first):
    python tests/test_api_endpoints_manual.py
"""

import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.repositories.repository import OPEN_APPLICATION_STAGES, RepositoryUnavailableError, get_repository

COLLEGE = str(uuid.uuid4())


class InMemoryRepository:
    def __init__(self) -> None:
        self.users: dict[str, dict[str, Any]] = {}
        self.candidates: dict[str, dict[str, Any]] = {}
        self.embeddings: dict[str, tuple[np.ndarray, str]] = {}
        self.jds: dict[str, dict[str, Any]] = {}
        self.applications: list[dict[str, Any]] = []
        self.readiness: dict[str, dict[str, Any]] = {}

    def add_candidate(self, email: str, **fields: Any) -> str:
        cid = str(uuid.uuid4())
        self.users[cid] = {"email": email, "college_id": COLLEGE}
        self.candidates[cid] = {"id": cid, "backlogs": 0, **fields}
        return cid

    # --- Repository protocol --------------------------------------------------
    def get_candidate(self, candidate_id):
        row = self.candidates.get(candidate_id)
        return None if row is None else {**row, **self.users[candidate_id]}

    def get_candidates(self, candidate_ids):
        return {cid: self.candidates[cid] for cid in candidate_ids if cid in self.candidates}

    def list_candidates_for_eligibility(self, college_id):
        return [c for cid, c in self.candidates.items()
                if college_id is None or self.users[cid]["college_id"] == college_id]

    def get_branch_cgpas(self, branch, college_id):
        return [c["cgpa"] for cid, c in self.candidates.items()
                if c.get("branch") == branch and c.get("cgpa") is not None
                and (college_id is None or self.users[cid]["college_id"] == college_id)]

    def count_open_applications(self, candidate_id):
        return sum(1 for a in self.applications
                   if a["candidate_id"] == candidate_id and a["stage"] in OPEN_APPLICATION_STAGES)

    def list_active_jds(self, college_id):
        return [j for j in self.jds.values()
                if j["status"] == "active" and (college_id is None or j["college_id"] == college_id)]

    def get_jd(self, jd_id):
        return self.jds.get(jd_id)

    def insert_jd(self, row):
        jd_id = str(uuid.uuid4())
        self.jds[jd_id] = {"id": jd_id, **row}
        return self.jds[jd_id]

    def replace_candidate_embedding(self, candidate_id, embedding, profile_text):
        vector = np.asarray(embedding, dtype=float)
        self.embeddings[candidate_id] = (vector / np.linalg.norm(vector), profile_text)

    def search_similar_candidates(self, query_embedding, k):
        q = np.asarray(query_embedding, dtype=float)
        q /= np.linalg.norm(q)
        scored = sorted(
            ({"candidate_id": cid, "similarity": float(vec @ q), "profile_text": text}
             for cid, (vec, text) in self.embeddings.items()),
            key=lambda r: r["similarity"], reverse=True,
        )
        return scored[:k]

    def upsert_readiness(self, row):
        self.readiness[row["candidate_id"]] = row


class UnavailableRepository(InMemoryRepository):
    def get_candidate(self, candidate_id):
        raise RepositoryUnavailableError("simulated outage")


def check(condition: bool, message: str) -> None:
    print(("  PASS  " if condition else "  FAIL  ") + message)
    if not condition:
        raise SystemExit(1)


if __name__ == "__main__":
    repo = InMemoryRepository()
    full = {"projects": [{"title": "p", "description": "d", "year": 2026}]}
    rahul = repo.add_candidate("rahul@x.com", name="Rahul Verma", branch="Computer Science", cgpa=7.2,
                               skills=["Python", "Machine Learning", "PyTorch", "Deep Learning", "Computer Vision"],
                               cp_rating=1650, internships=[{"company": "A", "tier": 2}], **full)
    priya = repo.add_candidate("priya@x.com", name="Priya Sharma", branch="Computer Science", cgpa=8.9,
                               skills=["Java", "Spring Boot", "MySQL", "AWS", "Microservices"], **full)
    ananya = repo.add_candidate("ananya@x.com", name="Ananya Iyer", branch="Electronics & Communication Engineering",
                                cgpa=6.8, skills=["Arduino", "C", "Embedded Systems", "Circuit Design", "Python"])
    ravi = repo.add_candidate("ravi@x.com", name="Ravi Sharma", branch="CSE", cgpa=9.2,
                              skills=["Python", "HTML", "CSS", "Excel", "C", "MS Word"],
                              projects=[{"title": "site", "description": "d", "year": 2023}])
    for cid in (rahul, priya, ravi):
        repo.applications.append({"candidate_id": cid, "stage": "shortlisted"})

    app.dependency_overrides[get_repository] = lambda: repo
    client = TestClient(app)

    print("POST /api/jd")
    r = client.post("/api/jd", json={
        "title": "Machine Learning Engineer",
        "description": "Build and deploy deep learning models for computer vision applications.",
        "required_skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch"],
        "min_cgpa": 7.0, "allowed_branches": ["CSE", "ECE"], "college_id": COLLEGE,
    })
    check(r.status_code == 201, f"201 Created (got {r.status_code})")
    jd_id = r.json()["jd_id"]
    check(len(repo.jds[jd_id]["embedding"]) == 384, "JD embedding stored, 384-dim")
    check(r.json()["preview_match_count"] == 3,
          f"preview counts 3 eligible: 6.8 CGPA excluded, 'Computer Science' == 'CSE' (got {r.json()['preview_match_count']})")

    print("\nPOST /api/embed-candidate")
    for cid in (rahul, priya, ananya, ravi):
        r = client.post("/api/embed-candidate", json={"candidate_id": cid})
        check(r.status_code == 200 and r.json()["embedding_dim"] == 384, f"embedded {repo.candidates[cid]['name']}")
    r = client.post("/api/embed-candidate", json={"candidate_id": rahul})
    check(len(repo.embeddings) == 4, "re-embedding replaces the row instead of duplicating it")
    print(f"        profile text: {r.json()['profile_text'][:110]}...")

    print("\nPOST /api/match")
    r = client.post("/api/match", json={"jd_id": jd_id})
    check(r.status_code == 200, f"200 OK (got {r.status_code})")
    body = r.json()
    for c in body["candidates"]:
        print(f"        #{c['rank']} {c['name']:<13} match {c['match_score']:5.1f}  ce {c['cross_encoder_score']:+.2f}  "
              f"bi {c['bi_encoder_similarity']:.2f}  coverage {c['skill_coverage']:.2f}  missing {c['missing_skills']}")
    names = [c["name"] for c in body["candidates"]]
    check(body["retrieved"] == 4 and body["eligible"] == 3, "4 retrieved, 3 eligible after constraints")
    check("Ananya Iyer" not in names, "6.8 CGPA candidate removed by Stage 3, not by the ML ranking")
    check(names[0] == "Rahul Verma", "ML-skilled candidate ranks first")
    r = client.post("/api/match", json={"jd_id": jd_id, "constraints": {"min_cgpa": 0, "branches": []}})
    check(r.json()["eligible"] == 4, "request constraints override the JD's (all 4 eligible)")

    print("\nGET /api/readiness/{candidate_id}")
    for cid in (ravi, rahul):
        r = client.get(f"/api/readiness/{cid}")
        check(r.status_code == 200, f"200 OK for {repo.candidates[cid]['name']}")
        body = r.json()
        rd = body["readiness"]
        stages = {s["key"]: s["probability"] for s in rd["stages"]}
        print(f"        overall {rd['overall_readiness']:.1f}/100 | shortlisting {stages['shortlisting']:.0f}% "
              f"technical {stages['technical']:.0f}% offer {stages['offer']:.0f}% | target roles: "
              f"{body['target_roles']['source']} ({body['target_roles']['count']})")
        print(f"        {rd['recommendation']}")
        row = repo.readiness[cid]
        check(set(row) == {"candidate_id", "shortlisting_score", "technical_score", "offer_score", "overall_score",
                           "shap_shortlisting", "shap_technical", "shap_offer", "top_gaps", "computed_at"},
              "stored row has exactly the readiness_scores columns")
    check(body["target_roles"]["source"] == "college_active_jds", "measured against the college's active JDs")

    print("\nErrors")
    check(client.get(f"/api/readiness/{uuid.uuid4()}").status_code == 404, "unknown candidate -> 404")
    check(client.get("/api/readiness/not-a-uuid").status_code == 422, "malformed id -> 422")
    check(client.post("/api/match", json={"jd_id": str(uuid.uuid4())}).status_code == 404, "unknown JD -> 404")
    check(client.post("/api/match", json={"jd_id": jd_id, "stage1_k": 500}).status_code == 422, "stage1_k > 100 -> 422")
    app.dependency_overrides[get_repository] = lambda: UnavailableRepository()
    check(client.get(f"/api/readiness/{ravi}").status_code == 503, "database outage -> 503")

    print("\nReal Supabase repository")
    app.dependency_overrides.clear()
    r = client.get(f"/api/readiness/{uuid.uuid4()}")
    print(f"        status {r.status_code}: {r.json().get('detail')}")
    check(r.status_code in (404, 503), "live call returns 404 (reachable) or a clean 503 (unreachable), never a 500")

    print("\nAll endpoint checks passed.")
