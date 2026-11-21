"""
End-to-end check of the API through FastAPI's TestClient, including auth.

Real ML (bi-encoder, cross-encoder, three XGBoost models + SHAP); the
database is replaced by an in-memory repository via a dependency override,
so this runs without Supabase. InMemoryRepository.search_similar_candidates
does exact cosine search, which the production HNSW index approximates.

Auth: every request carries a real ES256-signed JWT. The test generates its
own key pair and overrides get_token_verifier to trust that public key, so
signature, expiry, audience and issuer checks all run for real.

Run from hiring-bazaar-api with the venv active (train all three models first):
    python tests/test_api_endpoints_manual.py
"""

import sys
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent))

import jwt
import numpy as np
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi.testclient import TestClient

from app.core.auth import TokenVerifier, get_token_verifier
from app.main import app
from app.repositories.repository import OPEN_APPLICATION_STAGES, RepositoryUnavailableError, get_repository

COLLEGE = str(uuid.uuid4())
OTHER_COLLEGE = str(uuid.uuid4())
ISSUER = "https://test-project.supabase.co/auth/v1"
SIGNING_KEY = ec.generate_private_key(ec.SECP256R1())
WRONG_KEY = ec.generate_private_key(ec.SECP256R1())


class StaticKeyVerifier(TokenVerifier):
    """TokenVerifier that trusts the test key instead of fetching JWKS."""

    def __init__(self) -> None:
        self.issuer = ISSUER

    def signing_key(self, token: str):
        return SIGNING_KEY.public_key()


def token_for(user_id: str, *, key=SIGNING_KEY, expires_in: int = 3600, audience: str = "authenticated") -> dict:
    now = int(time.time())
    claims = {"sub": user_id, "aud": audience, "iss": ISSUER, "iat": now, "exp": now + expires_in,
              "role": "authenticated"}
    return {"Authorization": f"Bearer {jwt.encode(claims, key, algorithm='ES256')}"}


class InMemoryRepository:
    def __init__(self) -> None:
        self.users: dict[str, dict[str, Any]] = {}
        self.candidates: dict[str, dict[str, Any]] = {}
        self.embeddings: dict[str, tuple[np.ndarray, str]] = {}
        self.jds: dict[str, dict[str, Any]] = {}
        self.applications: list[dict[str, Any]] = []
        self.readiness: dict[str, dict[str, Any]] = {}

    def add_user(self, email: str, role: str, college_id: str | None = None) -> str:
        uid = str(uuid.uuid4())
        self.users[uid] = {"id": uid, "email": email, "role": role, "college_id": college_id, "company_id": None}
        return uid

    def add_candidate(self, email: str, college_id: str = COLLEGE, **fields: Any) -> str:
        cid = self.add_user(email, "candidate", college_id)
        self.candidates[cid] = {"id": cid, "backlogs": 0, **fields}
        return cid

    # --- Repository protocol --------------------------------------------------
    def get_user(self, user_id):
        return self.users.get(user_id)

    def get_candidate(self, candidate_id):
        row = self.candidates.get(candidate_id)
        if row is None:
            return None
        user = self.users[candidate_id]
        return {**row, "email": user["email"], "college_id": user["college_id"]}

    def get_candidates(self, candidate_ids):
        return {cid: {**self.candidates[cid], "college_id": self.users[cid]["college_id"]}
                for cid in candidate_ids if cid in self.candidates}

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
    def __init__(self, users: dict) -> None:
        super().__init__()
        self.users = users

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
    outsider = repo.add_candidate("out@y.com", college_id=OTHER_COLLEGE, name="Other College ML",
                                  branch="CSE", cgpa=9.0, skills=["Python", "Machine Learning", "PyTorch", "Deep Learning"])
    for cid in (rahul, priya, ravi):
        repo.applications.append({"candidate_id": cid, "stage": "shortlisted"})
    tpo = repo.add_user("tpo@college.edu", "tpo", COLLEGE)
    other_tpo = repo.add_user("tpo@other.edu", "tpo", OTHER_COLLEGE)
    recruiter = repo.add_user("hr@acme.com", "recruiter")
    other_recruiter = repo.add_user("hr@globex.com", "recruiter")

    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_token_verifier] = lambda: StaticKeyVerifier()
    client = TestClient(app)

    print("Authentication")
    check(client.get(f"/api/readiness/{ravi}").status_code == 401, "no token -> 401")
    check(client.get(f"/api/readiness/{ravi}", headers=token_for(ravi, key=WRONG_KEY)).status_code == 401,
          "token signed by another key -> 401")
    check(client.get(f"/api/readiness/{ravi}", headers=token_for(ravi, expires_in=-10)).status_code == 401,
          "expired token -> 401")
    check(client.get(f"/api/readiness/{ravi}", headers=token_for(ravi, audience="anon")).status_code == 401,
          "wrong audience -> 401")
    check(client.get(f"/api/readiness/{ravi}", headers=token_for(str(uuid.uuid4()))).status_code == 403,
          "valid token but no platform account -> 403")

    print("\nPOST /api/jd")
    jd_body = {
        "title": "Machine Learning Engineer",
        "description": "Build and deploy deep learning models for computer vision applications.",
        "required_skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch"],
        "min_cgpa": 7.0, "allowed_branches": ["CSE", "ECE"], "college_id": COLLEGE,
    }
    check(client.post("/api/jd", json=jd_body, headers=token_for(ravi)).status_code == 403, "candidate -> 403")
    check(client.post("/api/jd", json=jd_body, headers=token_for(tpo)).status_code == 403, "TPO -> 403")
    r = client.post("/api/jd", json={**jd_body, "recruiter_id": other_recruiter}, headers=token_for(recruiter))
    check(r.status_code == 201, f"recruiter -> 201 (got {r.status_code})")
    jd_id = r.json()["jd_id"]
    check(repo.jds[jd_id]["recruiter_id"] == recruiter, "JD owned by the caller; recruiter_id in the body ignored")
    check(len(repo.jds[jd_id]["embedding"]) == 384, "JD embedding stored, 384-dim")
    check(r.json()["preview_match_count"] == 3, f"preview: 3 eligible in the college (got {r.json()['preview_match_count']})")

    print("\nPOST /api/embed-candidate")
    for cid in (rahul, priya, ananya, ravi, outsider):
        r = client.post("/api/embed-candidate", json={"candidate_id": cid},
                        headers=token_for(other_tpo if cid == outsider else tpo))
        check(r.status_code == 200, f"TPO of their college embeds {repo.candidates[cid]['name']}")
    check(client.post("/api/embed-candidate", json={"candidate_id": ravi}, headers=token_for(ravi)).status_code == 200,
          "candidate embeds themselves")
    check(client.post("/api/embed-candidate", json={"candidate_id": rahul}, headers=token_for(ravi)).status_code == 403,
          "candidate cannot embed someone else")
    check(len(repo.embeddings) == 5, "re-embedding replaces rows instead of duplicating them")

    print("\nPOST /api/match")
    check(client.post("/api/match", json={"jd_id": jd_id}, headers=token_for(ravi)).status_code == 403, "candidate -> 403")
    check(client.post("/api/match", json={"jd_id": jd_id}, headers=token_for(other_recruiter)).status_code == 403,
          "another recruiter -> 403")
    check(client.post("/api/match", json={"jd_id": jd_id}, headers=token_for(other_tpo)).status_code == 403,
          "TPO of another college -> 403")
    r = client.post("/api/match", json={"jd_id": jd_id}, headers=token_for(recruiter))
    check(r.status_code == 200, f"JD's recruiter -> 200 (got {r.status_code})")
    body = r.json()
    for c in body["candidates"]:
        print(f"        #{c['rank']} {c['name']:<16} match {c['match_score']:5.1f}  ce {c['cross_encoder_score']:+.2f}  "
              f"coverage {c['skill_coverage']:.2f}")
    names = [c["name"] for c in body["candidates"]]
    check(body["retrieved"] == 5, "Stage 1 retrieved all 5 embedded candidates")
    check("Other College ML" not in names, "other college's candidate excluded from this college's JD")
    check("Ananya Iyer" not in names, "6.8 CGPA removed by the hard constraint, not by the ML ranking")
    check(names[0] == "Rahul Verma", "ML-skilled candidate ranks first")
    check(client.post("/api/match", json={"jd_id": jd_id}, headers=token_for(tpo)).status_code == 200,
          "TPO of the JD's college -> 200")

    print("\nGET /api/readiness/{candidate_id}")
    r = client.get(f"/api/readiness/{ravi}", headers=token_for(ravi))
    check(r.status_code == 200, "candidate reads their own readiness")
    rd = r.json()["readiness"]
    print(f"        overall {rd['overall_readiness']:.1f}/100 | {rd['recommendation']}")
    check(client.get(f"/api/readiness/{rahul}", headers=token_for(ravi)).status_code == 403,
          "candidate cannot read another candidate -> 403")
    check(client.get(f"/api/readiness/{rahul}", headers=token_for(tpo)).status_code == 200, "TPO reads own college")
    check(client.get(f"/api/readiness/{outsider}", headers=token_for(tpo)).status_code == 403,
          "TPO cannot read another college -> 403")
    check(client.get(f"/api/readiness/{rahul}", headers=token_for(recruiter)).status_code == 403, "recruiter -> 403")
    row = repo.readiness[rahul]
    check(set(row) == {"candidate_id", "shortlisting_score", "technical_score", "offer_score", "overall_score",
                       "shap_shortlisting", "shap_technical", "shap_offer", "top_gaps", "computed_at"},
          "stored row has exactly the readiness_scores columns")

    print("\nPOST /api/parse-resume")
    pdf = Path("tests/sample_resumes/23116088_Placement_sde_2026-09-20_15_42_13.pdf")
    files = {"file": ("r.pdf", pdf.read_bytes(), "application/pdf")}
    check(client.post("/api/parse-resume", files=files, headers=token_for(recruiter)).status_code == 403, "recruiter -> 403")
    r = client.post("/api/parse-resume", files=files, headers=token_for(ravi))
    check(r.status_code == 200 and r.json()["name"] == "Saurav Kumar", "candidate parses a resume")

    print("\nErrors")
    check(client.get(f"/api/readiness/{uuid.uuid4()}", headers=token_for(tpo)).status_code == 404, "unknown candidate -> 404")
    check(client.get("/api/readiness/not-a-uuid", headers=token_for(tpo)).status_code == 422, "malformed id -> 422")
    check(client.post("/api/match", json={"jd_id": str(uuid.uuid4())}, headers=token_for(tpo)).status_code == 404,
          "unknown JD -> 404")
    app.dependency_overrides[get_repository] = lambda: UnavailableRepository(repo.users)
    check(client.get(f"/api/readiness/{ravi}", headers=token_for(ravi)).status_code == 503, "database outage -> 503")

    print("\nAll endpoint and auth checks passed.")
