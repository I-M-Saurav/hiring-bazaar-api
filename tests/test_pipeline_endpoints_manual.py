"""
End-to-end check of the candidate feed, shortlist, stage, and TPO endpoints:
  GET   /api/candidate/matched-jds
  POST  /api/jd/{jd_id}/shortlist
  PATCH /api/application/{id}/stage
  GET   /api/tpo/batch-analytics
  GET   /api/tpo/pipeline

Same setup as tests/test_api_endpoints_manual.py: real ML models, real
ES256-signed tokens, in-memory repository (extended here with the
applications/analytics methods).

Run from hiring-bazaar-api with the venv active (train all three models first):
    python tests/test_pipeline_endpoints_manual.py
"""

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from app.core.auth import get_token_verifier
from app.main import app
from app.repositories.repository import get_repository
from app.services.pipeline import transition_error
from tests.test_api_endpoints_manual import (
    COLLEGE,
    OTHER_COLLEGE,
    InMemoryRepository,
    StaticKeyVerifier,
    check,
    token_for,
)


class PipelineRepository(InMemoryRepository):
    def __init__(self) -> None:
        super().__init__()
        self.companies: dict[str, str] = {}

    def list_college_candidates(self, college_id):
        return [{**c, "updated_at": c.get("updated_at")} for cid, c in self.candidates.items()
                if self.users[cid]["college_id"] == college_id]

    def list_readiness(self, candidate_ids):
        return [row for cid, row in self.readiness.items() if cid in candidate_ids]

    def get_jds(self, jd_ids):
        return {j: self.jds[j] for j in jd_ids if j in self.jds}

    def company_names_for_recruiters(self, recruiter_ids):
        return {r: self.companies.get(self.users[r].get("company_id")) for r in recruiter_ids if r in self.users}

    def list_applications(self, candidate_ids=None, jd_id=None):
        return [a for a in self.applications
                if (candidate_ids is None or a["candidate_id"] in candidate_ids) and (jd_id is None or a["jd_id"] == jd_id)]

    def get_application(self, application_id):
        return next((a for a in self.applications if a.get("id") == application_id), None)

    def insert_applications(self, rows):
        stored = [{"id": str(uuid.uuid4()), "offer_lpa": None, "interview_feedback": None, **r} for r in rows]
        self.applications.extend(stored)
        return stored

    def update_application(self, application_id, fields):
        row = self.get_application(application_id)
        row.update(fields)
        return row

    def update_candidate(self, candidate_id, fields):
        self.candidates[candidate_id].update(fields)


def readiness_row(cid: str, overall: float, shortlisting: float, technical: float, gaps: list[str]) -> dict:
    return {"candidate_id": cid, "overall_score": overall, "shortlisting_score": shortlisting,
            "technical_score": technical, "offer_score": 50.0,
            "top_gaps": [{"feature": g, "label": g.replace("_", " ").title()} for g in gaps]}


if __name__ == "__main__":
    print("Stage transition rules")
    check(transition_error("shortlisted", "interview_scheduled") is None, "forward skip allowed (no OA round)")
    check(transition_error("interview_done", "oa_sent") is not None, "backwards blocked")
    check(transition_error("interview_done", "accepted") is not None, "accepted only after offer_made")
    check(transition_error("offer_made", "rejected") is None, "rejected from any open stage")
    check(transition_error("rejected", "offer_made") is not None, "final stages locked")

    repo = PipelineRepository()
    now = datetime.now(timezone.utc)
    rahul = repo.add_candidate("rahul@x.com", name="Rahul Verma", branch="CSE", cgpa=7.2,
                               skills=["Python", "Machine Learning", "PyTorch", "Deep Learning"],
                               updated_at=now.isoformat())
    ravi = repo.add_candidate("ravi@x.com", name="Ravi Sharma", branch="CSE", cgpa=9.2,
                              skills=["Python", "HTML", "CSS"], updated_at=now.isoformat())
    ananya = repo.add_candidate("ananya@x.com", name="Ananya Iyer", branch="ECE", cgpa=6.8,
                                skills=["C", "Python"], updated_at=(now - timedelta(days=40)).isoformat())
    meena = repo.add_candidate("meena@x.com", name="Meena Rao", branch="Mechanical", cgpa=8.0,
                               skills=["Excel"], updated_at=now.isoformat())
    outsider = repo.add_candidate("out@y.com", college_id=OTHER_COLLEGE, name="Other College",
                                  branch="CSE", cgpa=9.0, skills=["Python"])
    repo.readiness[rahul] = readiness_row(rahul, 82, 85, 80, [])
    repo.readiness[ravi] = readiness_row(ravi, 30, 95, 12, ["skill_depth_score", "cp_rating_normalized"])
    repo.readiness[ananya] = readiness_row(ananya, 45, 50, 45, ["skill_depth_score"])

    tpo = repo.add_user("tpo@college.edu", "tpo", COLLEGE)
    other_tpo = repo.add_user("tpo@other.edu", "tpo", OTHER_COLLEGE)
    unlinked_tpo = repo.add_user("tpo@none.edu", "tpo", None)
    recruiter = repo.add_user("hr@acme.com", "recruiter")
    repo.users[recruiter]["company_id"] = "acme"
    repo.companies["acme"] = "Acme Corp"
    other_recruiter = repo.add_user("hr@globex.com", "recruiter")

    def add_jd(**fields) -> str:
        row = repo.insert_jd({"status": "active", "college_id": COLLEGE, "recruiter_id": recruiter,
                              "min_cgpa": 0.0, "allowed_branches": [], "max_backlogs": 0,
                              "package_lpa": None, "location": None, "description": "", **fields})
        return row["id"]

    ml_jd = add_jd(title="ML Engineer", description="Build deep learning models.",
                   required_skills=["Python", "Machine Learning", "PyTorch"], min_cgpa=7.0,
                   allowed_branches=["CSE", "ECE"], package_lpa=18, location="Bengaluru")
    web_jd = add_jd(title="Web Developer", description="Build web apps.", required_skills=["HTML", "CSS", "React"],
                    package_lpa=8, location="Pune", college_id=None)
    other_jd = add_jd(title="Other College Role", required_skills=["Python"], college_id=OTHER_COLLEGE)
    closed_jd = add_jd(title="Closed Role", required_skills=["Python"], status="closed")

    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_token_verifier] = lambda: StaticKeyVerifier()
    client = TestClient(app)

    print("\nGET /api/candidate/matched-jds")
    check(client.get("/api/candidate/matched-jds", headers=token_for(tpo)).status_code == 403, "TPO -> 403")
    r = client.get("/api/candidate/matched-jds", headers=token_for(rahul))
    check(r.status_code == 200, f"candidate -> 200 (got {r.status_code})")
    feed = {j["title"]: j for j in r.json()["jds"]}
    for j in r.json()["jds"]:
        print(f"        {j['title']:<14} match {j['match_score']:5.1f}  coverage {j['skill_coverage']:.2f}  "
              f"eligible {j['eligible']}  missing {j['missing_skills']}")
    check(set(feed) == {"ML Engineer", "Web Developer"}, "own college + open JDs only (no other college, no closed)")
    check(r.json()["jds"][0]["title"] == "ML Engineer", "most relevant JD first for an ML candidate")
    r = client.get("/api/candidate/matched-jds", headers=token_for(ananya))
    ml_for_ananya = next(j for j in r.json()["jds"] if j["title"] == "ML Engineer")
    check(not ml_for_ananya["eligible"] and "below the 7 cutoff" in ml_for_ananya["ineligible_reasons"][0],
          f"ineligible JD explains why: {ml_for_ananya['ineligible_reasons']}")
    r = client.get("/api/candidate/matched-jds?eligible_only=true", headers=token_for(ananya))
    check([j["title"] for j in r.json()["jds"]] == ["Web Developer"], "eligible_only filter")
    r = client.get("/api/candidate/matched-jds?location=pune&min_package_lpa=5", headers=token_for(rahul))
    check([j["title"] for j in r.json()["jds"]] == ["Web Developer"], "location + package filters")

    print("\nPOST /api/jd/{jd_id}/shortlist")
    body = {"candidates": [{"candidate_id": rahul, "match_score": 96.7}, {"candidate_id": ravi}]}
    check(client.post(f"/api/jd/{ml_jd}/shortlist", json=body, headers=token_for(rahul)).status_code == 403, "candidate -> 403")
    check(client.post(f"/api/jd/{ml_jd}/shortlist", json=body, headers=token_for(other_recruiter)).status_code == 403,
          "another recruiter -> 403")
    r = client.post(f"/api/jd/{ml_jd}/shortlist", json={"candidates": [{"candidate_id": ananya}, {"candidate_id": outsider}]},
                    headers=token_for(recruiter))
    problems = r.json()["detail"]["candidates"] if r.status_code == 422 else {}
    check(r.status_code == 422 and ananya in problems and outsider in problems,
          f"ineligible and other-college candidates rejected, nothing created: {problems}")
    check(not repo.applications, "all-or-nothing: no partial shortlist")
    r = client.post(f"/api/jd/{ml_jd}/shortlist", json=body, headers=token_for(recruiter))
    check(r.status_code == 201 and len(r.json()["created"]) == 2, "recruiter shortlists 2 eligible candidates")
    r = client.post(f"/api/jd/{ml_jd}/shortlist", json=body, headers=token_for(tpo))
    check(r.status_code == 201 and not r.json()["created"] and len(r.json()["already_shortlisted"]) == 2,
          "TPO repeat: duplicates skipped, reported")
    check(client.post(f"/api/jd/{closed_jd}/shortlist", json=body, headers=token_for(recruiter)).status_code == 409,
          "closed JD -> 409")
    stored = {a["candidate_id"]: a for a in repo.applications}
    check(stored[rahul]["match_score"] == 96.7 and stored[rahul]["shortlisted_by"] == recruiter,
          "application keeps match score and who shortlisted")

    print("\nPATCH /api/application/{id}/stage")
    app_id = stored[rahul]["id"]
    patch = lambda body, who: client.patch(f"/api/application/{app_id}/stage", json=body, headers=token_for(who))  # noqa: E731
    check(patch({"stage": "oa_sent"}, other_recruiter).status_code == 403, "another recruiter -> 403")
    check(patch({"stage": "oa_sent"}, other_tpo).status_code == 403, "TPO of another college -> 403")
    check(patch({"stage": "oa_sent"}, rahul).status_code == 403, "candidate -> 403")
    check(patch({"stage": "promoted"}, recruiter).status_code == 422, "unknown stage -> 422")
    r = patch({"stage": "interview_scheduled", "feedback": {"slot": "Mon 10:00"}}, recruiter)
    check(r.status_code == 200 and r.json()["stage"] == "interview_scheduled", "recruiter skips OA -> interview_scheduled")
    check(patch({"stage": "oa_sent"}, recruiter).status_code == 409, "backwards -> 409")
    check(patch({"stage": "interview_done", "offer_lpa": 20}, recruiter).status_code == 422, "offer_lpa before offer -> 422")
    r = patch({"stage": "interview_done", "feedback": {"rating": 4, "notes": "strong ML"}}, tpo)
    check(r.status_code == 200, "TPO of the candidate's college updates")
    check(len(r.json()["interview_feedback"]) == 2 and r.json()["interview_feedback"][1]["role"] == "tpo",
          "feedback appended with author role and time")
    r = patch({"stage": "offer_made", "offer_lpa": 18}, recruiter)
    check(r.status_code == 200 and r.json()["offer_lpa"] == 18, "offer recorded with package")
    check(patch({"stage": "accepted"}, recruiter).status_code == 200, "accepted after offer")
    check(patch({"stage": "rejected"}, recruiter).status_code == 409, "accepted is final -> 409")

    print("\nGET /api/tpo/batch-analytics")
    check(client.get("/api/tpo/batch-analytics", headers=token_for(recruiter)).status_code == 403, "recruiter -> 403")
    check(client.get("/api/tpo/batch-analytics", headers=token_for(unlinked_tpo)).status_code == 403,
          "TPO without a college -> 403")
    r = client.get("/api/tpo/batch-analytics", headers=token_for(tpo))
    check(r.status_code == 200, f"TPO -> 200 (got {r.status_code})")
    a = r.json()
    print(f"        distribution {a['readiness_distribution']}  mean {a['mean_overall']}")
    print(f"        pipeline {a['pipeline']['by_stage']}")
    print(f"        common gaps {[(g['label'], g['candidates']) for g in a['common_gaps']]}")
    print(f"        flags {[(f['name'], f['flag']) for f in a['flags']]}")
    check(a["total_candidates"] == 4, "only this college's 4 candidates")
    check(a["readiness_distribution"] == {"ready": 1, "needs_prep": 1, "behind": 1, "not_assessed": 1},
          "buckets: >70 ready, 40-70 needs prep, <40 behind, never assessed")
    flags = {(f["name"], f["flag"]) for f in a["flags"]}
    check(("Ravi Sharma", "technical_bottleneck") in flags, "CGPA-trap student flagged at the technical round")
    check(("Ananya Iyer", "stale_profile") in flags, "profile untouched for 40 days flagged")
    check(("Meena Rao", "not_assessed") in flags, "never-assessed student flagged")
    check(a["common_gaps"][0]["feature"] == "skill_depth_score" and a["common_gaps"][0]["candidates"] == 2,
          "most common batch gap ranked first")
    check(a["pipeline"]["by_stage"]["accepted"] == 1 and a["pipeline"]["offer_acceptance_rate"] == 1.0,
          "pipeline counts and conversion")

    print("\nGET /api/tpo/pipeline")
    r = client.get("/api/tpo/pipeline", headers=token_for(tpo))
    check(r.status_code == 200 and len(r.json()["entries"]) == 2, "TPO sees both applications")
    entry = next(e for e in r.json()["entries"] if e["candidate_name"] == "Rahul Verma")
    check(entry["company"] == "Acme Corp" and entry["jd_title"] == "ML Engineer", "entries carry company and JD")
    r = client.get("/api/tpo/pipeline?stage=shortlisted", headers=token_for(tpo))
    check([e["candidate_name"] for e in r.json()["entries"]] == ["Ravi Sharma"], "stage filter")
    check(client.get("/api/tpo/pipeline", headers=token_for(other_tpo)).json()["entries"] == [],
          "another college's TPO sees none of them")

    print("\nAll pipeline, feed and TPO checks passed.")
