"""
TPO batch analytics (blueprint Section 3.2), computed from stored rows.

A pure function of the college's candidates, their readiness_scores rows
and their applications, so it can be tested without a database.

  readiness distribution  overall_score buckets the blueprint uses:
                          ready > 70, needs prep 40-70, behind < 40,
                          plus candidates never assessed
  by branch               candidate count and mean scores per branch
  pipeline                applications per stage, and conversion rates
                          (shortlisted -> interview -> offer -> accepted)
  common gaps             how often each feature is among a candidate's
                          top_gaps: the workshop planning signal
  flags                   who needs a TPO's attention:
                            not_assessed          no readiness row
                            stale_profile         profile untouched for
                                                  STALE_PROFILE_DAYS+
                            technical_bottleneck  shortlisting >= 70 but
                                                  technical < 40 (the CGPA
                                                  trap the blueprint targets)
"""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from statistics import mean
from typing import Any

from app.services.feature_engineering import normalize_branch
from app.services.pipeline import ALL_STAGES

READY_THRESHOLD = 70.0
BEHIND_THRESHOLD = 40.0
STALE_PROFILE_DAYS = 21
TECH_BOTTLENECK_SHORTLISTING = 70.0
TECH_BOTTLENECK_TECHNICAL = 40.0

_REACHED_INTERVIEW = {"interview_scheduled", "interview_done", "offer_made", "accepted"}
_REACHED_OFFER = {"offer_made", "accepted"}


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def compute_batch_analytics(
    candidates: list[dict[str, Any]],
    readiness_rows: list[dict[str, Any]],
    applications: list[dict[str, Any]],
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    readiness = {row["candidate_id"]: row for row in readiness_rows}
    names = {c["id"]: c.get("name") for c in candidates}

    buckets = {"ready": 0, "needs_prep": 0, "behind": 0, "not_assessed": 0}
    by_branch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gap_counts: Counter[str] = Counter()
    gap_labels: dict[str, str] = {}
    flags: list[dict[str, Any]] = []

    for candidate in candidates:
        cid = candidate["id"]
        row = readiness.get(cid)
        branch = normalize_branch(candidate.get("branch")) or "unknown"
        by_branch[branch].append(row or {})

        if row is None or row.get("overall_score") is None:
            buckets["not_assessed"] += 1
            flags.append({"candidate_id": cid, "name": names[cid], "flag": "not_assessed",
                          "detail": "No readiness score yet"})
        else:
            overall = float(row["overall_score"])
            if overall > READY_THRESHOLD:
                buckets["ready"] += 1
            elif overall >= BEHIND_THRESHOLD:
                buckets["needs_prep"] += 1
            else:
                buckets["behind"] += 1
            for gap in row.get("top_gaps") or []:
                feature = gap.get("feature")
                if feature:
                    gap_counts[feature] += 1
                    gap_labels[feature] = gap.get("label", feature)
            shortlisting, technical = row.get("shortlisting_score"), row.get("technical_score")
            if (shortlisting is not None and technical is not None
                    and shortlisting >= TECH_BOTTLENECK_SHORTLISTING and technical < TECH_BOTTLENECK_TECHNICAL):
                flags.append({"candidate_id": cid, "name": names[cid], "flag": "technical_bottleneck",
                              "detail": f"Shortlisting {shortlisting:.0f} but technical {technical:.0f}"})

        updated = _parse_time(candidate.get("updated_at"))
        if updated and now - updated > timedelta(days=STALE_PROFILE_DAYS):
            flags.append({"candidate_id": cid, "name": names[cid], "flag": "stale_profile",
                          "detail": f"Profile not updated for {(now - updated).days} days"})

    def mean_of(rows: list[dict[str, Any]], key: str) -> float | None:
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(mean(values), 2) if values else None

    branch_stats = [
        {
            "branch": branch,
            "candidates": len(rows),
            "assessed": sum(1 for r in rows if r.get("overall_score") is not None),
            "mean_overall": mean_of(rows, "overall_score"),
            "mean_shortlisting": mean_of(rows, "shortlisting_score"),
            "mean_technical": mean_of(rows, "technical_score"),
            "mean_offer": mean_of(rows, "offer_score"),
        }
        for branch, rows in sorted(by_branch.items())
    ]

    stage_counts = Counter(a["stage"] for a in applications)
    total = len(applications)
    interviewed = sum(stage_counts[s] for s in _REACHED_INTERVIEW)
    offered = sum(stage_counts[s] for s in _REACHED_OFFER)

    assessed = [row for row in readiness_rows if row.get("overall_score") is not None]
    return {
        "total_candidates": len(candidates),
        "readiness_distribution": buckets,
        "mean_overall": round(mean(float(r["overall_score"]) for r in assessed), 2) if assessed else None,
        "by_branch": branch_stats,
        "pipeline": {
            "total_applications": total,
            "by_stage": {stage: stage_counts.get(stage, 0) for stage in ALL_STAGES},
            "shortlist_to_interview_rate": _rate(interviewed, total),
            "interview_to_offer_rate": _rate(offered, interviewed),
            "offer_acceptance_rate": _rate(stage_counts.get("accepted", 0), offered),
        },
        "common_gaps": [
            {"feature": f, "label": gap_labels[f], "candidates": n, "share": _rate(n, len(assessed))}
            for f, n in gap_counts.most_common()
        ],
        "flags": flags,
    }
