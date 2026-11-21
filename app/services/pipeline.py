"""
Application pipeline rules (blueprint Sections 3.2, 3.3 and 7).

Stages, in order (applications.stage CHECK constraint):
  shortlisted -> oa_sent -> oa_cleared -> interview_scheduled
  -> interview_done -> offer_made -> accepted
plus rejected, reachable from any open stage.

Rules:
  - Forward moves only; skipping is allowed (a company without an online
    assessment goes shortlisted -> interview_scheduled).
  - accepted and rejected are final.
  - accepted only from offer_made.
"""

STAGE_ORDER: tuple[str, ...] = (
    "shortlisted", "oa_sent", "oa_cleared", "interview_scheduled", "interview_done", "offer_made", "accepted",
)
ALL_STAGES: tuple[str, ...] = STAGE_ORDER + ("rejected",)
FINAL_STAGES = frozenset({"accepted", "rejected"})


def transition_error(current: str, new: str) -> str | None:
    """None if current -> new is allowed, else the reason it is not."""
    if new not in ALL_STAGES:
        return f"Unknown stage '{new}'."
    if current in FINAL_STAGES:
        return f"The application is already {current}; final stages cannot change."
    if new == current:
        return f"The application is already at {current}."
    if new == "rejected":
        return None
    if new == "accepted" and current != "offer_made":
        return "An application can be accepted only after an offer is made."
    if STAGE_ORDER.index(new) < STAGE_ORDER.index(current):
        return f"Stages only move forward ({current} -> {new} goes back)."
    return None
