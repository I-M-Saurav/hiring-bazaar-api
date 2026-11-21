"""
Offline evaluation of the two-stage matching pipeline (Section 5.2)
against an external labelled dataset.

Dataset: data/neuralframe_resume_job_match.csv (Kaggle
saugataroyarghya/resume-dataset, Neuralframe AI, CC BY-NC 4.0 - offline
evaluation only; see data/README.md). 343 unique resumes, each scored
against 28 job descriptions with a 0-1 `matched_score`.

Rankers compared, per job, over all 343 candidates:
  bm25           lexical baseline (Okapi BM25, JD text as query)
  bi_encoder     Stage 1 alone: all-MiniLM-L6-v2 cosine similarity
                 (exact brute-force cosine; production uses pgvector HNSW,
                 which approximates this ranking)
  two_stage      production design: bi-encoder top-K, then the
                 cross-encoder reranks those K (ranks below K keep
                 bi-encoder order)
  cross_encoder  ms-marco-MiniLM-L-6-v2 on every pair - an upper bound
                 for the reranker, too slow to run on a full pool in
                 production

Metrics (macro-averaged over jobs):
  NDCG@K         graded relevance = matched_score; how good the top K is
  P@10           share of the top 10 with matched_score >= RELEVANT_THRESHOLD
  Spearman       rank correlation with matched_score over all candidates
                 (two_stage only reorders the top K, so it is not reported)
  Recall@K       stage-1 only: share of the K best candidates by
                 matched_score that the bi-encoder retrieves in its top K -
                 the ceiling on what reranking can surface

Differences between rankers are reported with a paired bootstrap over
jobs (95% CI of the mean difference).

Candidate text is built with the production build_candidate_profile_text
from skills + major only, because that is what the resume parser extracts
today (projects/internships extraction is not built yet).

Caveats:
  - How matched_score was produced is undocumented. Spot checks show it is
    reliable for clear mismatches but noisy at the top, so treat results
    as coarse.
  - The candidates are mostly experienced professionals across 28 mixed
    domains, not engineering students.
  - The cross-encoder truncates each (JD, candidate) pair to 512 tokens.

Run from hiring-bazaar-api with the venv active:
    python app/ml/evaluate_matching.py
"""

import ast
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_candidate_profile_text, build_jd_text
from app.services.reranking_service import get_reranking_service

DATA_PATH = Path("data/neuralframe_resume_job_match.csv")
REPORT_PATH = Path(__file__).parent / "reports" / "matching_eval.json"

STAGE1_K = 25  # matches production MatchingService default
STAGE1_K_ALTERNATIVES = (50, 100)  # evaluated to inform the choice of K
RANDOM_BASELINE_SHUFFLES = 200
RELEVANT_THRESHOLD = 0.8
BOOTSTRAP_SAMPLES = 10_000
RANDOM_SEED = 42

RESUME_KEY_COLUMNS = [
    "skills", "degree_names", "major_field_of_studies", "positions",
    "professional_company_names", "educational_institution_name",
]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_list(value: object) -> list[str]:
    """Columns hold Python-list strings like "['Python', 'SQL']"."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return [value.strip()]
    if not isinstance(parsed, list):
        return [str(parsed)]
    return [str(item).strip() for item in parsed if item not in (None, "", "N/A")]


def _clean(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def load_dataset() -> tuple[pd.DataFrame, dict[int, str], dict[str, str], pd.DataFrame]:
    """
    Returns (pairs, candidate_texts, jd_texts, candidate_info):
      pairs           one row per (candidate_id, job) with matched_score
      candidate_texts candidate_id -> text from the production builder
      jd_texts        job title -> text from the production builder
    """
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip().lstrip("﻿") for c in df.columns]
    df["job"] = df["job_position_name"].map(_clean)

    df["candidate_id"] = df.groupby(RESUME_KEY_COLUMNS, dropna=False).ngroup()

    candidate_info = df.drop_duplicates("candidate_id").set_index("candidate_id")
    candidate_texts: dict[int, str] = {}
    for cid, row in candidate_info.iterrows():
        majors = _parse_list(row["major_field_of_studies"])
        text = build_candidate_profile_text(
            name=None,
            skills=_parse_list(row["skills"]),
            branch=majors[0] if majors else None,
        )
        candidate_texts[int(cid)] = text or "No profile information."

    jd_texts: dict[str, str] = {}
    for job, row in df.drop_duplicates("job").set_index("job").iterrows():
        required = [s.strip() for s in _clean(row["skills_required"]).splitlines() if s.strip()]
        description = " ".join(
            part for part in (
                _clean(row["responsibilities.1"]),
                f"Education: {_clean(row['educationaL_requirements'])}." if _clean(row["educationaL_requirements"]) else "",
                f"Experience: {_clean(row['experiencere_requirement'])}." if _clean(row["experiencere_requirement"]) else "",
            ) if part
        )
        jd_texts[job] = build_jd_text(job, description, required)

    # A resume can appear twice for the same job if its key columns collide;
    # average the label in that case.
    pairs = df.groupby(["job", "candidate_id"], as_index=False)["matched_score"].mean()
    return pairs, candidate_texts, jd_texts, candidate_info


# ---------------------------------------------------------------------------
# Rankers
# ---------------------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9+#.]+")


def _tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if t.strip(".")]


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) over the candidate texts."""

    def __init__(self, documents: dict[int, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = {cid: Counter(_tokenize(text)) for cid, text in documents.items()}
        self.doc_len = {cid: sum(c.values()) for cid, c in self.doc_tokens.items()}
        self.avg_len = float(np.mean(list(self.doc_len.values())))
        n_docs = len(documents)
        df_counts: Counter[str] = Counter()
        for counts in self.doc_tokens.values():
            df_counts.update(counts.keys())
        self.idf = {t: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for t, n in df_counts.items()}

    def scores(self, query: str) -> dict[int, float]:
        query_terms = set(_tokenize(query))
        result: dict[int, float] = {}
        for cid, counts in self.doc_tokens.items():
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[cid] / self.avg_len)
            result[cid] = sum(
                self.idf[t] * counts[t] * (self.k1 + 1) / (counts[t] + norm)
                for t in query_terms if t in counts
            )
        return result


def two_stage_order(bi_scores: dict[int, float], ce_scores: dict[int, float], k: int) -> list[int]:
    """Bi-encoder top-k reranked by cross-encoder; the rest keep bi-encoder order."""
    by_bi = sorted(bi_scores, key=bi_scores.get, reverse=True)
    head = sorted(by_bi[:k], key=ce_scores.get, reverse=True)
    return head + by_bi[k:]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def ndcg_at_k(order: list[int], gains: dict[int, float], k: int) -> float:
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum([gains[c] for c in order[:k]] * discounts[: len(order[:k])]))
    ideal = sorted(gains.values(), reverse=True)[:k]
    idcg = float(np.sum(np.array(ideal) * discounts[: len(ideal)]))
    return dcg / idcg if idcg > 0 else 0.0


def precision_at_k(order: list[int], gains: dict[int, float], k: int) -> float:
    return float(np.mean([gains[c] >= RELEVANT_THRESHOLD for c in order[:k]]))


def recall_at_k(order: list[int], gains: dict[int, float], k: int) -> float:
    best = set(sorted(gains, key=gains.get, reverse=True)[:k])
    return len(best & set(order[:k])) / k


def paired_bootstrap(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean of (a - b) over jobs with a 95% bootstrap CI."""
    diff = a - b
    idx = rng.integers(0, len(diff), size=(BOOTSTRAP_SAMPLES, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not DATA_PATH.exists():
        sys.exit(f"Missing {DATA_PATH}. See data/README.md for where to download it.")

    pairs, candidate_texts, jd_texts, _ = load_dataset()
    candidate_ids = sorted(candidate_texts)
    jobs = sorted(jd_texts)
    print(f"Candidates: {len(candidate_ids)} | Jobs: {len(jobs)} | Labelled pairs: {len(pairs)}\n")

    t0 = time.time()
    embedder = get_embedding_service()
    cand_emb = np.array(embedder.embed_batch([candidate_texts[c] for c in candidate_ids]))
    jd_emb = np.array(embedder.embed_batch([jd_texts[j] for j in jobs]))
    cand_emb /= np.linalg.norm(cand_emb, axis=1, keepdims=True)
    jd_emb /= np.linalg.norm(jd_emb, axis=1, keepdims=True)
    cosine = jd_emb @ cand_emb.T  # (jobs, candidates)
    print(f"Bi-encoder: embedded {len(candidate_ids) + len(jobs)} texts in {time.time() - t0:.1f}s")

    t0 = time.time()
    cross_encoder = get_reranking_service()._get_model()
    ce_matrix = np.zeros_like(cosine)
    for j_idx, job in enumerate(jobs):
        ce_matrix[j_idx] = cross_encoder.predict(
            [(jd_texts[job], candidate_texts[c]) for c in candidate_ids], batch_size=64
        )
    print(f"Cross-encoder: scored {ce_matrix.size} pairs in {time.time() - t0:.1f}s\n")

    bm25 = BM25(candidate_texts)

    per_job: list[dict] = []
    for j_idx, job in enumerate(jobs):
        job_pairs = pairs[pairs["job"] == job]
        gains = dict(zip(job_pairs["candidate_id"].astype(int), job_pairs["matched_score"]))
        ids = [c for c in candidate_ids if c in gains]
        col = {c: i for i, c in enumerate(candidate_ids)}

        scores = {
            "bm25": bm25.scores(jd_texts[job]),
            "bi_encoder": {c: float(cosine[j_idx, col[c]]) for c in ids},
            "cross_encoder": {c: float(ce_matrix[j_idx, col[c]]) for c in ids},
        }
        orders = {name: sorted(ids, key=s.get, reverse=True) for name, s in scores.items()}
        orders["two_stage"] = two_stage_order(scores["bi_encoder"], scores["cross_encoder"], STAGE1_K)
        for k in STAGE1_K_ALTERNATIVES:
            orders[f"two_stage_k{k}"] = two_stage_order(scores["bi_encoder"], scores["cross_encoder"], k)

        label_vector = [gains[c] for c in ids]
        row: dict = {"job": job, "n_candidates": len(ids),
                     "n_relevant": int(sum(g >= RELEVANT_THRESHOLD for g in label_vector))}

        # Random-order baseline: the floor every metric should be read against.
        shuffle_rng = np.random.default_rng(RANDOM_SEED + j_idx)
        random_orders = [list(shuffle_rng.permutation(ids)) for _ in range(RANDOM_BASELINE_SHUFFLES)]
        row[f"random_ndcg@{STAGE1_K}"] = float(np.mean([ndcg_at_k(o, gains, STAGE1_K) for o in random_orders]))
        row["random_p@10"] = float(np.mean([precision_at_k(o, gains, 10) for o in random_orders]))

        for name, order in orders.items():
            row[f"{name}_ndcg@{STAGE1_K}"] = ndcg_at_k(order, gains, STAGE1_K)
            row[f"{name}_p@10"] = precision_at_k(order, gains, 10)
            if name in scores:
                row[f"{name}_spearman"] = float(spearmanr([scores[name][c] for c in ids], label_vector).statistic)
        for k in (STAGE1_K,) + STAGE1_K_ALTERNATIVES:
            row[f"bi_encoder_recall@{k}"] = recall_at_k(orders["bi_encoder"], gains, k)
        per_job.append(row)

    results = pd.DataFrame(per_job)
    rankers = (
        ["random", "bm25", "bi_encoder", "two_stage"]
        + [f"two_stage_k{k}" for k in STAGE1_K_ALTERNATIVES]
        + ["cross_encoder"]
    )

    print("=" * 72)
    print(f"MACRO-AVERAGE OVER {len(jobs)} JOBS (mean +/- std across jobs)")
    print("=" * 72)
    print(f"{'ranker':<15}{'NDCG@' + str(STAGE1_K):>18}{'P@10':>18}{'Spearman':>18}")
    summary: dict[str, dict[str, float]] = {}
    for name in rankers:
        cells, summary[name] = [], {}
        for metric in (f"ndcg@{STAGE1_K}", "p@10", "spearman"):
            column = f"{name}_{metric}"
            if column in results:
                mean, std = results[column].mean(), results[column].std()
                summary[name][metric] = round(float(mean), 4)
                cells.append(f"{mean:.3f} +/- {std:.3f}")
            else:
                cells.append("-")
        print(f"{name:<15}" + "".join(f"{c:>18}" for c in cells))
    recall = {k: float(results[f"bi_encoder_recall@{k}"].mean()) for k in (STAGE1_K,) + STAGE1_K_ALTERNATIVES}
    print(f"\n(two_stage = production K={STAGE1_K}; two_stage_kN reranks the bi-encoder top N)")
    print("Stage 1 Recall@K (share of the K best-labelled candidates the bi-encoder keeps in its top K; "
          "random would be K/n):")
    for k, value in recall.items():
        print(f"  K={k:<4} {value:.3f}   (random {k / len(candidate_ids):.3f})")
    recall_mean = recall[STAGE1_K]
    print(f"Relevant (score >= {RELEVANT_THRESHOLD}) candidates per job: median {int(results['n_relevant'].median())}")

    rng = np.random.default_rng(RANDOM_SEED)
    comparisons = [
        ("bm25", "random"),
        ("bi_encoder", "random"),
        ("bi_encoder", "bm25"),
        ("two_stage", "bi_encoder"),
        ("two_stage_k100", "two_stage"),
        ("cross_encoder", "bi_encoder"),
    ]
    print("\n" + "=" * 72)
    print(f"PAIRED BOOTSTRAP OVER JOBS: NDCG@{STAGE1_K} difference, 95% CI")
    print("=" * 72)
    bootstrap: dict[str, dict[str, float]] = {}
    metric_col = f"ndcg@{STAGE1_K}"
    for a, b in comparisons:
        a_vals, b_vals = results[f"{a}_{metric_col}"].to_numpy(), results[f"{b}_{metric_col}"].to_numpy()
        mean, lo, hi = paired_bootstrap(a_vals, b_vals, rng)
        wins = int((a_vals > b_vals).sum())
        verdict = "significant" if lo > 0 or hi < 0 else "not significant"
        bootstrap[f"{a}_vs_{b}"] = {"mean_diff": round(mean, 4), "ci_low": round(lo, 4),
                                    "ci_high": round(hi, 4), "jobs_won": wins}
        print(f"{a} - {b:<14} {mean:+.4f}  [{lo:+.4f}, {hi:+.4f}]  wins {wins}/{len(jobs)}  ({verdict})")

    print("\n" + "=" * 72)
    print(f"PER JOB: NDCG@{STAGE1_K}")
    print("=" * 72)
    shown = ["random", "bm25", "bi_encoder", "two_stage", "cross_encoder"]
    view = results[["job", "n_relevant"] + [f"{r}_{metric_col}" for r in shown]].copy()
    view["job"] = view["job"].str.slice(0, 38)
    view.columns = ["job", "n_rel", "random", "bm25", "bi_enc", "two_stage", "cross_enc"]
    print(view.sort_values("bi_enc").round(3).to_string(index=False))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "dataset": "Kaggle saugataroyarghya/resume-dataset (Neuralframe AI, CC BY-NC 4.0)",
        "n_candidates": len(candidate_ids),
        "n_jobs": len(jobs),
        "stage1_k": STAGE1_K,
        "relevant_threshold": RELEVANT_THRESHOLD,
        "candidate_text": "production build_candidate_profile_text, skills + major only",
        "macro_average": summary,
        "bi_encoder_recall_at_k": {str(k): round(v, 4) for k, v in recall.items()},
        f"paired_bootstrap_ndcg@{STAGE1_K}": bootstrap,
        "per_job": results.round(4).to_dict(orient="records"),
    }, indent=2))
    print(f"\nReport saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()
