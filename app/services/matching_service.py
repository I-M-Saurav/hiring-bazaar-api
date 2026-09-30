"""
Two-stage matching pipeline (Section 5.2 of the blueprint):

  Stage 1 — Bi-Encoder Retrieval (speed + recall)
    Embeds the JD, then uses pgvector's HNSW index to retrieve the
    top-K most similar candidates via approximate nearest-neighbor
    cosine similarity search. Fast (O(log n)), scales to thousands of
    candidates, but imprecise on fine-grained interactions since JD and
    candidate are embedded independently.

  Stage 2 — Cross-Encoder Reranking (precision)
    Takes the Stage 1 shortlist and reranks it using a cross-encoder,
    which reads [JD text] + [candidate text] together with full
    attention. Catches relationships the bi-encoder misses (e.g.
    "Next.js implies React"). Only runs on ~25 candidates, so the
    slower per-pair cost is a non-issue.

Stage 3 (hard constraint filter — CGPA/branch/backlog) is applied
separately at the API layer, after this pipeline returns ranked
results — kept separate because constraints are deterministic policy
rules, not relevance signals, and mixing them into the ML ranking
would distort it (see Section 5.2 of the blueprint).
"""

from app.core.supabase_client import get_supabase_client
from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_jd_text
from app.services.reranking_service import get_reranking_service


class CandidateRetrievalResult:
    def __init__(self, candidate_id: str, similarity: float, profile_text: str):
        self.candidate_id = candidate_id
        self.similarity = similarity
        self.profile_text = profile_text

    def __repr__(self):
        return f"<CandidateRetrievalResult {self.candidate_id} similarity={self.similarity:.4f}>"


class MatchingService:
    def __init__(self):
        self._client = get_supabase_client()
        self._embedding_service = get_embedding_service()

    def retrieve_top_k_candidates(
        self,
        jd_title: str,
        jd_description: str,
        required_skills: list[str],
        k: int = 25,
    ) -> list[CandidateRetrievalResult]:
        """
        Stage 1 — Bi-Encoder Retrieval.
        Embeds the JD, then calls the match_candidates() Postgres
        function (pgvector HNSW cosine similarity search) to retrieve
        the top-K most semantically similar candidates.
        """
        jd_text = build_jd_text(jd_title, jd_description, required_skills)
        jd_embedding = self._embedding_service.embed_text(jd_text)

        response = self._client.rpc(
            "match_candidates",
            {"query_embedding": jd_embedding, "match_count": k},
        ).execute()

        return [
            CandidateRetrievalResult(
                candidate_id=row["candidate_id"],
                similarity=row["similarity"],
                profile_text=row["profile_text"],
            )
            for row in response.data
        ]

    def match_candidates_to_jd(
        self,
        jd_title: str,
        jd_description: str,
        required_skills: list[str],
        stage1_k: int = 25,
    ) -> list[dict]:
        """
        Full two-stage matching pipeline.

        Returns candidates ranked by final (cross-encoder) relevance,
        with both bi-encoder and cross-encoder scores included so the
        difference between stages is visible and explainable — this is
        useful both for debugging and for demonstrating in an interview
        exactly what each stage contributes.
        """
        # Stage 1: bi-encoder retrieval
        stage1_results = self.retrieve_top_k_candidates(
            jd_title=jd_title,
            jd_description=jd_description,
            required_skills=required_skills,
            k=stage1_k,
        )

        if not stage1_results:
            return []

        # Stage 2: cross-encoder reranking, applied only to the Stage 1 shortlist
        jd_text = build_jd_text(jd_title, jd_description, required_skills)
        reranker = get_reranking_service()

        candidate_pairs = [
            (result.candidate_id, result.profile_text) for result in stage1_results
        ]
        reranked = reranker.rerank(jd_text, candidate_pairs)

        # Lookups to merge both stages' scores into the final output
        bi_encoder_scores = {r.candidate_id: r.similarity for r in stage1_results}
        profile_texts = {r.candidate_id: r.profile_text for r in stage1_results}

        return [
            {
                "candidate_id": candidate_id,
                "cross_encoder_score": cross_score,
                "bi_encoder_similarity": bi_encoder_scores[candidate_id],
                "profile_text": profile_texts[candidate_id],
            }
            for candidate_id, cross_score in reranked
        ]