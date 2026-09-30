"""
Stage 1 of the two-stage matching pipeline (Section 5.2): bi-encoder
retrieval via pgvector HNSW approximate nearest-neighbor search.

This retrieves the top-K candidates most semantically similar to a JD,
prioritizing recall and speed. Precision refinement happens in Stage 2
(cross-encoder reranking), which operates only on this smaller shortlist.
"""

from app.core.supabase_client import get_supabase_client
from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_jd_text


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
        Stage 1 — Bi-Encoder Retrieval (Section 5.2).
        Embeds the JD, then calls the match_candidates() Postgres
        function to perform HNSW-accelerated cosine similarity search.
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