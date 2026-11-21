"""
Stage 2 of the two-stage matching pipeline (Section 5.2): cross-encoder
reranking.

Unlike the bi-encoder (which embeds JD and candidate independently, then
compares vectors), the cross-encoder concatenates [JD text] + [candidate
text] and feeds them through the model TOGETHER, with full attention
across both. This lets it catch fine-grained interactions the bi-encoder
misses — e.g. "Next.js implies React familiarity", "ML implies Python" —
because the model can directly attend from tokens in the JD to tokens in
the candidate profile.

This is slower than the bi-encoder (can't be precomputed/cached per
candidate, must run fresh for every JD-candidate pair) so it only runs
on the small Stage 1 shortlist (~25 candidates), not the full pool.
"""

from functools import lru_cache


class RerankingService:
    MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self):
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.MODEL_NAME)
        return self._model

    def rerank(
        self,
        jd_text: str,
        candidates: list[tuple[str, str]],
    ) -> list[tuple[str, float]]:
        """
        Reranks candidates by relevance to the JD.

        Args:
            jd_text: the job description text
            candidates: list of (candidate_id, profile_text) tuples —
                        typically the Stage 1 shortlist from MatchingService

        Returns:
            list of (candidate_id, cross_encoder_score) tuples,
            sorted descending by score (most relevant first)
        """
        if not candidates:
            return []

        model = self._get_model()

        # Cross-encoder expects pairs: [(query, doc), (query, doc), ...]
        pairs = [(jd_text, profile_text) for _, profile_text in candidates]
        scores = model.predict(pairs)

        candidate_ids = [cid for cid, _ in candidates]
        scored = list(zip(candidate_ids, scores))

        # Sort descending — higher cross-encoder score = more relevant
        scored.sort(key=lambda x: x[1], reverse=True)

        return [(cid, float(score)) for cid, score in scored]


    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Raw cross-encoder logits for (query, document) pairs, in input order."""
        if not pairs:
            return []
        return [float(s) for s in self._get_model().predict(pairs)]


@lru_cache
def get_reranking_service() -> RerankingService:
    return RerankingService()