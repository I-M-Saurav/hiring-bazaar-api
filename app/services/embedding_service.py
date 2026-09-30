"""
Bi-encoder embedding service.

Uses all-MiniLM-L6-v2 (sentence-transformers) to convert candidate
profiles and job descriptions into 384-dimensional dense vectors for
semantic similarity search via pgvector HNSW (Section 5.2 of blueprint).

Why this model specifically: it's small (~80MB), runs fast on CPU with
no GPU required, and produces 384-dim embeddings — a good balance of
speed and semantic quality for this scale of matching (thousands, not
millions, of candidates). This is Stage 1 of the two-stage retrieval
pipeline: fast, high-recall retrieval. Precision comes later from the
cross-encoder reranking stage (Stage 2).
"""

from functools import lru_cache


class EmbeddingService:
    """
    Wraps the sentence-transformers bi-encoder model.
    Lazy-loads the model on first use (loading it eagerly at import time
    would slow down API startup and affect every route, not just the
    ones that need embeddings).
    """

    MODEL_NAME = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384

    def __init__(self):
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.MODEL_NAME)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """
        Converts a single piece of text into a 384-dim embedding vector.
        Returns a plain Python list (not numpy array) so it's directly
        JSON-serializable and compatible with pgvector's expected input
        format when inserted via the Supabase client.
        """
        model = self._get_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Batch-embeds multiple texts at once. Significantly faster than
        calling embed_text() in a loop, since the model processes them
        together rather than one at a time — important once we embed
        an entire candidate pool (Section 11, Week 2 Day 1-2).
        """
        model = self._get_model()
        embeddings = model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()


@lru_cache
def get_embedding_service() -> EmbeddingService:
    """Singleton accessor — the model loads once per process, not per request."""
    return EmbeddingService()