from sentence_transformers import CrossEncoder
from app.core.config import get_settings
from app.core.logging import logger
from functools import lru_cache

settings = get_settings()

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    logger.info(f"Loading re-ranker: {RERANK_MODEL}")
    model = CrossEncoder(RERANK_MODEL)
    logger.info("Re-ranker loaded.")
    return model


class ReRanker:
    """
    CrossEncoder re-ranker.

    Why re-rank?
    - Retrieval gives top-20 candidates fast (approximate)
    - Re-ranker precisely scores query-document relevance for top-20
    - Only best top-N go to LLM → less noise, better answers
    """

    def __init__(self):
        self.model = get_reranker()
        self.top_n = settings.rerank_top_n

    def rerank(self, query: str, docs: list[dict], top_n: int = None) -> list[dict]:
        if not docs:
            return []

        top_n = top_n or self.top_n
        pairs = [(query, doc["content"]) for doc in docs]

        try:
            scores = self.model.predict(pairs)
        except Exception as e:
            logger.error(f"Re-ranking failed: {e}. Returning original order.")
            return docs[:top_n]

        for doc, score in zip(docs, scores):
            doc["rerank_score"] = float(score)

        reranked = sorted(docs, key=lambda x: x["rerank_score"], reverse=True)

        logger.info(
            f"Re-ranked {len(docs)} docs → top {top_n} selected. "
            f"Top score: {reranked[0]['rerank_score']:.4f}"
        )

        return reranked[:top_n]
