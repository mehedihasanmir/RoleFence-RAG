from rank_bm25 import BM25Okapi
from app.repository.vector_store import VectorStoreRepository
from app.core.logging import logger


class HybridSearchService:
    """
    Combines BM25 (keyword) + Dense (semantic) retrieval.

    Why hybrid?
    - BM25 handles exact keyword matches well (names, codes, numbers)
    - Dense handles semantic meaning (synonyms, paraphrasing)
    - Together they cover weaknesses of each other
    """

    def __init__(self, alpha: float = 0.5):
        """
        alpha: weight for dense score (1-alpha = weight for BM25)
        0.5 = equal weight, tune based on your domain
        """
        self.vector_store = VectorStoreRepository()
        self.alpha = alpha
    
    def search(self, query: str, top_k: int = 20,
           allowed_roles: list[str] = None) -> list[dict]:
    # dense search-এ role pass করো
        dense_results = self.vector_store.dense_search(
        query, top_k=top_k, allowed_roles=allowed_roles
    )

        # Step 2: BM25 search on the dense results corpus
        # (BM25 over retrieved set — efficient and effective)
        corpus = [doc["content"] for doc in dense_results]
        tokenized_corpus = [doc.lower().split() for doc in corpus]
        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = query.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)

        # Normalize BM25 scores to [0, 1]
        max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1
        bm25_scores_normalized = [s / max_bm25 for s in bm25_scores]

        # Step 3: Combine scores
        for i, doc in enumerate(dense_results):
            dense_score = doc["score"]  # already [0, 1] cosine similarity
            bm25_score = bm25_scores_normalized[i]
            doc["hybrid_score"] = (self.alpha * dense_score) + ((1 - self.alpha) * bm25_score)
            doc["bm25_score"] = bm25_score
            doc["dense_score"] = dense_score

        # Step 4: Sort by hybrid score
        hybrid_results = sorted(dense_results, key=lambda x: x["hybrid_score"], reverse=True)

        logger.info(
            f"Hybrid search: query='{query[:50]}...', "
            f"returned {len(hybrid_results)} results"
        )

        return hybrid_results[:top_k]
