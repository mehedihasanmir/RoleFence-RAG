from sentence_transformers import SentenceTransformer
from app.core.config import get_settings
from app.core.logging import logger
from functools import lru_cache

settings = get_settings()


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Singleton embedding model — loaded once, reused everywhere.
    """
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(settings.embedding_model)
    logger.info("Embedding model loaded.")
    return model


class Embedder:
    def __init__(self):
        self.model = get_embedding_model()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        embedding = self.model.encode([query], show_progress_bar=False)
        return embedding[0].tolist()
