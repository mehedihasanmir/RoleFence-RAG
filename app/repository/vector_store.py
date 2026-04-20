import chromadb
from chromadb.config import Settings as ChromaSettings
from app.core.config import get_settings
from app.core.logging import logger
from app.services.embedder import Embedder
from functools import lru_cache

settings = get_settings()


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    logger.info(f"ChromaDB client initialized at {settings.chroma_persist_dir}")
    return client


class VectorStoreRepository:
    def __init__(self):
        self.client = get_chroma_client()
        self.embedder = Embedder()
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        Add chunks to ChromaDB.
        Returns number of chunks added.
        """
        if not chunks:
            return 0

        texts = [c["content"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        ids = [f"chunk_{c['chunk_id']}" for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "page": c["page"],
                "role_required": c.get("role_required", "user"),
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"Upserted {len(chunks)} chunks into ChromaDB")
        return len(chunks)

    def dense_search(self, query: str, top_k: int = 20,
                    allowed_roles: list[str] = None) -> list[dict]:
        """
        Dense vector similarity search with optional role-based filtering.
        """
        query_embedding = self.embedder.embed_query(query)

        # where clause তৈরি করো
        where_filter = None
        if allowed_roles:
            where_filter = {"role_required": {"$in": allowed_roles}}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count() or 1),
            include=["documents", "metadatas", "distances"],
            # role filter — None হলে সব দেখাবে (backward compatible)
            where=where_filter if where_filter else None,
        )

        docs = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            docs.append({
                "content": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", 1),
                "score": 1 - dist,
            })

        return docs

    def add_chunks(self, chunks: list[dict]) -> int:
        """
        পরিবর্তন: metadata-তে role_required যোগ করো
        """
        if not chunks:
            return 0

        texts = [c["content"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        ids = [f"chunk_{c['chunk_id']}" for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "page": c["page"],
                # নতুন — role_required field
                "role_required": c.get("role_required", "user"),
            }
            for c in chunks
        ]

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        logger.info(f"Upserted {len(chunks)} chunks into ChromaDB")
        return len(chunks)

    def list_sources(self) -> list[str]:
        results = self.collection.get(include=["metadatas"])
        sources = list({m["source"] for m in results["metadatas"]})
        return sources

    def count(self) -> int:
        return self.collection.count()
