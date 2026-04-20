from langchain.tools import tool
from app.services.hybrid_search import HybridSearchService
from app.services.reranker import ReRanker
from app.core.logging import logger

_hybrid_search = HybridSearchService()
_reranker = ReRanker()

# role context thread-safe রাখতে
import contextvars
_current_role: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_role", default="user"
)

def set_request_role(role: str):
    _current_role.set(role)

@tool
def document_retriever(query: str) -> str:
    """
    Retrieve relevant document chunks for a given query.
    Uses hybrid search (BM25 + dense) followed by CrossEncoder re-ranking.
    Use this tool when you need to answer questions from ingested documents.
    """
    try:
        logger.info(f"[Tool: document_retriever] Query: {query[:80]}")

        # request-এর role বের করো
        from app.core.auth import get_allowed_roles
        role = _current_role.get()
        allowed_roles = get_allowed_roles(role)
        logger.info(f"[Tool: document_retriever] Role: {role} | Allowed: {allowed_roles}")

        # role-filtered hybrid search
        candidates = _hybrid_search.search(
            query, top_k=20, allowed_roles=allowed_roles
        )

        if not candidates:
            return "No relevant documents found in the knowledge base."

        top_docs = _reranker.rerank(query, candidates)

        output_parts = []
        for i, doc in enumerate(top_docs, 1):
            output_parts.append(
                f"[Source {i}: {doc['source']}, Page {doc['page']}]\n{doc['content']}"
            )

        result = "\n\n---\n\n".join(output_parts)
        logger.info(f"[Tool: document_retriever] Returning {len(top_docs)} chunks")
        return result

    except Exception as e:
        logger.error(f"[Tool: document_retriever] Error: {e}")
        return f"Retrieval failed: {str(e)}"