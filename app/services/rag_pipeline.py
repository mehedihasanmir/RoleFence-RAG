from app.agent import run_agent
from app.models.schemas import ChatResponse, SourceDocument
from app.core.logging import logger
import uuid


class RAGPipeline:
    """
    Orchestrates the full RAG pipeline:
    Query → Agent → Hybrid Search → Re-rank → LLM → Structured Response
    """

    def query(self, query: str, session_id: str = None) -> ChatResponse:
        session_id = session_id or str(uuid.uuid4())

        logger.info(f"[RAGPipeline] Query: '{query[:80]}' | Session: {session_id}")

        result = run_agent(query)

        # Build source documents
        sources = [
            SourceDocument(
                content="Retrieved from knowledge base",
                source=src,
                score=1.0,
            )
            for src in result.get("sources", [])
        ]

        return ChatResponse(
            answer=result.get("answer", "No answer generated."),
            sources=sources,
            session_id=session_id,
            retrieval_method="hybrid_bm25_dense",
            reranked=True,
        )
