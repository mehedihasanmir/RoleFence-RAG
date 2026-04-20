from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# ─── Chat ────────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: Optional[str] = Field(None, description="Session ID for conversation history")
    top_k: Optional[int] = Field(5, ge=1, le=20)
    role: Optional[str] = Field("user", description="User role for access control")


class SourceDocument(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    session_id: str
    retrieval_method: str = "hybrid_bm25_dense"
    reranked: bool = True


# ─── Documents ───────────────────────────────────────────────────────────────

class IngestStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"
    PARTIAL = "partial"


class IngestResponse(BaseModel):
    status: IngestStatus
    filename: str
    chunks_created: int
    message: str


class DocumentListResponse(BaseModel):
    documents: list[str]
    total: int


# ─── Health ──────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    vector_store: str
    llm: str
