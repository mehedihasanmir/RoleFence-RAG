import os
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.core.config import get_settings
from app.core.database import init_db
from app.core.logging import setup_logger, logger
from app.models.schemas import HealthResponse

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    os.makedirs("logs", exist_ok=True)
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    setup_logger(debug=settings.debug)
    init_db()
    logger.info("🚀 RAG Agent starting up...")
    logger.info(f"Model: {settings.openai_model} | Collection: {settings.collection_name}")
    yield
    # Shutdown
    logger.info("🛑 RAG Agent shutting down.")


app = FastAPI(
    title="Agentic RAG Pipeline",
    description="Production-grade RAG with LangGraph, Hybrid Search, Re-ranking & RAGAS Evaluation",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS ─────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────

app.include_router(chat_router)
app.include_router(documents_router)


# ─── Health ───────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(
        status="ok",
        vector_store="chroma",
        llm=settings.openai_model,
    )


@app.get("/", tags=["Root"])
async def root():
    return {
        "name": "Agentic RAG Pipeline",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
