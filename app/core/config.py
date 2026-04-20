from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Auth
    auth_secret_key: str
    auth_issuer: str = "rag-agent"
    auth_audience: str = "rag-agent-users"
    auth_token_ttl_hours: int = 8

    # Database
    database_url: str

    # LLM
    openai_api_key: str
    openai_model: str = "gpt-4o-mini"

    # LangSmith
    langchain_tracing_v2: bool = True
    langchain_api_key: str = ""
    langchain_project: str = "rag-agent-production"

    # Vector Store
    chroma_persist_dir: str = "./chroma_db"
    collection_name: str = "rag_documents"

    # Embedding
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    retrieval_top_k: int = 20
    rerank_top_n: int = 5

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    debug: bool = False

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()
