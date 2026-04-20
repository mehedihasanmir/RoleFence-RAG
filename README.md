# Role-Based RAG Agent API

![python](https://img.shields.io/badge/python-3.11-blue)
![fastapi](https://img.shields.io/badge/fastapi-0.111.0-009688)
![postgres](https://img.shields.io/badge/postgres-16-blue)
![rag](https://img.shields.io/badge/RAG-hybrid_search-informational)
![auth](https://img.shields.io/badge/auth-JWT-informational)

Production-ready, role-aware RAG API with secure document upload, hybrid retrieval, and JWT-based access control.

## Features
- Role-based access control for document retrieval and upload
- JWT auth with issuer and audience validation
- Hybrid BM25 + dense retrieval with CrossEncoder re-ranking
- Chunked ingestion with role_required metadata
- FastAPI endpoints for chat, upload, and document listing

## Architecture
User Query -> FastAPI -> LangGraph Agent -> Tools -> Hybrid Search -> Re-ranker -> LLM -> Structured Response

## Project Structure
```
rag-agent/
|-- app/
|   |-- api/
|   |   |-- routes/
|   |   |   |-- chat.py          # Chat endpoints
|   |   |   |-- documents.py     # Document upload endpoints
|   |-- core/
|   |   |-- config.py            # Settings and env vars
|   |   |-- logging.py           # Logger setup
|   |   |-- database.py          # SQLAlchemy engine/session
|   |-- models/
|   |   |-- schemas.py           # Pydantic models
|   |   |-- user.py              # User model
|   |-- repository/
|   |   |-- vector_store.py      # Chroma operations
|   |   |-- user_repository.py   # User queries
|   |-- services/
|   |   |-- chunker.py
|   |   |-- embedder.py
|   |   |-- hybrid_search.py
|   |   |-- reranker.py
|   |   |-- rag_pipeline.py
|   |-- tools/
|   |   |-- document_retriever.py
|   |   |-- web_search.py
|   |   |-- structured_output.py
|   |-- utils/
|   |   |-- pdf_loader.py
|   |-- agent.py
|-- docker/
|   |-- Dockerfile
|-- scripts/
|   |-- ingest.py                # CLI ingest with role
|   |-- create_user.py           # Create DB user
|-- docker-compose.yml
|-- main.py
|-- requirements.txt
|-- .env
```

## Quick Start (Docker)
```bash
cp .env.example .env
# Set DATABASE_URL, AUTH_SECRET_KEY, OPENAI_API_KEY
docker compose up --build
```

Create a user:
```bash
docker compose exec rag-agent python scripts/create_user.py \
    --username alice --password pass123 --role admin
```

## Quick Start (Local)
```bash
pip install -r requirements.txt
# Set DATABASE_URL to localhost in .env
python scripts/create_user.py --username alice --password pass123 --role admin
uvicorn main:app --reload
```

Open Swagger UI:
```
http://127.0.0.1:8000/docs
```

## Authentication
Login to get a token:
```bash
curl -X POST http://127.0.0.1:8000/api/login \
    -H "Content-Type: application/json" \
    -d '{"username":"alice","password":"pass123"}'
```

Use the token:
```
Authorization: Bearer <token>
```

## Role Model
- admin: admin, manager, user access
- manager: manager, user access
- user: user access only

## Document Upload (Role Required)
Only admin and manager can upload. Upload supports role_required.

```bash
curl -X POST http://127.0.0.1:8000/api/documents/upload \
    -H "Authorization: Bearer <token>" \
    -F "file=@/path/to/mehedi_data.pdf" \
    -F "role_required=manager"
```

## Chat
```bash
curl -X POST http://127.0.0.1:8000/api/chat \
    -H "Authorization: Bearer <token>" \
    -H "Content-Type: application/json" \
    -d '{"query":"hi","session_id":"test-1","top_k":5}'
```

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| POST | /api/login | Get JWT token |
| POST | /api/chat | Query the RAG pipeline |
| POST | /api/documents/upload | Upload documents (admin/manager) |
| GET | /api/documents/list | List documents (admin/manager) |
| GET | /health | Health check |

## Configuration
Key environment variables:
- AUTH_SECRET_KEY
- AUTH_ISSUER
- AUTH_AUDIENCE
- AUTH_TOKEN_TTL_HOURS
- DATABASE_URL
- OPENAI_API_KEY
- CHROMA_PERSIST_DIR
- COLLECTION_NAME

## Scripts
- scripts/create_user.py: create a DB user
- scripts/ingest.py: ingest local files with role_required
