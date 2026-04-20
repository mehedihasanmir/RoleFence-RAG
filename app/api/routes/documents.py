import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, Form
from app.core.auth import get_allowed_roles, get_current_user
from app.models.schemas import IngestResponse, IngestStatus, DocumentListResponse
from app.utils.pdf_loader import load_document
from app.services.chunker import DocumentChunker
from app.repository.vector_store import VectorStoreRepository
from app.core.logging import logger

router = APIRouter(prefix="/api/documents", tags=["Documents"])

_chunker = DocumentChunker()
_vector_store = VectorStoreRepository()

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
ALLOWED_DOCUMENT_ROLES = {"admin", "manager"}
ALLOWED_ROLE_VALUES = {"admin", "manager", "user"}


@router.post("/upload", response_model=IngestResponse)
async def upload_document(
    file: UploadFile = File(...),
    role_required: str = Form("user"),
    current_user = Depends(get_current_user),
):
    """
    Upload a PDF or TXT document to the knowledge base.
    """
    if current_user.role not in ALLOWED_DOCUMENT_ROLES:
        raise HTTPException(status_code=403, detail="Insufficient role")
    if role_required not in ALLOWED_ROLE_VALUES:
        raise HTTPException(status_code=400, detail="Invalid role_required")

    # Manager can only set manager/user; admin can set any
    if role_required not in get_allowed_roles(current_user.role):
        raise HTTPException(status_code=403, detail="Cannot set role_required")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        pages = load_document(tmp_path)

        # Override source name with original filename
        for p in pages:
            p["source"] = file.filename

        chunks = _chunker.chunk(pages)
        for chunk in chunks:
            chunk["role_required"] = role_required
        count = _vector_store.add_chunks(chunks)

        logger.info(f"[POST /upload] {file.filename} → {count} chunks")

        return IngestResponse(
            status=IngestStatus.SUCCESS,
            filename=file.filename,
            chunks_created=count,
            message=f"Successfully ingested {count} chunks from {file.filename}",
        )

    except Exception as e:
        logger.error(f"[POST /upload] Failed: {e}")
        return IngestResponse(
            status=IngestStatus.FAILED,
            filename=file.filename,
            chunks_created=0,
            message=str(e),
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.get("/list", response_model=DocumentListResponse)
async def list_documents(current_user = Depends(get_current_user)):
    """
    List all ingested document sources.
    """
    if current_user.role not in ALLOWED_DOCUMENT_ROLES:
        raise HTTPException(status_code=403, detail="Insufficient role")
    sources = _vector_store.list_sources()
    return DocumentListResponse(documents=sources, total=len(sources))
