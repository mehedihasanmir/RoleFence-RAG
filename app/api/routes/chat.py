from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from app.models.schemas import ChatRequest, ChatResponse
from app.services.rag_pipeline import RAGPipeline
from app.core.logging import logger
from app.core.auth import create_token, get_current_user, verify_password
from app.core.database import get_db
from app.repository.user_repository import get_user_by_username
from app.tools.document_retriever import set_request_role

router = APIRouter(prefix="/api", tags=["Chat"])
_pipeline = RAGPipeline()


# Login endpoint — নতুন
from fastapi import Body


@router.post("/login")
async def login(
    username: str = Body(...),
    password: str = Body(...),
    db: Session = Depends(get_db),
):
    user = get_user_by_username(db, username)
    if not user or not verify_password(password, user.password_hash) or not user.is_active:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = create_token(user_id=user.id, username=user.username, role=user.role)
    return {"token": token, "role": user.role}


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    current_user = Depends(get_current_user),  # JWT verify
):
    try:
        user_role = current_user.role
        logger.info(f"[POST /api/chat] role='{user_role}' query='{request.query[:60]}'")

        # document_retriever tool-এ role set করো
        set_request_role(user_role)

        response = _pipeline.query(
            query=request.query,
            session_id=request.session_id,
        )
        return response

    except Exception as e:
        logger.error(f"[POST /api/chat] Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))