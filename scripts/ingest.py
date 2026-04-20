# scripts/ingest.py

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from app.utils.pdf_loader import load_document
from app.services.chunker import DocumentChunker
from app.repository.vector_store import VectorStoreRepository
from app.core.logging import logger, setup_logger

setup_logger(debug=True)

SUPPORTED = {".pdf", ".txt", ".md"}


def ingest_file(path: Path, chunker: DocumentChunker, store: VectorStoreRepository, role: str = "user") -> int:
    logger.info(f"Ingesting: {path.name} (role={role})")
    pages = load_document(str(path))
    for p in pages:
        p["source"] = path.name
    chunks = chunker.chunk(pages)

    # প্রতিটা chunk-এ role_required tag যোগ করো
    for chunk in chunks:
        chunk["role_required"] = role

    count = store.add_chunks(chunks)
    logger.success(f"✅ {path.name} ({role}) → {count} chunks added")
    return count


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into RAG knowledge base")
    parser.add_argument("--path", required=True, help="File or folder path to ingest")
    parser.add_argument(
        "--role",
        default="user",
        choices=["admin", "manager", "user"],
        help="Role required to access these documents (default: user)"
    )
    args = parser.parse_args()

    target = Path(args.path)
    chunker = DocumentChunker()
    store = VectorStoreRepository()

    files = []
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = [f for f in target.rglob("*") if f.suffix.lower() in SUPPORTED]
    else:
        logger.error(f"Path not found: {target}")
        sys.exit(1)

    if not files:
        logger.warning("No supported files found.")
        sys.exit(0)

    logger.info(f"Found {len(files)} file(s) to ingest | role={args.role}")

    total_chunks = 0
    for f in files:
        try:
            total_chunks += ingest_file(f, chunker, store, role=args.role)
        except Exception as e:
            logger.error(f"Failed to ingest {f.name}: {e}")

    logger.success(f"\n🎉 Done! Total chunks in store: {store.count()}")


if __name__ == "__main__":
    main()