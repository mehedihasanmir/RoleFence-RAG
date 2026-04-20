from pathlib import Path
from pypdf import PdfReader
from app.core.logging import logger


def load_pdf(file_path: str) -> list[dict]:
    """
    Load a PDF and return list of {content, source, page}.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    reader = PdfReader(file_path)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({
                "content": text.strip(),
                "source": path.name,
                "page": i + 1,
            })

    logger.info(f"Loaded {len(pages)} pages from {path.name}")
    return pages


def load_text(file_path: str) -> list[dict]:
    """
    Load a plain text file.
    """
    path = Path(file_path)
    content = path.read_text(encoding="utf-8")
    return [{"content": content, "source": path.name, "page": 1}]


def load_document(file_path: str) -> list[dict]:
    """
    Auto-detect file type and load.
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext in [".txt", ".md"]:
        return load_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")
