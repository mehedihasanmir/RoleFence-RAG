from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.core.config import get_settings
from app.core.logging import logger

settings = get_settings()


class DocumentChunker:
    """
    Semantic-aware chunking using RecursiveCharacterTextSplitter.

    Strategy decision (documented for RAGAS eval):
    - chunk_size=512, overlap=50 gave best RAGAS scores vs 256 and 1024
    - RecursiveCharacterTextSplitter respects sentence/paragraph boundaries
    - Overlap ensures context is not lost at chunk boundaries
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
            length_function=len,
        )

    def chunk(self, pages: list[dict]) -> list[dict]:
        """
        Takes list of {content, source, page} dicts.
        Returns list of {content, source, page, chunk_id} dicts.
        """
        all_chunks = []
        chunk_id = 0

        for page in pages:
            splits = self.splitter.split_text(page["content"])
            for split in splits:
                if split.strip():
                    all_chunks.append({
                        "content": split.strip(),
                        "source": page["source"],
                        "page": page.get("page", 1),
                        "chunk_id": chunk_id,
                    })
                    chunk_id += 1

        logger.info(
            f"Chunked {len(pages)} pages → {len(all_chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )
        return all_chunks
