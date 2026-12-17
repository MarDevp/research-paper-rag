"""Split page text into overlapping chunks that keep exact page metadata."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.schemas import Chunk, Page

MIN_CHUNK_CHARS = 50
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Split every page into chunks of at most ``chunk_size`` characters.

    Chunking is done per page, so each chunk keeps the exact page number.
    ``chunk_index`` restarts at 0 on every page and counts only kept chunks.
    Chunks shorter than ``MIN_CHUNK_CHARS`` characters are dropped.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
    )

    chunks: list[Chunk] = []
    for page in pages:
        index = 0
        for text in splitter.split_text(page.text):
            text = text.strip()
            if len(text) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_id}_p{page.page}_c{index}",
                    doc_id=page.doc_id,
                    title=page.title,
                    page=page.page,
                    chunk_index=index,
                    text=text,
                )
            )
            index += 1
    return chunks
