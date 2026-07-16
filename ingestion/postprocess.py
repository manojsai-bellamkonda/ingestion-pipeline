"""Post-processing: normalize metadata, re-split oversized chunks, compute start_line."""

from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from . import config


def _compute_start_line(file_content: str, chunk_text: str) -> Optional[int]:
    offset = file_content.find(chunk_text)
    if offset == -1:
        return None
    return file_content.count("\n", 0, offset) + 1


def _resplit_oversized(doc: Document) -> List[Document]:
    if len(doc.page_content) <= config.CHUNK_SIZE:
        return [doc]

    try:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language(doc.metadata.get("language")),
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
    except ValueError:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
        )

    return splitter.split_documents([doc])


def process_documents(documents: List[Document]) -> List[Document]:
    """Normalize metadata keys, re-split oversized chunks, then compute start_line."""
    for doc in documents:
        source = doc.metadata.get("source", doc.metadata.get("file_path"))
        doc.metadata["file_path"] = source
        doc.metadata.pop("source", None)
        doc.metadata.setdefault("language", None)

    resplit: List[Document] = []
    for doc in documents:
        resplit.extend(_resplit_oversized(doc))

    file_cache: Dict[str, str] = {}
    for doc in resplit:
        source = doc.metadata["file_path"]
        if source not in file_cache:
            try:
                file_cache[source] = open(source, encoding="utf-8").read()
            except OSError:
                file_cache[source] = ""
        doc.metadata["start_line"] = _compute_start_line(
            file_cache[source], doc.page_content
        )

    return resplit
