"""Loads and splits every file in a folder into LangChain Documents.

Code files (per LanguageParser's supported extensions) are split by function/class
boundary via LangChain's tree-sitter-backed LanguageParser. Everything else falls
back to a plain recursive character split.

Directory/extension exclusion is done via a pruned os.walk rather than
GenericLoader.from_filesystem's `exclude=` glob patterns: those patterns are matched
with pathlib.Path.match, which only gained real recursive "**" support in Python
3.13 — on 3.11/3.12 (what this project pins to, see plan section 3) patterns like
"**/node_modules/**" silently fail to match, letting excluded directories through.
"""

import os
from pathlib import Path
from typing import Iterator, List

from langchain_community.document_loaders.blob_loaders import Blob
from langchain_community.document_loaders.parsers.language.language_parser import (
    LANGUAGE_EXTENSIONS,
    LanguageParser,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

CODE_SUFFIXES = {f".{ext}" for ext in LANGUAGE_EXTENSIONS}


def _iter_files(folder: Path) -> Iterator[Path]:
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in config.SKIP_DIRS]
        for name in files:
            path = Path(root) / name
            if path.suffix.lower() in config.SKIP_EXTENSIONS:
                continue
            yield path


def load_documents(folder: str) -> List[Document]:
    """Load and split every (non-excluded) file under `folder` into Documents."""
    folder_path = Path(folder).resolve()
    if not folder_path.is_dir():
        raise NotADirectoryError(f"{folder_path} is not a directory")

    parser = LanguageParser(parser_threshold=config.PARSER_THRESHOLD)
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )

    documents: List[Document] = []
    for path in _iter_files(folder_path):
        if path.suffix.lower() in CODE_SUFFIXES:
            documents.extend(parser.lazy_parse(Blob.from_path(path)))
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if not text.strip():
            continue

        documents.extend(
            fallback_splitter.create_documents(
                [text], metadatas=[{"source": str(path)}]
            )
        )

    return documents
