"""Configuration constants for the ingestion pipeline (see plan section 4)."""

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_URL = f"http://{QDRANT_HOST}:{QDRANT_PORT}"
COLLECTION_NAME = "codebase"

EMBEDDING_MODEL = "voyage-code-3"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

# Minimum lines a file needs before LanguageParser splits by function/class.
PARSER_THRESHOLD = 0

SKIP_DIRS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    "dist",
    "build",
    ".idea",
    ".vscode",
}

SKIP_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".zip",
    ".exe",
    ".so",
    ".dll",
    ".pyc",
}

# Sample codebase this pipeline is being built and tested against.
DEFAULT_TARGET_FOLDER = "../time-viewer"
