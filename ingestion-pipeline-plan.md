# Ingestion Pipeline — Implementation Plan

> Reference: this is a companion to `code-rag-architecture-plan.md`. This document is self-contained and should be enough on its own to implement the ingestion pipeline.

## 1. What we're building (crisp summary)

A command-line tool (`index`) that:
1. Takes a folder path (any codebase, any mix of languages).
2. Loads and splits every file in it using **LangChain's built-in code-aware loader** (`GenericLoader` + `LanguageParser`), which parses by actual function/class boundaries for ~20 languages out of the box — skipping noise (`.git`, `node_modules`, `venv`, `__pycache__`, `dist`, `build`, binaries) via its own exclude patterns.
3. Falls back to a generic text splitter for file types `LanguageParser` doesn't cover (config files, plain text). **This is multi-language by default** — it is not hardcoded to Python.
4. Attaches metadata to every chunk (`file_path`, `start_line`, `language`).
5. Embeds and stores every chunk in one step via LangChain's `QdrantVectorStore.from_documents(...)`, using the **Voyage AI API** (`voyage-code-3`) as the embedder — no local model install needed.
6. Runs against a **Qdrant collection in Docker**.
7. Can be re-run safely — re-running on an unchanged file should not duplicate its chunks (Phase 3).

**On "plain Python vs. LangChain":** this pipeline leans on LangChain wherever it has a genuine built-in for the job (loading, code-aware splitting, embedding+storing) — it just doesn't use **LangGraph**, because there's no branching or decision-making here, only a linear sequence: load → split → embed+store. LangGraph is used only in the query pipeline (see companion doc).

**Output of this pipeline:** a Qdrant collection (running in Docker at `localhost:6333`) that the query pipeline reads from.

## 2. Flow diagram

```mermaid
flowchart TD
    A[Start: index command with folder path] --> B["GenericLoader.from_filesystem\n(excludes .git, node_modules, venv,\n__pycache__, dist, build, binaries)"]
    B --> C{"File type covered\nby LanguageParser?\n(~20 languages incl. Python, JS/TS,\nJava, Go, Rust, C/C++, Markdown...)"}
    C -->|Yes| D[LanguageParser splits by\nfunction / class boundaries]
    C -->|No| E["Fallback: plain text loader +\nRecursiveCharacterTextSplitter"]
    D --> F{Chunk still\nbigger than chunk_size?}
    F -->|Yes| G[Secondary split with\nRecursiveCharacterTextSplitter.from_language]
    F -->|No| H[Chunk ready]
    G --> H
    E --> H
    H --> I[Post-process metadata:\nfind chunk text in original file\nto compute start_line + language]
    I --> J["QdrantVectorStore.from_documents(...)\nembeds via Voyage AI (voyage-code-3)\nAND upserts, in one call"]
    J --> K[Done: collection ready for querying]
```

## 3. What needs manual setup (do this before implementation)

| # | Task | Why | How |
|---|---|---|---|
| 1 | Python 3.11 or 3.12 (**not 3.13**) | Runtime — `tree_sitter_languages` has no published wheels for 3.13, so `pip install` fails on it with "No matching distribution found" | `python3.12 --version` to check; install via `brew install python@3.12` if missing |
| 2 | A virtual environment | Keep deps isolated | `python3.12 -m venv .venv && source .venv/bin/activate` |
| 3 | Install packages | Core deps | `pip install qdrant-client langchain langchain-community langchain-text-splitters langchain-qdrant langchain-voyageai voyageai "tree_sitter==0.21.3" "tree_sitter_languages==1.10.2" python-dotenv typer rich esprima` — `tree_sitter` must be pinned below `0.22`; newer `tree_sitter` releases changed the `Language` constructor API and `tree_sitter_languages` (unmaintained since early 2024) breaks against them |
| 4 | **Start Qdrant via Docker** | This is the vector database server | `docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant` — run once; the container keeps your data in the `qdrant_storage` Docker volume across restarts |
| 5 | Confirm Qdrant is up | Sanity check before writing code | Open `http://localhost:6333/dashboard` in a browser — you should see the Qdrant web UI |
| 6 | **Get a Voyage AI API key** | Needed for embeddings (Anthropic doesn't offer its own embedding model and recommends Voyage as its embedding partner) | Sign up at voyageai.com, create an API key, store it in a `.env` file as `VOYAGE_API_KEY=pa-...` (add `.env` to `.gitignore`) |
| 7 | A target codebase folder to index | This is the input to the pipeline | Any folder path, e.g. `./sample-project` |

**Note on the Docker container:** it needs to be running whenever you use `index` or `ask`. Start it with `docker start qdrant` if it's stopped, or check `docker ps` to confirm it's up.

**Note on `tree_sitter_languages`:** this package provides the grammars `LanguageParser` needs for most languages beyond Python (Java, Go, Rust, C/C++, etc.). JavaScript specifically needs the `esprima` package too — add `pip install esprima` if you plan to index JS-heavy code.

**Note on SSL errors calling huggingface.co (`CERTIFICATE_VERIFY_FAILED`):** `langchain_voyageai` would normally estimate token counts per chunk before batching by fetching the `voyage-code-3` tokenizer from Hugging Face Hub on first use. `ingestion/store.py` overrides this batching step to use a character-count estimate instead (see the code — no accuracy loss for our purposes, and one less network dependency), so this pipeline never makes that Hugging Face call at all. This project is run with corporate TLS-inspecting proxies (e.g. Zscaler) **turned off** — if you re-enable one and hit `CERTIFICATE_VERIFY_FAILED` elsewhere (e.g. from `voyageai`'s or `qdrant-client`'s own HTTPS calls), that's a proxy/cert-trust issue, not something this codebase works around; turn the proxy off, or fix your Python environment's CA trust (e.g. `pip install pip-system-certs`) if it must stay on.

**Note on the Python 3.13 install failure:** `tree_sitter_languages` (last released early 2024, effectively unmaintained) only ships wheels through `cp312` and has no sdist that builds cleanly, so `pip install` on Python 3.13 fails outright with `No matching distribution found for tree_sitter_languages`. Fix: use Python 3.12 (or 3.11) for the venv. Additionally, pin `tree_sitter==0.21.3` — without a pin, pip grabs the latest `tree_sitter` (0.23+), whose `Language` class changed its constructor signature and breaks `tree_sitter_languages` at import/parse time.

## 4. Configuration values to decide up front

| Setting | Recommended default | Notes |
|---|---|---|
| Qdrant host/port | `localhost` / `6333` | Matches the Docker `-p 6333:6333` mapping |
| Collection name | `codebase` | Single collection for the indexed folder |
| Embedding model | `voyage-code-3` via Voyage AI API | Code-tuned, 200M free tokens/account. Confirm the exact output dimension in Voyage's docs when creating the Qdrant collection (commonly 1024, sometimes configurable) — whatever it is, use it consistently |
| Chunk size (fallback + secondary split) | 1000 characters | Used for non-code files and for splitting any oversized function/class chunk |
| Chunk overlap | 100 characters | Keeps some context across chunk boundaries |
| Skip directories | `.git`, `node_modules`, `venv`, `.venv`, `__pycache__`, `dist`, `build`, `.idea`, `.vscode` | Passed to `GenericLoader.from_filesystem(..., exclude=[...])` |
| Skip file extensions (binary) | `.png`, `.jpg`, `.jpeg`, `.gif`, `.pdf`, `.zip`, `.exe`, `.so`, `.dll`, `.pyc` | Also passed via `exclude`, or filtered before loading |
| LanguageParser threshold | `parser_threshold=0` (default) | Minimum lines a file needs before function/class-level splitting kicks in; raise later if tiny files produce noisy single-line chunks |

## 5. Phased implementation steps (for Claude Code)

### Phase 1 — LangChain-native multi-language MVP
1. Create project structure:
   ```
   ingestion/
     __init__.py
     config.py          # constants from section 4
     loader.py           # GenericLoader + LanguageParser + fallback loader
     postprocess.py       # start_line lookup, metadata cleanup, oversized-chunk re-split
     store.py             # one call: QdrantVectorStore.from_documents(...)
     cli.py               # typer CLI entrypoint: `index <folder>`
   ```
2. `loader.py`:
   - Build the list of extensions `LanguageParser` supports (map to its `language=` literal: `python`, `js`, `ts`, `java`, `go`, `rust`, `cpp`, `c`, `csharp`, `kotlin`, `ruby`, `scala`, `markdown`, `html`, etc.).
   - For those extensions: `GenericLoader.from_filesystem(folder, glob="**/*", suffixes=[...], exclude=[skip_dirs_as_globs], parser=LanguageParser())` → `.load()` returns one Document per function/class (plus one "remaining code" document per file).
   - For everything else (config files, plain text, extensions `LanguageParser` doesn't cover): load raw file contents and pass through `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)`.
   - Return a single combined list of Documents from both paths.
3. `postprocess.py`:
   - **Compute `start_line`:** `LanguageParser` doesn't emit line numbers by default, so for each Document, find its `page_content` inside the original file's full text (`file_content.find(chunk_text)`) and convert the character offset to a line number by counting `\n` up to that point. Store as `start_line` in metadata.
   - **Re-split oversized chunks:** if a Document's content exceeds `chunk_size`, run it through `RecursiveCharacterTextSplitter.from_language(language=..., chunk_size=1000, chunk_overlap=100)` as a second pass (this is LangChain's own documented recommendation for large functions/classes).
   - Ensure every Document's metadata has `file_path` and `language` set consistently (LanguageParser uses `source` for path — normalize the key name here).
4. `store.py`: one call —
   ```python
   from langchain_qdrant import QdrantVectorStore
   from langchain_voyageai import VoyageAIEmbeddings

   QdrantVectorStore.from_documents(
       documents=all_chunks,
       embedding=VoyageAIEmbeddings(model="voyage-code-3"),
       url="http://localhost:6333",
       collection_name="codebase",
   )
   ```
   This single call creates the collection (if needed), embeds every chunk via Voyage, and upserts — no manual batching or manual `VectorParams` setup required for Phase 1.
5. `cli.py`: `python -m ingestion.cli index ./path/to/codebase` — runs loader → postprocess → store, and prints a summary (files processed, chunks created, time taken).

**Exit criteria:** running `index` on a small multi-language sample folder produces a populated Qdrant collection where chunks respect function/class boundaries, and each chunk has a usable `start_line`.

### Phase 2 — Better retrieval quality
1. **Contextualize chunks before embedding** — prepend a short header (e.g. `# file: src/user.py\n# language: python\n`) to each chunk's text so the embedding captures *where* the code lives, not just *what* it does.
2. **Extract `symbol_name`** — for function/class-type chunks, grab the name from the first line (e.g. regex for `def name(` / `class Name` / `function name(`) and add it to metadata. This is what makes precise citations possible in the query pipeline (e.g. `src/auth.py:42 (function login)`).
3. **Hybrid search prep** — if Phase 2 of the query pipeline turns on hybrid (dense + BM25) search, make sure the Qdrant collection is created with sparse vector support (this may mean switching from `from_documents`'s auto-created collection to an explicit `QdrantVectorStore(..., retrieval_mode=RetrievalMode.HYBRID)` setup).

**Exit criteria:** chunk payloads include symbol names where extractable; embeddings capture file/location context.

### Phase 3 — Incremental re-indexing
1. Maintain a small local record (e.g. a JSON file) mapping `file_path → content hash`.
2. On each `index` run: compute the current hash of each file; skip files whose hash is unchanged; for changed/new files, delete their existing chunks from Qdrant (filter by `file_path`) and re-load/re-embed/upsert just those; for deleted files, remove their chunks entirely.
3. Print a summary of what changed (added/updated/removed files and chunk counts).

**Exit criteria:** re-running `index` after touching one file only reprocesses that file, and takes noticeably less time than a full run.

## 6. Validation checklist
- [ ] Running `index` on a folder with mixed file types (e.g. `.py`, `.js`, `.md`, `.json`) completes without errors.
- [ ] Skip-directories (`node_modules`, `.git`, etc.) are confirmed absent from the resulting chunks (spot-check via the Qdrant dashboard).
- [ ] Chunks for a known multi-function file don't cut any function/class in half (spot-check a couple in the dashboard).
- [ ] Every chunk's metadata includes `file_path`, `language`, and a `start_line` that actually points to the right place in the file.
- [ ] Re-running `index` on the same unchanged folder doesn't blow up (Phase 1) and doesn't reprocess unchanged files (Phase 3).
- [ ] Embedding dimension used by the collection matches Voyage's actual `voyage-code-3` output dimension (check via a test embed call if unsure).
