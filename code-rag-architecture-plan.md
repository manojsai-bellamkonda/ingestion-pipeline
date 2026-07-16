# Building a Code-Understanding RAG CLI: LangGraph + Qdrant Architecture Plan

## TL;DR
- **Two pipelines, different jobs:** a plain-Python **ingestion script** (chunk the codebase, embed, store in Qdrant) that runs rarely, and a **LangGraph query pipeline** (`retrieve → generate`) that runs every time the user asks a question.
- **LangGraph is only needed for the query side.** Ingestion has no branching or decision-making — it's just "walk files → chunk → embed → upsert," so it's a normal script, not a graph. The query side genuinely benefits from LangGraph because it's a small chain of dependent steps, and it can grow a re-retrieval/grading loop later without a rewrite.
- **LLM: Claude only, using your existing API key.** Claude Haiku 4.5 as the default (cheap, strong at code — Anthropic reports ~73% on SWE-bench Verified), with Claude Sonnet available as a manual upgrade for harder/deeper questions.
- **Qdrant: Docker (recommended, since you already have Docker Desktop).** Running the official `qdrant/qdrant` image gives you a web dashboard (`localhost:6333/dashboard`) to visually inspect stored chunks, and removes the single-process limitation of local on-disk mode. No cloud account needed, still free.
- **Embeddings: Voyage AI API (`voyage-code-3`).** Since your office laptop can't install local models, and Anthropic itself doesn't offer an embedding model (their docs point to Voyage AI as the recommended embedding partner), use Voyage's code-tuned model via API. It comes with a 200-million-token free allowance per account — enough for a small codebase many times over.
- **Chunking is the highest-leverage decision, and it's handled by a LangChain built-in.** `GenericLoader` + `LanguageParser` parses ~20 languages by actual function/class boundary out of the box — no separate AST-library integration needed. A generic text splitter is the fallback for file types it doesn't cover.

## Why two pipelines (the beginner-friendly version)

RAG has two jobs that run at completely different times and speeds:

| | Ingestion pipeline | Query pipeline |
|---|---|---|
| Runs | Rarely (once, or when code changes) | Every time the user asks something |
| Speed | Can be slow (minutes) | Must be fast (seconds) |
| Work | Read files → chunk → embed → store in Qdrant | Embed question → search Qdrant → build prompt → call Claude |
| Involves decisions/branching? | No | Yes, potentially (retry retrieval, grade relevance, etc.) |

If these were merged, you'd re-read and re-embed the entire codebase every time someone asks a question — slow and wasteful. So the split isn't a RAG-specific trick; it's just correctly separating "build the index" from "use the index," the same way you wouldn't rebuild a database from scratch on every `SELECT`.

**Where LangGraph fits:** only the query pipeline needs it. Ingestion is a straight-line script with no decisions to make. The query pipeline is where LangGraph earns its place — even the simplest version is a small sequence of dependent steps (`retrieve → generate`), and it's built to gracefully absorb more steps later (e.g., a relevance-check node that decides whether to re-retrieve) without restructuring everything.

For code specifically, this **shape** doesn't change — what changes is what happens *inside* the retrieve step (chunking strategy, hybrid search) rather than the number or arrangement of pipelines.

## Phased Architecture Plan

### Phase 1 — Get it working end to end
**Goal:** a working `index` command and a working `ask` command, using the simplest correct version of everything.

1. **Ingestion script** (plain Python orchestration, leaning on LangChain built-ins — no LangGraph):
   - Load and split via LangChain's **`GenericLoader` + `LanguageParser`** — a built-in that walks the target folder and splits ~20 languages (Python, JS/TS, Java, Go, Rust, C/C++, Markdown, etc.) by actual function/class boundary, with directory/file excludes built into the loader call. This is multi-language by default, not hardcoded to Python.
   - Fall back to a generic text splitter only for file types `LanguageParser` doesn't cover (config files, plain text).
   - Attach metadata to every chunk: `file_path`, `start_line` (computed via a small post-processing step, since `LanguageParser` doesn't emit line numbers itself), `language`.
   - Embed + store in **one LangChain call** — `QdrantVectorStore.from_documents(...)` — using the **Voyage AI API** (`voyage-code-3`) as the embedder, into a **Qdrant collection running in Docker**.

2. **Query pipeline** (LangGraph, 2 nodes — leaning on LangGraph/LangChain built-ins wherever one exists):
   ```
   question → [retrieve: vector_store.as_retriever() built-in] → [generate: ask Claude Haiku 4.5] → answer
   ```
   - `retrieve` node: calls `.invoke(question)` on a retriever built via `vector_store.as_retriever(search_kwargs={"k": 5})` — a standard LangChain interface, not custom search code.
   - `generate` node: build a prompt with the question + retrieved chunks, call Claude Haiku 4.5 via `langchain-anthropic`, print the answer plus each chunk's `file_path:line` as a citation.
   - CLI: `typer` + `rich` for a clean terminal experience.

**Exit criteria:** you can run `index` on a small repo, then `ask "what does X do?"` and get a reasonable answer with citations.

### Phase 2 — Improve retrieval quality
**Goal:** fix the two most common failure modes of code RAG — chunks that cut functions in half, and semantic search missing exact identifiers.

1. **Add hybrid search** (dense + sparse/BM25 via Qdrant's `RetrievalMode.HYBRID`) so exact function/variable names match reliably, not just semantically-similar text. *Trigger: if a query with an exact function or error name returns irrelevant chunks.*
2. **Contextualize chunks before embedding** — prepend a short header (file path, class name, imports) to each chunk so the embedding captures *where* the code lives, not just *what* it does.
3. **Extract `symbol_name` metadata** (function/class name) so citations can be precise (e.g. `src/auth.py:42 (function login)`) rather than just a line number.
4. **Offer Sonnet as a manual upgrade** for questions where Haiku's answer feels shallow (e.g. a CLI flag `--model sonnet`).

**Exit criteria:** answers correctly cite the right function/class, and exact-name queries reliably surface the right code.

### Phase 3 — Polish and maintainability
**Goal:** make the tool pleasant to keep using as the codebase evolves.

1. **Incremental re-indexing:** hash each file's contents; on re-run, only re-chunk/re-embed files whose hash changed, and delete+replace their old chunks in Qdrant via a metadata filter on `file_path`.
2. **Optional reranking step:** retrieve a larger candidate set (e.g. 30–50) and rerank down to the top 5–8 before generation, if precision still lags after Phase 2.
3. **Optional agentic upgrade:** instead of hand-rolling a conditional edge, wrap the retriever as a Tool (`create_retriever_tool`) and use LangChain's **`create_agent`** (from `langchain.agents`, runs on LangGraph under the hood) — a maintained, built-in agent loop where the LLM decides on its own whether to call retrieval again. Only worth doing if the fixed pipeline plateaus in quality.
4. **Optional: move to Qdrant Cloud's free tier** if you ever want the collection accessible outside your machine — otherwise Docker locally is sufficient indefinitely.

**Exit criteria:** re-indexing after a code change takes seconds, not minutes, and the tool holds up as the codebase grows.

## Tool stack (Claude-only, free-first)

| Layer | Choice | Cost |
|---|---|---|
| Orchestration (query side only) | `langgraph` | free |
| LangChain core + Anthropic integration | `langchain`, `langchain-anthropic` | free (pay only for Claude API calls) |
| Vector DB | Qdrant, running in Docker (`qdrant/qdrant` image) | free |
| VectorStore integration | `langchain-qdrant` | free |
| Chunking | `GenericLoader` + `LanguageParser` (`langchain-community`, ~20 languages, function/class-aware by default) + `RecursiveCharacterTextSplitter` fallback | free |
| Embeddings | Voyage AI API (`voyage-code-3`, `langchain-voyageai`) | free (200M-token allowance) |
| LLM generation | **Claude Haiku 4.5** (default), **Claude Sonnet** (manual upgrade) | pay-per-token, cents per session |
| CLI | `typer` + `rich` | free |
| Config | `pydantic-settings` / `.env` for your Anthropic API key | free |

## What changed from the first draft
- Dropped OpenAI entirely — Haiku 4.5 is the default model, Sonnet is a manual opt-in for harder questions, both via your existing Anthropic key.
- Clarified that **ingestion is a plain script, not a LangGraph graph** — LangGraph's value is specifically on the query side.
- **Ingestion is multi-language by default**, not Python-only: it walks the whole target folder, picks a splitter per file based on extension, and falls back to a generic splitter for anything without a dedicated one.
- **Qdrant now runs in Docker by default** (not local on-disk mode) — since Docker Desktop is already available, this gets you the visual dashboard and removes the single-process limitation, with no added cost.
- **Embeddings switched from a local model to the Voyage AI API** (`voyage-code-3`) — since local model installs aren't possible on the office laptop. Anthropic doesn't offer its own embedding model and points to Voyage as its recommended partner; Voyage's 200M free-token allowance easily covers a small codebase.
- **Ingestion now uses LangChain's `GenericLoader` + `LanguageParser`** instead of a custom walker/chunker — this is a genuine built-in that already splits by function/class boundary for ~20 languages, so the old "switch to AST-based chunking" Phase 2 item is gone (it's the Phase 1 default now). Embedding+storing also collapsed into one call, `QdrantVectorStore.from_documents(...)`.
- **Query pipeline leans on LangGraph/LangChain built-ins wherever one exists:** `vector_store.as_retriever()` instead of custom search code, and — if the optional Phase 3 agentic upgrade is pursued — `create_agent` (from `langchain.agents`, which runs on LangGraph) instead of a hand-rolled conditional edge.

## Reference status
This document is the high-level reference plan. Detailed, implementation-ready specs live in two companion documents:
- `ingestion-pipeline-plan.md` — full plan for the indexing/embedding pipeline.
- `query-pipeline-plan.md` — full plan for the LangGraph retrieve→generate pipeline.
