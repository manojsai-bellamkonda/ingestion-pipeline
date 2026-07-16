# Query Pipeline — Implementation Plan

> Reference: this is a companion to `code-rag-architecture-plan.md`. This document is self-contained and should be enough on its own to implement the query pipeline.

## 1. What we're building (crisp summary)

A command-line tool (`ask`) that:
1. Takes a natural-language question from the user about the codebase.
2. Retrieves the most relevant chunks from the Qdrant collection (built by the ingestion pipeline), via a standard LangChain retriever — not custom search code.
3. Builds a prompt containing the question + retrieved chunks and sends it to Claude.
4. Prints a clear answer along with citations (`file_path:start_line`) for the chunks used.
5. Defaults to Claude Haiku 4.5 (cheap, fast); supports a flag to use Claude Sonnet for harder questions.

**Yes — this pipeline is entirely LangGraph.** It's a small chain of dependent steps (`retrieve → generate`), which is exactly what LangGraph is for. The principle for this doc: **use a LangGraph or LangChain built-in wherever one genuinely exists for the job, and only hand-write the parts that are specific to this tool** (the prompt content, the citation formatting, the CLI). Concretely:
- Retrieval uses `vector_store.as_retriever(...)` — a standard interface, not a custom `similarity_search` wrapper.
- The graph itself is a manual `StateGraph` for Phase 1–2 (correct choice — it's a fixed, deterministic sequence, no decision-making yet).
- If Phase 3's agentic upgrade is pursued, it uses LangChain's `create_agent` (which runs on LangGraph under the hood) instead of a hand-rolled conditional edge — see Phase 3.

**Depends on:** the ingestion pipeline having already run and produced a populated Qdrant collection, and the Qdrant Docker container being up and reachable at `localhost:6333`. This pipeline only reads from it — it never writes to Qdrant.

## 2. Flow diagram

```mermaid
flowchart TD
    A[Start: ask command with question] --> B[LangGraph: retrieve node]
    B --> C["vector_store.as_retriever().invoke(question)\n(same embedding model as ingestion)"]
    C --> D[LangGraph: generate node]
    D --> E[Build prompt:\nquestion + retrieved chunks]
    E --> F{Model flag?}
    F -->|default| G[Claude Haiku 4.5]
    F -->|"--model sonnet"| H[Claude Sonnet]
    G --> I[Get answer from Claude]
    H --> I
    I --> J[Print answer +\nfile_path:line citations]
    J --> K[Done]
```

## 3. What needs manual setup (do this before implementation)

| # | Task | Why | How |
|---|---|---|---|
| 1 | Python 3.11+ and the same virtual environment as ingestion | Shared codebase, shared deps | Reuse the `.venv` from the ingestion pipeline setup |
| 2 | Install packages | Core deps | `pip install langgraph langchain langchain-anthropic langchain-qdrant qdrant-client langchain-voyageai voyageai python-dotenv typer rich` |
| 3 | **Anthropic API key** | Required for generation | Get one from console.anthropic.com; store it in `.env` as `ANTHROPIC_API_KEY=sk-...` (never commit this file — add `.env` to `.gitignore`) |
| 4 | **Voyage AI API key** | Required to embed the incoming question (must use the same embedder as ingestion) | Reuse the same `VOYAGE_API_KEY` already set up for the ingestion pipeline's `.env` |
| 5 | Qdrant Docker container running | This pipeline reads from it | Confirm with `docker ps` (should show `qdrant`) or start it with `docker start qdrant`; check `localhost:6333/dashboard` loads |
| 6 | Ingestion pipeline must have already run | This pipeline only reads the Qdrant collection, it doesn't build it | Run `index` from the companion ingestion plan first, and confirm the `codebase` collection exists and is populated (visible in the Qdrant dashboard) |
| 7 | Same embedding model as ingestion | Query embeddings must match the space the chunks were embedded in | Always embed queries with `voyage-code-3` — the same model used during ingestion. Mismatched models silently produce garbage results |

**Only if pursuing Phase 3's agentic upgrade:** no new package is needed — `create_agent` lives in `langchain.agents`, part of the core `langchain` package already installed.

## 4. Configuration values to decide up front

| Setting | Recommended default | Notes |
|---|---|---|
| Qdrant host/port | `localhost` / `6333` | Must match the ingestion pipeline's Docker setup exactly |
| Collection name | `codebase` | Must match the ingestion pipeline's collection name exactly |
| Embedding model | `voyage-code-3` via Voyage AI API | Non-negotiable — must exactly match what ingestion used |
| Retrieval count (`k`) | 5 | Passed as `search_kwargs={"k": 5}` to `as_retriever()` |
| Default LLM | `claude-haiku-4-5` | Cheap, fast, strong at code |
| Upgrade LLM | `claude-sonnet-4-6` (or current Sonnet version) | Manual opt-in via CLI flag |
| Max tokens (response) | 1024 | Adjust if answers get cut off |

## 5. Phased implementation steps (for Claude Code)

### Phase 1 — Minimal working pipeline
1. Create project structure:
   ```
   query/
     __init__.py
     config.py         # constants from section 4, loads ANTHROPIC_API_KEY + VOYAGE_API_KEY from .env
     graph.py           # LangGraph StateGraph: retrieve -> generate
     cli.py             # typer CLI entrypoint: `ask "<question>"`
   ```
   (No separate `retriever.py` needed — `as_retriever()` is a one-liner, built inline in `graph.py`.)
2. `graph.py`:
   - Connect to the existing collection: `vector_store = QdrantVectorStore.from_existing_collection(collection_name="codebase", url="http://localhost:6333", embedding=VoyageAIEmbeddings(model="voyage-code-3"))`.
   - Build the retriever once: `retriever = vector_store.as_retriever(search_kwargs={"k": 5})`.
   - Define a `TypedDict` state with `question`, `context` (list of retrieved chunks), and `answer`.
   - Build a 2-node `StateGraph`:
     - `retrieve` node: `docs = retriever.invoke(state["question"])`, returns `{"context": docs}`.
     - `generate` node: builds a prompt from `question` + `context` (include each chunk's `file_path:start_line` inline so Claude can reference it), calls Claude via `langchain-anthropic`, returns `{"answer": response.content}`.
   - Wire `START → retrieve → generate → END` (via `add_edge`, or `add_sequence(["retrieve", "generate"])` as a shorthand — either is fine) and `.compile()`.
3. `cli.py`: `python -m query.cli ask "How does the login flow work?"` — invokes the compiled graph, prints the answer, then prints a "Sources" section listing each retrieved chunk's `file_path:start_line`.
4. Add a `--model` flag (`haiku` default, `sonnet` optional) that swaps which Claude model the `generate` node uses.

**Exit criteria:** `ask "<question>"` returns a coherent answer with source citations, using Haiku by default and Sonnet when flagged.

### Phase 2 — Better answers
1. **Hybrid search:** switch the retriever setup to `RetrievalMode.HYBRID` (dense + BM25 sparse) so exact function/variable/error names match reliably, not just semantically similar text. Requires the ingestion-side collection to support sparse vectors — flag back to the ingestion plan if a change there is needed. `as_retriever()` keeps working the same way once the underlying `QdrantVectorStore` is configured for hybrid.
2. **Prompt quality:** tighten the generation prompt — instruct Claude to say "I don't have enough context to answer that" if the retrieved chunks aren't relevant, rather than guessing.
3. **Symbol-aware citations:** if the ingestion pipeline's Phase 2 added `symbol_name` metadata, include it in citations (e.g. `src/auth.py:42 (function login)`) instead of just line numbers.

**Exit criteria:** exact-identifier queries (e.g. "what does `validate_token` do?") reliably retrieve the right chunk; the tool admits uncertainty instead of fabricating answers when retrieval quality is poor.

### Phase 3 — Optional depth (leaning further into LangGraph/LangChain built-ins)
1. **Reranking:** retrieve a larger candidate set (e.g. `k=30`) and rerank down to the top 5–8 most relevant before generation, if Phase 2 precision still lags.
2. **Agentic re-retrieval, via `create_agent` instead of a hand-rolled conditional edge:**
   - Wrap the retriever as a Tool: `create_retriever_tool(retriever, name="search_codebase", description="Search the indexed codebase for relevant code chunks")` (from `langchain_core.tools` / `langchain.tools.retriever`).
   - Build the agent: `from langchain.agents import create_agent; agent = create_agent(model="anthropic:claude-haiku-4-5", tools=[retriever_tool], system_prompt="...")`.
   - This gives you a maintained, LangGraph-backed agent loop (the current replacement for the now-deprecated `langgraph.prebuilt.create_react_agent`) — the LLM itself decides whether/how many times to call retrieval, instead of you coding that branching logic by hand.
   - Swap this in as an alternative to the Phase 1 fixed graph — keep both available behind a flag if you want to compare answer quality.
3. **Conversation memory:** if follow-up questions should build on prior ones, pass a checkpointer (e.g. `langgraph.checkpoint.memory.InMemorySaver()`) to `.compile(checkpointer=...)` (manual graph) or `create_agent(..., checkpointer=...)` (agent path) — LangGraph's built-in persistence layer, not custom session storage.

**Exit criteria:** only pursue this phase if Phase 1–2 quality plateaus — these are enhancements, not requirements for a working tool.

## 6. Validation checklist
- [ ] `ask` connects successfully to the Qdrant collection produced by the ingestion pipeline (fails clearly with a helpful message if the Docker container isn't running or the collection doesn't exist yet).
- [ ] Default runs use Claude Haiku 4.5; `--model sonnet` switches to Sonnet.
- [ ] Every answer is accompanied by at least one `file_path:line` citation.
- [ ] Asking a question with no relevant code in the indexed folder doesn't produce a confidently wrong answer.
- [ ] `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY` are read from `.env`, never hardcoded, and `.env` is git-ignored.
- [ ] The question embedding uses `voyage-code-3` — the same model used at ingestion time — confirmed by a working, relevant retrieval result (not just no errors).
- [ ] (If Phase 3 agentic path is built) confirm you're importing `create_agent` from `langchain.agents`, not the deprecated `langgraph.prebuilt.create_react_agent`.
