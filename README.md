# ingestion-pipeline

A command-line tool that indexes any codebase into a [Qdrant](https://qdrant.tech/) vector
collection for retrieval — splits code by function/class boundary (via LangChain's
tree-sitter-backed `LanguageParser`), falls back to plain text chunking for everything else,
embeds with Voyage AI (`voyage-code-3`), and upserts into Qdrant.

See `ingestion-pipeline-plan.md` for the full design and phased plan.

## Setup

1. **Python 3.11 or 3.12** (not 3.13 — `tree_sitter_languages` has no wheels for it):

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```
3. **Start Qdrant** (if not already running):

   ```bash
   docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

   Already created it before? Just: `docker start qdrant`.
   Confirm it's up at [http://localhost:6333/dashboard](http://localhost:6333/dashboard).
4. **Add your Voyage AI API key** to a `.env` file in this directory:

   ```
   VOYAGE_API_KEY=pa-...
   ```

   Get a key at [voyageai.com](https://voyageai.com).

## Usage

Index a codebase folder:

```bash
python -m ingestion.cli index <path-to-codebase>
```

Example:

```bash
python -m ingestion.cli index ../time-viewer
```

If you omit the path, it defaults to `../time-viewer` (`DEFAULT_TARGET_FOLDER` in
`ingestion/config.py`) — the sample project this pipeline was built and tested against. To index
something else, either pass its path explicitly or change that default.

Each run prints a summary:

```
Loading and splitting ../time-viewer ...
  4 raw chunks from loader
  4 chunks after post-processing
Embedding and storing into Qdrant collection 'codebase' ...
Done — 4 files, 4 chunks, 1.6s
```

Re-running `index` on an unchanged folder is safe (won't error) but currently re-embeds and
re-inserts every chunk as a duplicate — incremental re-indexing (skip unchanged files, replace
changed ones) is a later phase, not yet implemented. If you want a clean collection after
repeated test runs, drop it first:

```bash
curl -X DELETE http://localhost:6333/collections/codebase
```

### Configuration

Defaults live in `ingestion/config.py`: Qdrant host/port, collection name, embedding model,
chunk size/overlap, and which directories/extensions get skipped (`node_modules`, `.git`,
`venv`, images, binaries, etc.). Edit that file to change any of them.

## Notes

- **Corporate network / TLS-inspecting proxy (e.g. Zscaler):** this project is developed and run
  with such proxies turned off. If you run it with one enabled, Python's HTTPS calls (e.g. to the
  Voyage AI API) may fail with `CERTIFICATE_VERIFY_FAILED` even though your browser trusts the
  connection fine — that's Python's separate CA trust store, not this codebase. Turn the proxy
  off while running `index`, or fix your Python environment's CA trust if it must stay on.
- **JS ES modules:** LangChain's plain-JavaScript parser (`esprima`-based) can't parse ES module
  syntax (`import`/`export`) — a `.js` file using those falls back to being indexed as one whole
  chunk instead of split by function. TypeScript (`.ts`) doesn't have this limitation (it uses a
  tree-sitter parser instead).
- **Voyage AI rate limits:** free-tier accounts without a payment method on file are limited to
  3 requests/minute. Running `index` repeatedly in quick succession can hit this.
