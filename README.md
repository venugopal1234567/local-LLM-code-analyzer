# dev-assist

A fully local AI coding assistant — no cloud, no API keys.
Powered by **Ollama** (LLM + embeddings) and **ChromaDB** (vector search).

---

## Features

- **RAG over any codebase** — index any local directory and ask questions about it
- **Interactive chat** — multi-turn conversation with auto-detected fix mode
- **Autonomous fix** — describe a problem, AI finds the files and applies edits
- **Full codebase scan** — bug, security, and performance audit across every file
- **Git diff review** — structured PR-style review from the LLM
- **AI file editor** — apply natural-language instructions to a single file
- **Incremental indexing** — re-index only changed files (MD5-based)
- **Fresh session every run** — no stale history between invocations
- **Retry with backoff** — Ollama errors auto-retry up to 3×

---

## Prerequisites

1. **[Ollama](https://ollama.com/)** installed and running
2. Pull the required models:
   ```bash
   ollama pull nomic-embed-text   # embeddings
   ollama pull qwen2.5-coder:7b   # default LLM (swap for any model you prefer)
   ```
3. Python 3.10+

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Quick Start

```bash
# 1. (Optional) customise config
python cli.py init --llm-model qwen2.5-coder:7b --top-k 6

# 2. Index a codebase
python cli.py index /path/to/your/project

# 3. Ask a question
python cli.py ask "How is authentication implemented?"

# 4. Chat interactively (type fixes naturally — they auto-apply)
python cli.py chat
```

---

## Commands

### `init`
Create or update the workspace config (`.ragconfig.json`).

```
python cli.py init [OPTIONS]

Options:
  --db-path TEXT          ChromaDB storage directory  [default: .ragdb]
  --embed-model TEXT      Ollama embedding model      [default: nomic-embed-text]
  --llm-model TEXT        Ollama LLM model            [default: qwen2.5-coder:7b]
  --top-k INT             RAG chunks per query        [default: 5]
  --chunk-size INT        Max chars per chunk         [default: 1500]
  --chunk-overlap INT     Overlap chars between chunks[default: 200]
```

---

### `index`
Crawl and embed a directory into the vector DB.

```
python cli.py index [PATH] [OPTIONS]

Arguments:
  PATH                       Directory to index  [default: .]

Options:
  --reindex / --incremental  Full rebuild vs skip unchanged files  [default: incremental]
  --collection-name TEXT     Vector DB collection name             [default: repo]
```

**Examples:**
```bash
python cli.py index .                                    # index current dir (incremental)
python cli.py index ~/projects/my-api                   # index any path
python cli.py index . --reindex                          # full rebuild
python cli.py index ~/work/svc --collection-name svc    # named collection
```

---

### `ask`
Single-shot RAG question — retrieves context then answers.

```
python cli.py ask "QUESTION" [OPTIONS]

Options:
  --top-k INT             Override number of retrieved chunks
  --model TEXT            Override LLM model
  --show-sources BOOL     Print source files after answer  [default: True]
  --collection-name TEXT  Collection to query              [default: repo]
```

**Examples:**
```bash
python cli.py ask "Where is the DB connection pool configured?"
python cli.py ask "List all API endpoints" --top-k 10
python cli.py ask "What does the worker do?" --model llama3.2
```

---

### `chat`
Interactive multi-turn chat. Session is **in-memory only** — completely fresh every run.

Automatically detects when you're asking for a code change and switches to **fix mode** —
reading full files, applying edits, and asking for confirmation before writing.

```
python cli.py chat [OPTIONS]

Options:
  --rag / --no-rag              Enable/disable RAG per turn       [default: --rag]
  --auto-fix / --no-auto-fix    Auto-detect fix intent            [default: --auto-fix]
  --model TEXT                  Override LLM model
  --collection-name TEXT        Collection to query               [default: repo]
```

**In-session commands:**
| Command | Action |
|---------|--------|
| `exit` / `quit` | End session |
| `/clear` | Reset conversation history |
| `/sources` | Toggle source file display |
| `/model <name>` | Switch LLM model mid-session |
| `/fix <instruction>` | Force fix mode on any message |

**How auto-fix works in chat:**
```
You: can you identify all bugs in the payment service?
  → Normal RAG chat. Files are shown and cached in session.

You: can you update those files?
  → Auto-detected as fix intent. Reuses the exact files from the
    previous response — no re-querying. Applies edits with confirmation.
```

---

### `fix`
Autonomous multi-file fix. Describe a problem — the assistant finds relevant files,
plans what to change per file, then applies one focused edit per file.

Uses a **two-pass approach** for reliability:
- Pass 1: LLM reads all files and outputs a plain-English change plan
- Pass 2: One targeted edit call per file (same as `edit-file`, very reliable)

```
python cli.py fix "INSTRUCTION" [OPTIONS]

Arguments:
  INSTRUCTION             Plain-English description of what to fix

Options:
  --top-k INT             Override RAG top-k chunks
  --model TEXT            Override LLM model
  --backup / --no-backup  Write .bak before overwriting  [default: --backup]
  --dry-run               Show planned changes without writing
  --yes / -y              Skip confirmation prompt
  --collection-name TEXT  Vector DB collection           [default: repo]
  --path TEXT             Project root (defaults to last indexed path)
```

**Examples:**
```bash
python cli.py fix "fix the DB connection pool exhaustion"
python cli.py fix "add missing error handling to all async functions"
python cli.py fix "rename user_id to userId across all model files"
python cli.py fix "the login endpoint returns 500 on empty password"
python cli.py fix "extract hardcoded timeout values into constants" --dry-run
python cli.py fix "add request validation to all POST routes" --yes
```

---

### `scan`
Full-codebase audit. Unlike `ask`, this reads **every indexed file** — not just top-k.
One dedicated LLM call per file. Results aggregated into a structured report.

```
python cli.py scan [OPTIONS]

Options:
  --mode TEXT             What to scan for: bugs | security | performance | all
                          [default: bugs]
  --model TEXT            Override LLM model
  --collection-name TEXT  Collection to scan  [default: repo]
  --output TEXT           Save full report to a Markdown file (e.g. report.md)
  --skip-empty BOOL       Hide files with no issues  [default: True]
  --max-files INT         Limit scan to N files (useful for large repos)
```

**Examples:**
```bash
python cli.py scan                              # bug scan, all files
python cli.py scan --mode security             # security audit
python cli.py scan --mode all                  # bugs + security + performance
python cli.py scan --mode all --output report.md   # save to Markdown
python cli.py scan --mode bugs --max-files 20  # limit to first 20 files
```

**Output:**
- Live progress bar showing current file
- Per-file findings with line references
- Summary: `N files with issues / M clean / K total findings`

---

### `clear-index`
List or delete collections from the vector DB.

```
python cli.py clear-index [COLLECTION_NAME] [OPTIONS]

Arguments:
  COLLECTION_NAME         Name of collection to delete (omit to just list)

Options:
  --all / -a              Delete every collection in the DB
  --yes / -y              Skip confirmation prompt
```

**Examples:**
```bash
python cli.py clear-index                  # list all collections and their sizes
python cli.py clear-index repo             # delete the 'repo' collection
python cli.py clear-index my-project       # delete a named collection
python cli.py clear-index --all            # wipe everything (asks to confirm)
python cli.py clear-index --all --yes      # wipe without prompt
```

---

### `review-diff`
Review the current git diff as a structured PR review.

```
python cli.py review-diff [OPTIONS]

Options:
  --staged            Review only staged changes
  --base TEXT         Compare HEAD against this branch/commit (e.g. main)
  --model TEXT        Override LLM model
```

**Examples:**
```bash
python cli.py review-diff                   # unstaged changes
python cli.py review-diff --staged          # staged only
python cli.py review-diff --base main       # full branch diff vs main
```

---

### `edit-file`
Apply a natural-language instruction to a single file. Writes a `.bak` backup by default.

```
python cli.py edit-file PATH "INSTRUCTION" [OPTIONS]

Options:
  --backup / --no-backup  Write .bak before overwriting  [default: --backup]
  --dry-run               Print result without writing
  --model TEXT            Override LLM model
```

**Examples:**
```bash
python cli.py edit-file src/auth.py "add input validation to all public functions"
python cli.py edit-file app/models.py "add type hints everywhere" --dry-run
python cli.py edit-file config.go "extract magic numbers into constants" --no-backup
```

---

## Project Structure

```
.
├── cli.py                      # Entry point — wires all commands
├── requirements.txt
├── .ragconfig.json             # Auto-created by `init` (or defaults used)
└── dev_assist/
    ├── config.py               # Config dataclass (load / save)
    ├── session.py              # In-memory session (fresh each run)
    ├── llm.py                  # Ollama wrapper with retry
    ├── indexer.py              # File crawler + text chunker
    ├── retriever.py            # ChromaDB queries + context builder
    └── commands/
        ├── init_cmd.py
        ├── index_cmd.py
        ├── ask_cmd.py
        ├── chat_cmd.py
        ├── fix_cmd.py
        ├── scan_cmd.py
        ├── clear_cmd.py
        ├── review_cmd.py
        └── edit_cmd.py
```

---

## Configuration Reference

`.ragconfig.json` (auto-created by `init`, sensible defaults if absent):

```json
{
  "db_path": ".ragdb",
  "embed_model": "nomic-embed-text",
  "llm_model": "qwen2.5-coder:7b",
  "top_k": 5,
  "chunk_size": 1500,
  "chunk_overlap": 200,
  "max_file_size_mb": 5,
  "batch_size": 256,
  "last_index_path": ""
}
```

**Recommended settings for 32GB RAM / 8GB VRAM:**
```json
{
  "top_k": 15,
  "chunk_size": 2500,
  "chunk_overlap": 400,
  "max_file_size_mb": 15,
  "batch_size": 512
}
```

---

## Tips

- **Multiple projects** — use `--collection-name` to keep separate indexes per project in the same DB.
- **Switch models anytime** — any model in `ollama list` works. Use `/model <name>` inside chat to switch live.
- **Re-index after big changes** — run `index . --reindex` after major refactors; incremental mode handles day-to-day.
- **Context quality** — if answers feel off, increase `--top-k` or reduce `chunk_size` for finer retrieval.
- **Fix vs edit-file** — use `fix` for cross-file changes described in plain English; use `edit-file` when you know exactly which file to touch.
- **Scan large repos** — use `--max-files 30` to scan the most recently indexed files first and avoid long waits.
