# Repository Guidelines

This file provides guidance for AI agents working with this codebase.

## Project Overview

Scribae is a CLI tool that transforms local Markdown notes into structured SEO content packages. It implements a human-in-the-loop workflow using LLMs via OpenAI-compatible APIs (defaults to local Ollama).

**Core workflow:** `idea` → `brief` → `write` → `feedback` → `refine` → `meta` → `translate`

## Build & Development Commands

```bash
uv sync --locked --all-extras --dev   # Required: install all dependencies including PyTorch
uv run scribae --help                 # Run CLI
uv run ruff check                     # Lint (auto-fix: --fix)
uv run mypy                           # Type check
uv run pytest                         # Run tests
uv run pytest tests/unit/foo_test.py  # Run single test file
uv run pytest -k "test_name"          # Run tests matching pattern
```

PyTorch is pinned to the CPU-only build (~200MB vs ~2GB) through
`[tool.uv.sources]`, so a plain `uv sync` gets the light install. Do not pass
`--index pytorch-cpu`: naming an index on the CLI overrides `explicit = true`
and makes the PyTorch index outrank PyPI for every package.

**Important:** The `--all-extras` flag is required for development. It installs PyTorch which is needed for mypy to pass. Always run tests, mypy, and ruff at the end of your task and fix any issues.

## Project Structure

- Source: `src/scribae/` with `main.py` as CLI entry point
- Tests: `tests/unit/` mirroring module names (e.g., `tests/unit/main_test.py` → `scribae/main.py`)
- Shared test helpers: `tests/conftest.py`

## Architecture

```
src/scribae/
├── main.py              # Typer CLI entry point
├── llm.py               # OpenAI-compatible API config (OpenAISettings, make_model)
├── project.py           # ProjectConfig TypedDict & YAML loading
├── io_utils.py          # Note loading & frontmatter parsing (NoteDetails)
├── language.py          # Language detection & validation
├── snippets.py          # Keyword-based text extraction
├── cli_output.py        # Quiet-aware CLI output helpers
├── common.py            # Shared helpers (slugify, reporting)
├── logging_config.py    # Central `scribae` logger setup
│
├── init_cli.py          # CLI wrapper for init command (scribae.yaml questionnaire)
├── idea_cli.py          # CLI wrapper for idea command
├── brief_cli.py         # CLI wrapper for brief command
├── write_cli.py         # CLI wrapper for write command
├── feedback_cli.py      # CLI wrapper for feedback command
├── refine_cli.py        # CLI wrapper for refine command
├── meta_cli.py          # CLI wrapper for meta command
├── translate_cli.py     # CLI wrapper for translate command
├── version_cli.py       # CLI wrapper for version command
│
├── idea.py              # Idea generation business logic
├── brief.py             # Briefing business logic
├── write.py             # Article writing business logic
├── feedback.py          # Draft review business logic
├── refine.py            # Draft refinement business logic
├── meta.py              # Meta/SEO generation business logic
│
├── prompts/             # Deterministic prompt templates & builders
│   ├── idea.py          # Idea prompt construction
│   ├── brief.py         # Brief prompt construction
│   ├── write.py         # Write prompt construction
│   ├── feedback.py      # Feedback prompt construction
│   ├── feedback_categories.py # Feedback focus categories
│   ├── refine.py        # Refine prompt construction
│   └── meta.py          # Meta prompt construction
│
└── translate/           # MT + LLM post-edit pipeline
    ├── mt.py            # Machine translation (MarianMT, NLLB)
    ├── postedit.py      # LLM-based post-editing
    ├── pipeline.py      # Translation pipeline orchestration
    ├── model_registry.py    # Model selection & configuration
    └── markdown_segmenter.py # Markdown-aware text segmentation
```

**Layered pattern:** CLI layer (`*_cli.py`) → Business logic (`*.py`) → Infrastructure (`llm.py`, `prompts/`, `translate/`)

## Key Patterns

- **Context dataclasses:** `IdeaContext`, `BriefingContext`, `WritingContext` aggregate loaded artifacts, decoupling I/O from logic
- **Reporter callbacks:** Functions accept `reporter: Callable[[str], None]` for verbose output
- **Custom error hierarchies:** Each module defines exceptions with `exit_code` (e.g., `BriefingError`, `BriefingValidationError`)
- **Pydantic v2 models:** All structured outputs use strict validation with `ConfigDict(extra="forbid")`
- **Async LLM calls:** All LLM calls use `asyncio.wait_for(..., timeout)` with 2 retries

## Coding Standards

- **Ruff:** 120-char lines, double quotes, 4-space indent, import sorting (`ruff check --select I`)
- **Mypy:** Strict typing for Python 3.10+, all functions must be fully typed
- **Data structures:** Prefer `TypedDict`, `Protocol`, or Pydantic models
- **Naming:** `snake_case` for modules/functions/variables, `PascalCase` for classes
- **Tests:** Name `test_<unit>_<behavior>`, use pytest fixtures (see `capsys` in `tests/unit/`)

## Testing

Tests mirror module names: `tests/unit/main_test.py` targets `src/scribae/main.py`

Shared tokenizer/model test doubles live in `tests/mt_fakes.py`. The conftest uses them to stub `MTTranslator._load_translator` and avoid downloading large translation models during tests. Use `pytest.mark.asyncio` for async tests. Because that stub means the unit suite never loads a real model, `tests/integration/mt_real_model_test.py` covers the real loading and generation path; it is skipped unless `SCRIBAE_REAL_MODEL_TESTS=1` is set, since it downloads model weights.

## Tracked Work (Taskrail)

Planning and task state live in the repo, managed by the `taskrail` CLI.

- `specs/` — versioned specs. `specs/v0.2.0.md` is the shipped baseline; `specs/v0.3.0.md` is active.
- `planning/STATE.md` — current focus, blockers, next action.
- `planning/tasks/` — one file per task, each linked to a spec heading via `spec_ref`.

```bash
taskrail status                 # current snapshot (read-only)
taskrail next                   # deterministic next eligible task
taskrail start <task-id>        # mark active
taskrail verify <task-id>       # write verification artifacts
taskrail complete <task-id>     # mark implemented
taskrail block <task-id>        # record a blocker
taskrail validate               # check structure and state
taskrail coverage               # spec coverage / orphan / drift signals
```

Do not hand-edit `planning/STATE.md`; go through the CLI. New work needs a task
(`taskrail task new --title ... --area <spec-anchor>`) so no change bypasses a spec heading.

## Commits

Follow Conventional Commits: `fix:`, `feat:`, `chore:`, etc. Keep subjects under 72 characters.

- Include a descriptive body after a blank line and wrap body lines at 72 characters.
- Suffix tracked-task subjects with the short key, for example `fix: reject invalid drafts (T-006)`.
- Never add attribution trailers: no co-authorship line, no agent session or thread trailer,
  and no session link. Commit under the maintainer's git identity, not an agent's.
- `.pre-commit-config.yaml` and `scripts/check-*.sh` enforce this policy (shared with
  merge-carlo) in the `pre-commit`, `commit-msg`, and `pre-push` stages. Each guard has a
  `*-test.sh` suite that runs when the guard changes. Install all three hook types with
  `uv run pre-commit install` before your first commit.

## LLM Configuration

Environment variables:
- `OPENAI_BASE_URL` or `OPENAI_API_BASE` (default: `http://localhost:11434/v1`)
- `OPENAI_API_KEY` (default: `no-key`)
- Default model: `ministral-3:8b`
