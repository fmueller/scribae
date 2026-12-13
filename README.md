# Scribae

[![Build](https://github.com/fmueller/scribae/actions/workflows/build.yml/badge.svg)](https://github.com/fmueller/scribae/actions/workflows/build.yml)
[![PyPI version](https://img.shields.io/pypi/v/scribae.svg)](https://pypi.org/project/scribae/)
[![Python versions](https://img.shields.io/pypi/pyversions/scribae.svg)](https://pypi.org/project/scribae/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/fmueller/scribae/blob/main/LICENSE)

> *From Latin scribae, "the scribes." The professional copyists and secretaries of the ancient world.*

Scribae is a CLI that turns local Markdown notes into structured SEO content packages with human-in-the-loop
review. It keeps the research-to-publication flow reproducible by combining deterministic prompts, typed outputs,
and LLMs via OpenAI-compatible APIs.

## Why Scribae?

- **Keep source material local.** Point the CLI at a Markdown note and run everything against an OpenAI-compatible API endpoint you control.
- **Human in the loop.** Each stage is designed for review and editing before you publish.
- **Repeatable prompts.** Each command builds structured prompts and validates model responses to catch schema drift early.
- **End-to-end workflow.** Move from ideation to translation within one tool instead of juggling separate scripts.

## Installation

Scribae needs Python 3.10 to 3.13. Run it without installing it:

```bash
uvx scribae --help
```

Run with translation support enabled:

```bash
uvx "scribae[translation]" --help
```

> **Note:** `uvx` creates a temporary environment on each run. With the translation extra, this downloads PyTorch (~2GB) every time. For repeated use, install with pipx or pip instead.

Install it globally with an isolated environment using `uv`:

```bash
uv tool install scribae
```

Or using `pipx`:

```bash
pipx install scribae
```

Or use pip directly:

```bash
pip install scribae
```

### Translation support

Translation uses PyTorch and Hugging Face Transformers. Install with the translation extra:

```bash
pip install "scribae[translation]"
```

To get the much smaller CPU-only PyTorch build (about 200 MB instead of 2 GB), add the PyTorch
CPU index next to PyPI:

```bash
pipx install "scribae[translation]" --pip-args="--extra-index-url https://download.pytorch.org/whl/cpu"
```

Translation runs locally on your CPU. The first run downloads the translation models from
Hugging Face: about 300 MB for a direct language pair such as English to German, and about
2.4 GB for the NLLB fallback, which also needs about 3 GB of RAM. Run
`scribae translate --src en --tgt de --prefetch-only` to download them ahead of time.

## Prerequisites

Scribae requires an **OpenAI-compatible API endpoint**. The easiest option is [Ollama](https://ollama.com) running locally:

```bash
# Install Ollama (see https://ollama.com for other platforms)
curl -fsSL https://ollama.com/install.sh | sh

# Start the server
ollama serve

# Pull the default model
ollama pull ministral-3:8b
```

Alternatively, point Scribae at any OpenAI-compatible endpoint:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="sk-..."
```

## Quick start

1. **Generate ideas** from a Markdown note:
   ```bash
   scribae idea --note my-notes.md --json
   ```

2. **Create an SEO brief** from your note:
   ```bash
   scribae brief --note my-notes.md --out brief.json
   ```

3. **Write a draft** using the brief:
   ```bash
   scribae write --note my-notes.md --brief brief.json --out draft.md
   ```

4. **Add metadata** to your draft:
   ```bash
   scribae meta --body draft.md --brief brief.json --format frontmatter --out draft.md
   ```

5. **Translate** to another language:
   ```bash
   scribae translate --src en --tgt de --in draft.md --out draft.de.md
   ```

Run `scribae --help` to see all commands and options.

## Core workflow

```
idea → brief → write → feedback → refine → meta → translate
```

1. **idea** — Brainstorm article ideas from a note with project-aware guidance.
2. **brief** — Generate a validated SEO brief (keywords, outline, FAQ, metadata).
3. **write** — Produce an article draft using your note, project context, and brief.
4. **feedback** — Review a draft against a brief and generate a focused improvement report.
5. **refine** — Improve a draft against a brief while preserving intent and structure.
6. **meta** — Create publication metadata/frontmatter for a finished draft.
7. **translate** — Translate Markdown using MT + LLM post-edit while preserving formatting.

## Configuration

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_BASE_URL` | `http://localhost:11434/v1` | API endpoint URL |
| `OPENAI_API_KEY` | `no-key` | API key (not needed for Ollama) |

You can also use `OPENAI_API_BASE` as an alternative to `OPENAI_BASE_URL`.

### Project files

Create a `scribae.yaml` in your project directory to set defaults, or run `scribae init` to
answer a short questionnaire that writes one:

```yaml
site_name: My Blog
domain: https://example.com
audience: developers interested in Python
tone: conversational
language: en
keywords:
  - python
  - programming
```

### LLM settings

All commands that use LLMs support `--temperature`, `--top-p`, and `--seed` for controlling output variability:

| Option | Default | Description |
|--------|---------|-------------|
| `--temperature` | 0.2–0.4 | Sampling temperature. Lower values produce more deterministic output. |
| `--top-p` | (none) | Nucleus sampling threshold. Set to `1.0` for full distribution. |
| `--seed` | (none) | Random seed for reproducible outputs. |

For fully deterministic output, set `--temperature 0`. For reproducible creative output, combine `--seed` with `--top-p 1.0`.

```bash
# Deterministic mode
scribae brief --note notes.md --temperature 0 --out brief.json

# Reproducible creative mode
scribae write --note notes.md --brief brief.json --seed 42 --top-p 1.0 --out draft.md
```

The `translate` command uses `--postedit-temperature`, `--postedit-top-p`, and `--postedit-seed` for the LLM post-edit pass.

> **Note:** Seed behavior depends on the underlying model. Some models (e.g., certain Ollama models) may not fully support deterministic output even with `--seed` set. For guaranteed reproducibility, test with your specific model and endpoint.

## Usage examples

### Idea discovery

Start with a note and generate a structured list of candidate articles:

```bash
scribae idea --note notes.md --project demo --out ideas.json
```

Use `--language` or `--model` to override project defaults, and `--dry-run` to preview the prompt without calling the model.

### SEO brief creation

Convert a note into a validated brief, optionally anchored to a specific idea:

```bash
# From a note directly
scribae brief --note notes.md --out brief.json

# From a specific idea
scribae brief --note notes.md --ideas ideas.json --idea-index 1 --out brief.json

# Generate briefs for all ideas
scribae brief --note notes.md --ideas ideas.json --idea-all --out-dir briefs/
```

### Draft writing

Turn a note + brief into a draft:

```bash
# Full article
scribae write --note notes.md --brief brief.json --out draft.md

# Only sections 1-3
scribae write --note notes.md --brief brief.json --section 1..3 --out draft.md

# Require citations
scribae write --note notes.md --brief brief.json --evidence required --out draft.md
```

### Metadata generation

Update a draft in place, or write two separate metadata files:

```bash
scribae meta --body draft.md --brief brief.json --format frontmatter --out draft.md
scribae meta --body draft.md --brief brief.json --format both --out meta.json
```

The first command keeps the Markdown body. With a different output path,
`frontmatter` writes only the YAML header. The second command writes `meta.json`
and `meta.json.frontmatter.yaml`. Neither JSON nor `both` can replace the body.

For YAML, the default `--overwrite missing` fills gaps and keeps existing values.
Use `none` to skip the model and keep even empty fields, or `all` to replace the
managed fields. Custom front matter stays in the YAML. JSON contains normalized
metadata and can include fallback values, such as a title derived from the filename.

### Translation

Translate Markdown while preserving structure:

```bash
scribae translate --src en --tgt de --in draft.md --out draft.de.md
```

Options:
- `--glossary` — Lock specific terminology
- `--postedit` / `--no-postedit` — Toggle LLM cleanup pass
- `--allow-pivot` — Enable English pivoting for unsupported language pairs
- `--debug` — Write detailed translation report

Each translated block must keep its placeholders, numbers, and links. If neither the
post-edited text nor the machine translation does, `translate` names the block and exits with
code 3 without writing output. A block longer than the model's context stops the run with exit
code 4; split it before translating.

#### Supported language pairs

**Direct MarianMT pairs:** `en`↔`de/es/fr/it/pt`, `de`→`es/fr/it/pt`, `es`→`de/fr/it/pt`

**Pivoting:** When no direct pair exists and `--allow-pivot` is enabled, Scribae routes through English (`src → en → tgt`).

**NLLB fallback:** For other pairs, the pipeline falls back to NLLB. Standard ISO codes (`en`, `de`, `es`) are mapped automatically, or pass NLLB codes directly (`eng_Latn`, `deu_Latn`).

## Development

### Setup

The `--all-extras` flag is required for development as it installs PyTorch, which is needed for mypy type checking to pass.

```bash
git clone https://github.com/fmueller/scribae.git
cd scribae
uv sync --locked --all-extras --dev
uv run pre-commit install
```

The pre-commit hooks check formatting, types, and commit messages (Conventional Commits with a
descriptive body, no automated-attribution trailers) and run again before each push.

PyTorch resolves to the CPU-only build (~200MB vs ~2GB) by default, via the
`pytorch-cpu` index pinned in `[tool.uv.sources]`. For a CUDA build, override
the `torch` source in your own checkout.

### Running from source

```bash
uv run scribae --help
```

### Testing

```bash
uv run ruff check   # Lint
uv run mypy         # Type check
uv run pytest       # Run tests
```

The unit tests replace the translation models with test doubles. To run the translation
tests against the real models, which downloads about 3 GB of weights the first time:

```bash
SCRIBAE_REAL_MODEL_TESTS=1 uv run pytest tests/integration/mt_real_model_test.py
```

### Offline editorial walkthrough

After setup, run this from the repository root. Leave `SCRIBAE_REAL_MODEL_TESTS` unset.

```bash
uv run --offline pytest -q -s tests/integration/editorial_test.py
```

The test prints its temporary directory and each CLI command. Run the test itself:
the printed commands use fake OpenAI responses and a local translation double
only inside pytest. You need no API key, server or model weights.

Follow the [seed library note](tests/fixtures/seed-library.md) through the
[walkthrough](tests/integration/editorial_test.py). In the printed directory:

1. Compare `ideas.json` and `brief.json` with `draft.md`. The editor retitles the
   idea, changes the first heading, then corrects the count from 12 to 17 packets.
2. Read `review.json` and compare `draft.md` with `final.md`. Feedback leaves the
   draft alone. Refining section 1 adds midnight pickup and keeps section 2's
   edited heading and anchor. An invalid metadata slug should fail without
   changing the file. A valid rerun should leave the same bytes.
3. Compare `final.md` and `final.de.md`. The fake translator changes a few words
   and tries to change 17 to 70. The retry protects the count. Look for
   `17 Päckchen`, the original code, both link destinations and the same YAML.
   Separate failure cases check that corrupt retries leave an earlier translation intact.

This checks file handoffs and validation, not translation quality. The walkthrough
uses `--no-postedit`; review real model edits before reusing a draft.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
