# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.3.0 - 2026-12-12

### Changed

- `translate` loads translation models directly and now requires `transformers` 5.5 or newer.
  Scribae 0.2.0 failed at runtime on `transformers` 5, which removed the translation pipeline
  it relied on.
- `translate` processes blocks in batches of 8, so memory use no longer grows with document
  length.
- `feedback` removes emoji with the `emoji` library, a new dependency.
- Package metadata lists only the supported Python versions, 3.10 to 3.13.

### Fixed

- `translate` stops with an error naming the model limit when a block is too long for the
  model, instead of silently dropping the end of the block. Split long blocks before
  translating.
- `translate` keeps links, inline code, and `{placeholders}` intact. The translation models
  used to garble the markers that stand in for them, which dropped links from the output.
- `translate` no longer writes a translation that lost placeholders, numbers, or links. When
  no candidate passes these checks, it reports the block and exits with code 3 without
  writing output.
- Notes whose front matter `title` is a number, list, or blank now take their title from
  `name` or the file name.
- `--quiet` takes effect again with typer 0.27 and newer.
- Scribae no longer changes the process's `OPENAI_*` environment variables while setting up a
  model.
- Building from source no longer fails with "Cannot import packaging.licenses".

## 0.2.0 - 2026-02-18

### Added

- `feedback` command for reviewing drafts against SEO briefs without rewriting
  - Outputs structured reports (Markdown, JSON, or both) with issues, strengths, and actionable checklist
  - Supports `--section` to limit review to specific outline sections
  - Supports `--focus` to narrow review scope (seo, structure, clarity, style, evidence)
  - Optional `--note` for grounding feedback with source material
- `refine` command for improving draft quality against an SEO brief without fully rewriting content
- `--seed` and `--top-p` CLI options for all LLM commands (`idea`, `brief`, `write`, `feedback`, `refine`, `meta`) to control output reproducibility
- `--postedit-seed` and `--postedit-top-p` CLI options for the `translate` command's LLM post-edit pass

### Changed

- Switched language detection to `lingua-language-detector` for faster and more robust language checks

## 0.1.0 - 2025-12-29

### Added

- Human-in-the-loop workflow leveraging LLMs to generate content
- CLI setup with common ergonomics
- `idea` command for brainstorming ideas from a note using LLMs
- `brief` command for generating structured content briefs from notes using LLMs
- `write` command for creating SEO-optimized content from briefs and notes with FAQ support
- `meta` command for generating metadata/frontmatter for content files
- `translate` command with two-pass translation process
    - MarianMT and NLLB offline translation models
    - Optional LLM post-editing for improved fluency
    - Glossary support for consistent terminology
    - Pivot translation through English when direct pairs are unavailable
- Support for `project.yaml` configuration files
- Support for OpenAI-compatible API endpoints to call LLMs
