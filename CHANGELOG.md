# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.3.0 - 2026-12-13

A maintenance release that makes `translate` work again and stops Scribae from overwriting
your edits. If you use `translate`, upgrade: with current dependencies, 0.2.0 crashes as
soon as it starts translating. If you run `meta` or `refine` on drafts you have edited,
upgrade too: 0.2.0 could replace parts of them.

### Fixed

- `translate` works again. Newer versions of the Hugging Face library it depends on removed
  a feature 0.2.0 relied on, so translation crashed on fresh installs.
- `translate` keeps links, inline code, and `{placeholders}` exactly as they were. Before,
  links could disappear from the translated text.
- `translate` no longer writes a broken translation without telling you. If a paragraph
  loses a link, number, or placeholder and Scribae cannot repair it, the command names the
  paragraph, writes nothing, and exits with code 3.
- `translate` no longer cuts off the end of a very long paragraph without telling you. It
  stops with an error instead; split the paragraph and run it again.
- `translate` uses a steady amount of memory, so long documents no longer risk running out
  of memory.
- `meta --format frontmatter --out draft.md` updates the draft's front matter and keeps the
  article. Before, it replaced the whole draft with the metadata. `--format json` or `both`
  now refuses to write over the draft.
- `refine --section` changes only the sections you ask for. The other sections, including
  headings you edited by hand, stay exactly as they were, and nested lists and indented code
  keep their indentation.
- `write`, `refine`, and `translate` no longer mistake a `#` line inside a code block for a
  heading, and leave code blocks of every fence style untouched.
- `translate` keeps relative links such as `[form](./seeds.md)` and front matter closed with
  more than three dashes.
- `--quiet` silences output again.
- A note whose front matter `title` is a number, list, or empty now gets its title from
  `name` or from the file name.

### Changed

- Scribae supports Python 3.10 to 3.13.

### Upgrade notes

- If a script calls `scribae translate`, treat exit code 3 as "translation rejected, no file
  written" and exit code 4 as a model error, such as a paragraph too long for the model.
- Translation now requires `transformers` 5.5 or newer. Installing the `translation` extra
  takes care of this.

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
