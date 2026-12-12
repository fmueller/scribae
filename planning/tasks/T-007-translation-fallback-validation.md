---
id: T-007-translation-fallback-validation
title: Stop translation fallback to invalid MT drafts
status: completed
priority: high
spec_ref: specs/v0.3.0.md#translation-output-validation
dependencies: []
updated_at: "2026-12-12T20:46:54Z"
---

# T-007-translation-fallback-validation Stop translation fallback to invalid MT drafts

## Description

Implements [Translation Output Validation](../../specs/v0.3.0.md#translation-output-validation).
`TranslationPipeline._translate_block` ignored the result of the `mt_retry` validation and,
when post-edit validation failed, returned the MT draft even if that draft had failed
validation too. A block missing placeholders, numbers, or links could therefore reach the
output silently.

## Acceptance

- When post-edit output fails validation and the MT draft passed (first attempt or retry), the
  pipeline returns the MT draft, as before.
- When both the post-edit output and the MT draft fail validation, the pipeline raises
  `TranslationValidationError` naming the block index and failed checks.
- `scribae translate` reports that error and exits with code 3 without writing the output file.
- `uv run pytest`, `uv run mypy`, and `uv run ruff check` pass.

## Verification Notes

- [Verification report](../artifacts/verify/T-007-translation-fallback-validation/20261212T204654Z/report.json)
  records the new pipeline and CLI regression tests, a mutation check of the retry path, and
  passing checks. No real-model run: the change does not touch the seq2seq path.

## Implementation Notes

- 2026-12-12T20:46:54Z: verification pass
