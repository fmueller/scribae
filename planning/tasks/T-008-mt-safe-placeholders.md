---
id: T-008-mt-safe-placeholders
title: Use placeholder tokens that MT models preserve
status: completed
priority: high
spec_ref: specs/v0.3.0.md#translation-output-validation
dependencies: []
updated_at: "2026-12-12T22:52:35Z"
---

# T-008-mt-safe-placeholders Use placeholder tokens that MT models preserve

## Description

Implements [Translation Output Validation](../../specs/v0.3.0.md#translation-output-validation).
Protected spans (URLs, inline code, `{placeholders}`, and numbers on retry) were replaced by
`<<<PROTECTED_n>>>` tokens that the real Marian model rewrote, for example to
`< < <PROTECTED_0>>>`. Restoring them failed, so after T-006 any paragraph with a link failed
with exit code 3, and before T-006 it was written out corrupted.

## Acceptance

- Protection tokens use the `__PROTECTED_<n>__` form and are restored and validated by their
  `PROTECTED_<n>` core, tolerating added or dropped underscores, without confusing 1 and 10,
  and each must appear exactly once.
- A real-model pipeline test translates a post with a link, inline code, a placeholder,
  numbers, and twelve spans in one paragraph, without post-edit, on `marian_then_nllb` and
  `nllb_only`, and every span survives.
- `uv run pytest`, `uv run mypy`, and `uv run ruff check` pass.

## Verification Notes

- [Verification report](../artifacts/verify/T-008-mt-safe-placeholders/20261212T225235Z/report.json)
  records the failing-first real-model runs, the passing suite on both backends, and the
  end-to-end `scribae translate` run.

## Implementation Notes

- 2026-12-12T22:52:35Z: verification pass
