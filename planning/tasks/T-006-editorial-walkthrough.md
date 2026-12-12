---
id: T-006-editorial-walkthrough
title: Exercise the offline editorial workflow and protect edits on reruns
status: completed
priority: medium
spec_ref: specs/v0.3.0.md#development-workflow
dependencies: []
updated_at: "2026-12-12T20:55:06Z"
---

# T-006-editorial-walkthrough Exercise the offline editorial workflow and protect edits on reruns

## Description

Add an offline contributor walkthrough for the [development workflow](../../specs/v0.3.0.md#development-workflow).
Exercise the shipped editorial commands with deterministic model replies.

## Acceptance

- Run an original Markdown note through the CLI, including review, revision and translation.
- Check human edits, metadata, code and links across handoffs, invalid output and reruns.
- Reproduce and fix data loss or misleading success with regression coverage.
- Document how to run and inspect the walkthrough without live providers or publication.

## Verification Notes

- Run the offline walkthrough, pytest, mypy and Ruff.

## Implementation Notes

- 2026-12-12T20:55:06Z: verification pass
- 2026-12-12T20:55:06Z: Documented the offline seed-library walkthrough and fixed loss of Markdown, editorial corrections, and protected content during reruns.
