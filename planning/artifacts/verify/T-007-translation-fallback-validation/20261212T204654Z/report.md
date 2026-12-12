# Verification Report

- Task: `T-007-translation-fallback-validation`
- Title: Stop translation fallback to invalid MT drafts
- Result: pass
- Summary: Pipeline falls back only to a validated MT draft and otherwise raises TranslationValidationError; translate exits 3 without writing output. ruff, mypy, pytest (234 passed, 2 skipped) green.
- Details: New tests: translate_pipeline_test::test_postedit_fallback_uses_mt_draft_that_passed_on_retry, ::test_postedit_fallback_rejects_mt_draft_that_failed_validation, translate_cli_test::test_translate_validation_failure_exits_without_writing_output. Mutation check: ignoring the mt_retry validation result makes the retry test fail. No real-model run: the change does not touch the seq2seq path.
- Generated at: 2026-12-12T20:46:54Z
- Spec ref: `specs/v0.3.0.md#translation-output-validation`
- Artifact: `planning/artifacts/verify/T-007-translation-fallback-validation/20261212T204654Z/plan.md`
- Artifact: `planning/artifacts/verify/T-007-translation-fallback-validation/20261212T204654Z/report.md`
