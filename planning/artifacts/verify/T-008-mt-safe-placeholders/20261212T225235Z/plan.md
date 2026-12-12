# Verification Plan

- Task: `T-008-mt-safe-placeholders`
- Title: Use placeholder tokens that MT models preserve
- Requested result: pass
- Summary: Protection tokens are now __PROTECTED_<n>__, matched by their PROTECTED_<n> core. SCRIBAE_REAL_MODEL_TESTS=1 suite passes (6 tests), including the full pipeline without post-edit on marian_then_nllb and nllb_only; scribae translate on a sample post exits 0 with link, code, and numbers intact. ruff, mypy, pytest (235 passed) green.
- Details: Failing first: the new pipeline test failed on both backends with <<<PROTECTED_n>>> (Marian output '< < <PROTECTED_0>>>'), then on Marian alone with __PROTECTED_n__ because Marian drops trailing underscores in long token lists ('__PROTECTED_2_'). Tolerant matching fixed both. Unit regression: test_pipeline_restores_tokens_that_lost_their_trailing_underscores fails before the change. Known leftover: translate adds a blank line after front matter (v0.4.0 pass-through scope).
