# Verification Report

- Task: `T-002-seq2seq-real-models`
- Title: Verify seq2seq path against real models
- Result: pass
- Summary: SCRIBAE_REAL_MODEL_TESTS=1 run of tests/integration/mt_real_model_test.py passes (4 tests) with real MarianMT opus-mt-en-de and NLLB nllb-200-distilled-600M, including bounded batches across batch boundaries.
- Details: Added test_bounded_batches_match_one_block_at_a_time (Marian, 5 blocks in batches of 2 equal one-at-a-time results) and test_translates_a_batch_with_the_real_nllb_fallback (nllb_only, 3 blocks in batches of 2). Mutation check: reversing each batch's output fails the bounded-batch test. No loading gaps found, so mt.py and model_registry.py are unchanged. NLLB peaked at about 3.0 GB RSS on CPU.
- Generated at: 2026-12-12T20:59:28Z
- Spec ref: `specs/v0.3.0.md#translation-backend-migration`
- Artifact: `planning/artifacts/verify/T-002-seq2seq-real-models/20261212T205928Z/plan.md`
- Artifact: `planning/artifacts/verify/T-002-seq2seq-real-models/20261212T205928Z/report.md`
