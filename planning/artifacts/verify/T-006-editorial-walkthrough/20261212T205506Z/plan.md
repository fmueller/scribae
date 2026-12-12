# Verification Plan

- Task: `T-006-editorial-walkthrough`
- Title: Exercise the offline editorial workflow and protect edits on reruns
- Requested result: pass
- Summary: Two offline CLI walkthroughs produced seven byte-identical files each. Invalid metadata and corrupt translations preserved the prior files.
- Details: uv run --offline pytest -q -s tests/integration/editorial_test.py: 5 passed twice. Compared the printed output directories with diff -rq. Full offline pytest: 249 passed, 2 real-model tests skipped. Ruff and strict mypy passed, as did offline locked sync. Tests use mock HTTP responses and tokenizer/model doubles, with no live provider, publication or translation-quality assessment.
