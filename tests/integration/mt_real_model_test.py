"""End-to-end check against a real Hugging Face checkpoint.

The unit suite stubs `MTTranslator._load_translator`, so nothing else exercises the real
`transformers` loading and generation path. That blind spot is what let the removal of the
`translation` pipeline task reach runtime unnoticed. This test closes it, but downloads model
weights, so it is opt-in: set `SCRIBAE_REAL_MODEL_TESTS=1` to run it.
"""

from __future__ import annotations

import os

import pytest

from scribae.translate.model_registry import ModelRegistry, ModelSpec
from scribae.translate.mt import MTTranslator
from scribae.translate.pipeline import ToneProfile, TranslationConfig, TranslationPipeline
from scribae.translate.postedit import LLMPostEditor

pytestmark = pytest.mark.skipif(
    not os.environ.get("SCRIBAE_REAL_MODEL_TESTS"),
    reason="downloads model weights; set SCRIBAE_REAL_MODEL_TESTS=1 to run",
)

MARIAN_EN_DE = ModelSpec(
    model_id="Helsinki-NLP/opus-mt-en-de",
    src_lang="en",
    tgt_lang="de",
    backend="marian",
)


@pytest.fixture(autouse=True)
def _unstub_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undo the autouse conftest stub so the real loader runs."""
    monkeypatch.undo()


def _translator() -> MTTranslator:
    return MTTranslator(ModelRegistry(specs=[MARIAN_EN_DE]), device="cpu")


def test_translates_a_batch_with_a_real_marian_model() -> None:
    output = _translator().translate_blocks(["The cat sits on the mat.", "Good morning, world."], "en", "de")

    assert output == ["Die Katze sitzt auf der Matte.", "Guten Morgen, Welt."]


def test_bounded_batches_match_one_block_at_a_time() -> None:
    # Uneven lengths make padding differ between batch sizes; five blocks in batches of two
    # leave a partial final batch, so order across batch boundaries is checked too.
    texts = [
        "The cat sits on the mat.",
        "Good morning, world.",
        "Rain is expected tomorrow in the north of the country.",
        "Thank you.",
        "Please close the window before you leave the office.",
    ]
    registry = ModelRegistry(specs=[MARIAN_EN_DE])
    single = MTTranslator(registry, device="cpu", batch_size=1)
    expected = [single.translate_blocks([text], "en", "de")[0] for text in texts]

    output = MTTranslator(registry, device="cpu", batch_size=2).translate_blocks(texts, "en", "de")

    assert output == expected
    assert output[0] == "Die Katze sitzt auf der Matte."


def test_translates_a_batch_with_the_real_nllb_fallback() -> None:
    # Three blocks in batches of two cross a batch boundary on the multilingual path, where the
    # source language is set on the shared tokenizer and the target is forced per batch.
    mt = MTTranslator(ModelRegistry(specs=[]), device="cpu", batch_size=2)

    output = mt.translate_blocks(
        [
            "The cat sits on the mat.",
            "Good morning, world.",
            "Rain is expected tomorrow in the north of the country.",
        ],
        "en",
        "de",
        allow_pivot=False,
        backend="nllb_only",
    )

    assert output == [
        "Die Katze sitzt auf der Matte.",
        "Guten Morgen, Welt.",
        "Morgen wird im Norden des Landes Regen erwartet.",
    ]


SAMPLE_POST = """---
title: Release notes
---

# Three lessons from 2026

We shipped 12 releases in 2026 and closed 48 issues. Read the [changelog](https://example.com/changelog) for details.

- The build now takes 3 minutes instead of 9.
- Run `uv sync` before testing, then open {config} and `scribae.yaml`.

Steps `a`, `b`, `c`, `d`, `e`, `f`, `g`, `h`, `i`, `j`, `k`, and `l` all ran in order."""


@pytest.mark.parametrize("backend", ["marian_then_nllb", "nllb_only"])
def test_pipeline_keeps_protected_spans_through_real_translation(backend: str) -> None:
    # Machine translation alone, without the LLM post-edit that could repair a mangled token:
    # every protected span must survive the real model. The last paragraph has twelve spans,
    # so two-digit tokens must not collide with one-digit ones on restore.
    registry = ModelRegistry()
    pipeline = TranslationPipeline(
        registry=registry,
        mt=MTTranslator(registry, device="cpu"),
        postedit=LLMPostEditor(create_agent=False),
    )
    cfg = TranslationConfig(
        source_lang="en",
        target_lang="de",
        tone=ToneProfile(),
        allow_pivot_via_en=False,
        mt_backend=backend,
        postedit_enabled=False,
    )

    result = pipeline.translate(SAMPLE_POST, cfg)

    assert result.startswith("---\ntitle: Release notes\n---\n")
    assert "](https://example.com/changelog)" in result
    for span in ["`uv sync`", "{config}", "`scribae.yaml`", "`a`", "`j`", "`k`", "`l`"]:
        assert span in result
    for number in ["12", "2026", "48", "3", "9"]:
        assert number in result
    assert "PROTECTED" not in result
    assert "Release notes" in result and "We shipped" not in result


def test_rejects_a_block_longer_than_the_model_context() -> None:
    too_long = "The quick brown fox jumps over the lazy dog. " * 300

    with pytest.raises(RuntimeError, match="exceeds the model limit of 512"):
        _translator().translate_blocks([too_long], "en", "de")
