"""Run with pytest -s to follow the files through the CLI without a provider."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import frontmatter
import httpx2 as httpx
import pytest
from pydantic_ai.providers.openai import OpenAIProvider
from typer.testing import CliRunner

from scribae.main import app
from scribae.translate.mt import LoadedTranslator, MTTranslator
from tests.mt_fakes import FakeModel, FakeTokenizer

NOTE = Path(__file__).parents[1] / "fixtures" / "seed-library.md"
LINK = "[ledger](https://example.org/seeds)"
BRIEF = {
    "primary_keyword": "seed library",
    "secondary_keywords": ["seed packets"],
    "search_intent": "informational",
    "audience": "volunteer librarians",
    "angle": "Collect seeds after closing time",
    "title": "Start a seed library",
    "h1": "Start a seed library after hours",
    "outline": ["Choose a locker", "Count packets", "Label seeds", "Record loans", "Collect returns", "Restock"],
    "faq": [
        {"question": "Where is the locker?", "answer": "By the side entrance."},
        {"question": "Who can borrow?", "answer": "Anyone with a library card."},
    ],
    "meta_description": "Make seeds available to readers who work nights.",
}
FEEDBACK = {
    "summary": {"issues": ["The pickup time is unclear."], "strengths": ["Clear labels."]},
    "brief_alignment": {
        "intent": "Explains how to lend seeds",
        "outline_covered": BRIEF["outline"],
        "outline_missing": [],
        "keywords_covered": ["seed library"],
        "keywords_missing": [],
        "faq_covered": [],
        "faq_missing": [],
    },
    "section_notes": [],
    "evidence_gaps": [],
    "findings": [],
    "checklist": ["Mention midnight pickup."],
}
META = {
    "title": "Borrow seeds",
    "slug": "borrow-seeds",
    "excerpt": "Find a packet after the reading room closes.",
    "tags": ["gardening"],
    "language": "en",
}


def _stub_translation(monkeypatch: pytest.MonkeyPatch, decode: Callable[[str], str]) -> None:
    def load(mt: MTTranslator, model_id: str) -> LoadedTranslator:
        return LoadedTranslator(tokenizer=FakeTokenizer(decode=decode), model=FakeModel())

    monkeypatch.setattr(MTTranslator, "_load_translator", load)


def test_editorial_walkthrough(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_BASE", "https://offline.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setattr("scribae.language._default_language_detector", lambda: lambda text: "en")
    print(f"\nEditorial files: {tmp_path}")
    runner = CliRunner()

    def run(command: str, *replies: object, error: str | None = None) -> str:
        print(f"scribae {command}")
        prompts: list[str] = []

        def respond(request: httpx.Request) -> httpx.Response:
            assert request.url == "https://offline.invalid/v1/chat/completions"
            payload = json.loads(request.content)
            reply = replies[0] if len(replies) == 1 else replies[len(prompts)]
            prompts.append(payload["messages"][-1]["content"])
            message = {"role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}
            return httpx.Response(
                200,
                json={
                    "id": "offline",
                    "created": 1,
                    "model": payload["model"],
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                },
            )

        def provider(base_url: str, api_key: str) -> OpenAIProvider:
            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            return OpenAIProvider(base_url=base_url, api_key=api_key, http_client=client)

        monkeypatch.setattr("scribae.llm.OpenAIProvider", provider)
        result = runner.invoke(app, command.split(), catch_exceptions=False)
        if error:
            assert result.exit_code == 2, result.output
            assert error in result.stderr
            assert "Wrote" not in result.output
            print(f"  Expected rejection: {error}")
        else:
            assert result.exit_code == 0, result.output
        return "\n".join(prompts)

    note = NOTE.read_text()
    Path("note.md").write_text(note)
    code = note[note.index("```python") :].rstrip()
    idea = {"id": "locker", "title": "Share seeds", "description": "Offer a locker service.", "why": "Reach readers."}
    assert "blue locker" in run("idea --note note.md --out ideas.json", {"ideas": [idea]})

    ideas = Path("ideas.json")
    edited = json.loads(ideas.read_text())
    edited["ideas"][0]["title"] = "Seeds for night workers"
    ideas.write_text(json.dumps(edited))
    prompt = run("brief --note note.md --ideas ideas.json --idea locker --out brief.json", BRIEF)
    assert "Seeds for night workers" in prompt

    brief = Path("brief.json")
    brief.write_text(brief.read_text().replace("Choose a locker", "Find the blue locker"))
    example = "    print('seeds')"
    prompt = run(
        "write --note note.md --brief brief.json --out draft.md",
        f"{example}\n\nUse the side entrance.\n\n{code}",
        f"Check the {LINK} for 12 packets.",
        "Label each variety.\n\n## Extra labels\n\nKeep a spare.",
        "Use the [form](./seeds.md).",
        "Accept dry seeds.",
        "Restock the locker weekly.",
    )
    assert "Find the blue locker" in prompt
    draft = Path("draft.md")
    generated = draft.read_text()
    assert code in generated
    assert example in generated
    assert "Extra labels" in generated and "## Extra labels" not in generated
    corrected = generated.replace("12 packets", "17 packets").replace("## Count packets", "## Our count {#audit}")
    draft.write_text(corrected)
    prompt = run("feedback --body draft.md --brief brief.json --format json --out review.json", FEEDBACK)
    assert "17 packets" in prompt
    assert json.dumps(code)[1:-1] in prompt
    assert example in prompt
    assert draft.read_text() == corrected

    prompt = run(
        "refine --in draft.md --brief brief.json --feedback review.json --apply-feedback --section 1..1 --out final.md",
        f"{example}\n\nUse the side entrance at midnight.\n\n{code}",
    )
    assert "Mention midnight pickup" in prompt
    current = prompt.split("[CURRENT DRAFT]")[1].split("[SOURCE EXCERPTS]")[0]
    assert "Use the side entrance." in current and code in current and example in current
    final = Path("final.md")
    body = final.read_text()
    assert body == corrected.replace("entrance.", "entrance at midnight.")

    final.write_text("---\ntitle: Night desk\neditor: Jo\ntags: [beans]\n---\n\n" + body)
    meta = "meta --body final.md --brief brief.json --format frontmatter --out final.md"
    assert "17 packets" in run(meta, META)
    post = frontmatter.load(final)
    assert post.content == body.strip()
    assert (post["title"], post["tags"], post["editor"]) == ("Night desk", ["beans"], "Jo")
    assert post["slug"]
    good = final.read_bytes()
    run(meta, {**META, "slug": "invalid slug!"}, error="ArticleMeta")
    assert final.read_bytes() == good
    run(meta, META)
    assert final.read_bytes() == good

    def translate(text: str) -> str:
        # An incorrect count should trigger a retry with the number protected.
        return (
            text.replace("17", "70")
            .replace("packets", "Päckchen")
            .replace("midnight", "Mitternacht")
            .replace("seeds", "Samen")
        )

    _stub_translation(monkeypatch, translate)
    run("translate --src en --tgt de --no-postedit --in final.md --out final.de.md")
    translated = frontmatter.load("final.de.md")
    assert translated.metadata == post.metadata
    assert "\n---\n\n## Find" in Path("final.de.md").read_text()
    assert "17 Päckchen" in translated.content and "Mitternacht" in translated.content
    assert code in translated.content and LINK in translated.content
    assert example in translated.content
    assert "[form](./seeds.md)" in translated.content
    assert final.read_bytes() == good
    assert Path("note.md").read_text() == note


@pytest.mark.parametrize(
    ("source", "bad_output"),
    [
        (f"Check the {LINK}.", "Link fehlt"),
        (f"Check the {LINK}.", "Siehe Liste<<<PROTECTED_0>>>."),
        ("Check the locker.", "   "),
        ("Use `ledger`.", "<<<PROTECTED_0>>> <<<PROTECTED_0>>>"),
    ],
)
def test_translate_rejects_corrupt_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, bad_output: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("scribae.translate_cli.detect_language", lambda text: "en")
    Path("draft.md").write_text(source)
    out = Path("draft.de.md")
    out.write_text("Handgeprüfte Fassung")

    _stub_translation(monkeypatch, lambda _: bad_output)
    result = CliRunner().invoke(
        app, ["translate", "--src", "en", "--tgt", "de", "--no-postedit", "--in", "draft.md", "--out", "draft.de.md"]
    )
    assert result.exit_code == 4, result.output
    assert "validation failed" in result.stderr
    assert "Wrote translation" not in result.output
    assert out.read_text() == "Handgeprüfte Fassung"
