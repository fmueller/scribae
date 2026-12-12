from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from datetime import datetime

from markdown_it import MarkdownIt

Reporter = Callable[[str], None] | None


def slugify(value: str) -> str:
    lowered = value.lower()
    return re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")


def sanitize_section(body: str) -> str:
    """Keep model headings from shifting the brief's numbered sections."""
    lines = [
        line if in_code else re.sub(r"^ {0,3}#{1,6}(?:[ \t]+|$)", "", line) for line, in_code in markdown_lines(body)
    ]
    text = "\n".join(lines).strip("\n")
    return text or "(no content generated)"


def markdown_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Use Markdown source ranges to flag code without reformatting the original lines."""
    code_lines: set[int] = set()
    for token in MarkdownIt().disable("inline").parse(text):
        if token.type in {"fence", "code_block"} and token.map:
            code_lines.update(range(*token.map))
    for index, line in enumerate(text.splitlines()):
        yield line, index in code_lines


def report(reporter: Reporter, message: str) -> None:
    if reporter:
        reporter(message)


def current_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


__all__ = ["Reporter", "current_timestamp", "markdown_lines", "report", "sanitize_section", "slugify"]
