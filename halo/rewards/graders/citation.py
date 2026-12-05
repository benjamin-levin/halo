"""Grounded answering with a verbatim citation: the completion ends with

    Answer: <short answer>
    Evidence: [P<k>] "<span copied verbatim from paragraph P<k> of the prompt's document>"

and scores half for the answer (SQuAD-normalized exact match against any reference answer) and half for the
citation (the quote is a verbatim substring of the paragraph it names and contains a reference answer). Anything after
the evidence line, a missing or malformed template, an unknown tag, a quote not found in the cited paragraph, or a
quote outside [8, 400] characters scores 0 for that part; no template at all scores 0. The document's paragraphs are
read off the prompt: one per line, each line starting with its tag ``[P<k>] ``. The row's answer column holds the
reference answers joined by ``|||``."""

import re
import string
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from halo.rewards.terms import RewardTerm

ANSWER_SEPARATOR = "|||"
QUOTE_CHARS = (8, 400)
_TEMPLATE = re.compile(
    r'Answer:[ \t]*(?P<answer>[^\n]*?)[ \t]*\n\s*Evidence:[ \t]*\[P(?P<tag>\d+)\][ \t]*"(?P<quote>[^\n]*)"[ \t]*\Z'
)
_PARAGRAPH = re.compile(r"^\[P(\d+)\] (.*)$", re.MULTILINE)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True, kw_only=True)
class CitationTerm(RewardTerm):
    """Answer plus a verbatim, correctly tagged supporting quote, in the template above."""

    source: ClassVar[str] = "citation"

    name: str = "citation"

    @property
    def reads_answer(self) -> bool:
        return True


def normalize(text: str) -> str:
    """SQuAD's answer normalization: lowercase, no punctuation, no articles, single spaces."""
    return " ".join(_ARTICLES.sub(" ", str(text).lower().translate(_PUNCTUATION)).split())


def _text(item: Any) -> str:
    """A completion or prompt as text: a chat's last message content, or the string itself."""
    if isinstance(item, list):
        return str(item[-1].get("content", "")) if item else ""
    return str(item)


def _prompt_text(prompt: Any) -> str:
    """The user turn that holds the document (a chat's last user message)."""
    if isinstance(prompt, list):
        users = [m for m in prompt if isinstance(m, dict) and m.get("role") == "user"]
        return str((users or prompt)[-1].get("content", ""))
    return str(prompt)


def paragraphs(prompt: Any) -> dict[int, str]:
    return {int(tag): body for tag, body in _PARAGRAPH.findall(_prompt_text(prompt))}


def citation_score(completion: Any, prompt: Any, answer: Any) -> float:
    match = _TEMPLATE.search(_text(completion).strip())
    if match is None:
        return 0.0
    golds = [normalize(a) for a in str(answer).split(ANSWER_SEPARATOR) if normalize(a)]
    if not golds:
        return 0.0
    answered = normalize(match["answer"]) in golds
    quote = match["quote"]
    paragraph = paragraphs(prompt).get(int(match["tag"]))
    cited = (
        paragraph is not None
        and QUOTE_CHARS[0] <= len(quote) <= QUOTE_CHARS[1]
        and quote in paragraph
        and any(gold in normalize(quote) for gold in golds)
    )
    return 0.5 * answered + 0.5 * cited


def citation_reward(
    prompts: Sequence[Any], completions: Sequence[Any], answer: Sequence[Any], **kwargs: Any
) -> list[float]:
    return [citation_score(c, p, a) for p, c, a in zip(prompts, completions, answer, strict=True)]
