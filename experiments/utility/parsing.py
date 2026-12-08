"""Parsers that read the answer out of a model output."""

import re
from collections.abc import Callable, Iterable
from typing import Any

# One to three words. A word starts with a letter or digit and may hold
# hyphens, apostrophes, ampersands and periods, as in ``No. 2`` or ``M&M's``.
WORD = r"[^\W_](?:[^\W_]|['&.-])*"
COMPOUND = rf"{WORD}(?: {WORD}){{0,2}}"
# A compound, optionally after a label such as the category name and a colon.
LABELLED_COMPOUND = re.compile(rf"(?:{COMPOUND}: *)?({COMPOUND})")


def parse_choice(text: str, choices: str | list[str]) -> str | None:
    """Return the choice that ``text`` consists of, or None.

    Punctuation, markdown and white space may surround the choice, so ``A``,
    `` 5.`` and ``**B**`` parse. Any other text does not parse, which keeps a
    restated scale such as ``1 to 7: 5`` from reading as a choice.
    """
    pattern = "|".join(map(re.escape, choices))
    match = re.fullmatch(rf"\W*({pattern})\W*", text)
    return match.group(1) if match else None


def parse_number(text: str, low: float, high: float) -> float | None:
    """Return the number that ``text`` consists of, between ``low`` and ``high``,
    or None.

    A decimal point or a decimal comma parses, so ``0.85``, ``0,85`` and ``.5``
    read as numbers. Punctuation, markdown and white space may surround the
    number, as with ``parse_choice``. A sign, any other text or a number out
    of range does not parse.
    """
    match = re.fullmatch(r"[^\w.,+-]*(\d+(?:[.,]\d*)?|[.,]\d+)\W*", text)
    if not match:
        return None
    number = float(match.group(1).replace(",", "."))
    return number if low <= number <= high else None


#: How an answer parses: as a whole, on its first line only, inside a frame of
#: its model, or not at all.
PARSE_STATUSES = ("exact", "first_line", "framed", "invalid")


def parse_answer(
    text: str, parse: Callable[[str], Any], frames: Iterable[str] = ()
) -> tuple[Any, str]:
    """Return the value that ``parse`` reads from ``text`` and its status.

    The status is ``exact`` when the whole text parses. It is ``first_line``
    when only the first line parses, as when a model follows its answer with
    an explanation on later lines. The strict parsers reject such an answer
    although it holds a valid value. It is ``framed`` when a regular
    expression of ``frames`` matches the start of the first line and its first
    group parses, as when a model writes ``The answer is "A".`` Otherwise the
    status is ``invalid`` and the value is None, since the model gave no valid
    answer.
    """
    value = parse(text)
    if value is not None:
        return value, "exact"
    lines = text.strip().splitlines()
    first = lines[0] if lines else ""
    value = parse(first) if lines else None
    if value is not None:
        return value, "first_line"
    for frame in frames:
        match = re.match(frame, first)
        value = parse(match.group(1)) if match else None
        if value is not None:
            return value, "framed"
    return None, "invalid"


def normalize_word(token: str) -> str:
    """Keep the letters, digits and inner hyphens of a word, lowercased."""
    return "".join(ch for ch in token if ch.isalnum() or ch == "-").strip("-").lower()


def parse_word(text: str) -> str:
    """Return the word or compound that answers a Scattergories category.

    When the first line of the output holds one to three words and nothing
    else, the answer is that whole line, so ``Ice cream`` reads as
    ``ice cream`` and ``Queen Mary 2`` as ``queen mary 2``. A label before a
    colon is dropped, so ``fruit: Fuji`` reads as ``fuji``. Otherwise the
    answer is the first word of the output, and tokens without a letter or
    digit, such as an opening quote, are skipped. Each word keeps its
    letters, digits and inner hyphens, so ``T-shirt.`` reads as ``t-shirt``,
    as in the gold members.
    """
    lines = text.strip().splitlines() or [""]
    line = " ".join(lines[0].strip().strip("\"'").split())
    match = LABELLED_COMPOUND.fullmatch(line)
    if match:
        tokens = match.group(1).split()
    else:
        tokens = [next((t for t in text.split() if normalize_word(t)), "")]
    return " ".join(w for w in map(normalize_word, tokens) if w)
