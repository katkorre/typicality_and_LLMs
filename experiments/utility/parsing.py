"""Parsers that read the answer out of a model output."""

import re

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
