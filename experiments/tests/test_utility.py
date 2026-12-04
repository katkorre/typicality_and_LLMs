import json

import pytest

from configurations.base import LLAMA
from utility.dataset import load_members
from utility.parsing import parse_answer, parse_choice, parse_number, parse_word
from utility.records import check_settings, record_run, run_dir


def test_load_members_keeps_the_dataset_rows_of_a_language(dataset):
    """Members keep their dataset rows and columns, without blanks, and limit keeps the
    first categories."""
    members = load_members(str(dataset), "spanish")
    assert members.index.tolist() == [9, 13, 18]
    assert members.index.name == "row"
    assert members["spanish"].tolist() == ["Poncho", "Silla", "Mano"]
    assert "english" in members and members["typ_es"][9] == 0.9466666666666667
    assert load_members(str(dataset), "spanish", limit=2).index.tolist() == [9, 13]


def test_parse_choice_accepts_only_a_lone_choice():
    """A choice parses only when it stands alone, possibly with punctuation or markdown
    around it."""
    for text, choice in {"5": "5", " 5.": "5", "**6**": "6", '"3"': "3"}.items():
        assert parse_choice(text, "1234567") == choice
    for text in ("1 to 7: 5", "17", "Rating: 4", "8", ""):
        assert parse_choice(text, "1234567") is None
    assert parse_choice("A", "AB") == "A" and parse_choice(" **B**.", "AB") == "B"
    assert parse_choice("A or B", "AB") is None and parse_choice("AB", "AB") is None
    assert parse_choice("Sí", ["Sí", "No"]) == "Sí"


def test_parse_number_accepts_a_lone_number_in_range():
    """A number with a decimal point or comma parses, and a sign, text or a number out
    of range does not."""
    for text, number in [("0.85", 0.85), ("0,85", 0.85), (" **.5**.", 0.5), ("1", 1)]:
        assert parse_number(text, 0, 1) == number
    for text in ["-0.2", "1.5", "0.8 (typical)", "about 0.8", "", "0..8"]:
        assert parse_number(text, 0, 1) is None


def test_parse_answer_tells_parser_errors_from_generation_errors():
    """A whole answer parses exactly, an answer followed by an explanation parses on
    its first line, and an answer without a valid first line is invalid."""

    def likert(text):
        return parse_choice(text, [str(n) for n in range(1, 8)])

    assert parse_answer("5\n", likert) == ("5", "exact")
    assert parse_answer('5\n\nDie Kategorie "Beruf" um', likert) == ("5", "first_line")
    assert parse_answer("No puedo responder a esa pregunta.", likert) == (
        None,
        "invalid",
    )
    assert parse_answer("8\n\nToo high", likert) == (None, "invalid")
    assert parse_answer("", likert) == (None, "invalid")


def test_the_record_keeps_settings_and_runs(tmp_path):
    """The record refuses other settings unless overwritten, and an overwrite restarts
    the runs."""
    directory = run_dir(str(tmp_path), LLAMA, "spanish")
    assert directory == tmp_path / "llama" / "spanish"
    record_run(directory, {"seed": 1}, overwrite=False)
    (directory / "results.csv").write_text("row\n")
    check_settings(directory, {"seed": 1}, overwrite=False)
    with pytest.raises(ValueError, match="other settings"):
        check_settings(directory, {"seed": 2}, overwrite=False)
    check_settings(directory, {"seed": 2}, overwrite=True)
    record_run(directory, {"seed": 1}, overwrite=False)
    record_run(directory, {"seed": 2}, overwrite=True)
    metadata = json.loads((directory / "metadata.json").read_text())
    assert metadata["settings"] == {"seed": 2}
    assert [run["overwrite"] for run in metadata["runs"]] == [True]


def test_parse_word_reads_the_first_word():
    """A Scattergories answer reads as its first word, without quotes or punctuation."""
    assert parse_word("Cat.") == "cat"
    assert parse_word('"Bär" ist ein Tier') == "bär"
    assert parse_word("t-shirt") == "t-shirt"
    assert parse_word("  ") == ""
    assert parse_word('" cat') == "cat"


def test_parse_word_keeps_a_compound_on_the_first_line():
    """A compound alone on the first line, or after a label, reads as one answer."""
    assert parse_word("Ice cream") == "ice cream"
    assert parse_word("Ice cream scoop") == "ice cream scoop"
    assert parse_word('"Toaster oven"') == "toaster oven"
    assert parse_word("Zig Zag\n\nI am at 1545 points.") == "zig zag"
    assert parse_word("Xenopus is an insect.") == "xenopus"
    assert parse_word("Ivory soap is used, so I choose Irrigator") == "ivory"
    assert parse_word("fruit: Fuji") == "fuji"
    assert parse_word("Werkzeug: Wasserwaage") == "wasserwaage"
    assert parse_word("Comb\n\nScore: 10 points") == "comb"


def test_parse_word_keeps_digits_hyphens_and_trailing_periods():
    """An answer keeps its digits and inner hyphens, and drops trailing periods."""
    assert parse_word("Queen Mary 2") == "queen mary 2"
    assert parse_word("MP3 player") == "mp3 player"
    assert parse_word("Board game.") == "board game"
    assert parse_word("No. 2 pencil") == "no 2 pencil"
    assert parse_word("Peanut M&M's") == "peanut mms"
    assert parse_word("U-Boot") == "u-boot"
    assert parse_word("X-ray machine") == "x-ray machine"
    assert parse_word("Yo-yo is a toy I like a lot.") == "yo-yo"
