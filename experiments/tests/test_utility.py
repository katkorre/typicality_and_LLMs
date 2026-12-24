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


def test_parse_answer_reads_a_choice_inside_a_frame():
    """A frame reads the choice at the start of the first line, after exact and
    first-line parsing fail, and an answer outside every frame stays invalid."""

    def choice(text):
        return parse_choice(text, "AB")

    frames = [r"La respuesta correcta es (\S+)", r"(\S+) = "]
    assert parse_answer('La respuesta correcta es "B". Porque', choice, frames) == (
        "B",
        "framed",
    )
    assert parse_answer('B = "Pilot"', choice, frames) == ("B", "framed")
    assert parse_answer("A\n\nBecause", choice, frames) == ("A", "first_line")
    assert parse_answer("La respuesta correcta es Tigre.", choice, frames) == (
        None,
        "invalid",
    )
    assert parse_answer('B = "Pilot"', choice) == (None, "invalid")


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
    # A later setting matches results recorded without it, and only those.
    later = {"seed": 1, "sets": 5}
    check_settings(directory, later, overwrite=False, additions=("sets",))
    with pytest.raises(ValueError, match="other settings"):
        check_settings(directory, later, overwrite=False)
    record_run(directory, later, overwrite=False)
    with pytest.raises(ValueError, match="other settings"):
        check_settings(directory, {"seed": 1, "sets": 4}, False, additions=("sets",))
    # An unused setting may differ, and the others may not.
    check_settings(directory, {"seed": 1, "sets": 4}, False, unused=("sets",))
    with pytest.raises(ValueError, match="other settings"):
        check_settings(directory, {"seed": 2, "sets": 5}, False, unused=("sets",))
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


def test_wikipedia_sample_keeps_long_articles_only(monkeypatch, tmp_path):
    """The sample reads the creation log of the drawn days, skips the pages that
    are missing, redirects, disambiguation pages or short, and keeps the
    first long ones with their revision. It appends every article to its file
    and resumes from the articles there."""
    from datetime import date

    from utility import wikipedia

    texts = {1: "w " * 600, 2: "w " * 600, 3: "w " * 10, 4: "w " * 600, 5: "w " * 600}
    pages = {
        1: {"length": 5000},
        2: {"length": 5000, "redirect": True},
        3: {"length": 5000},
        4: {"length": 100},
        5: {"length": 5000},
    }

    def api(code, **params):
        assert code == "de"
        if params.get("list") == "logevents":
            entries = [
                {"pageid": n, "title": f"T{n}", "timestamp": params["lestart"]}
                for n in (1, 2, 3, 4, 5)
            ]
            return {"query": {"logevents": entries + [{"pageid": 0}]}}
        if params["prop"] == "info|pageprops":
            ids = map(int, params["pageids"].split("|"))
            return {"query": {"pages": [{"pageid": n} | pages[n] for n in ids]}}
        n = params["pageids"]
        return {
            "query": {
                "pages": [{"revisions": [{"revid": 10 * n}], "extract": texts[n]}]
            }
        }

    monkeypatch.setattr(wikipedia, "api", api)
    monkeypatch.setattr(wikipedia, "DAYS", 1)
    path = tmp_path / "german.jsonl"
    day = date(2025, 1, 1)
    first = wikipedia.sample("german", day, day, 1, 512, 42, path)
    articles = wikipedia.sample("german", day, day, 2, 512, 42, path)
    assert articles[0] == first[0]
    assert sorted(a["pageid"] for a in articles) == [1, 5]
    assert {a["url"] for a in articles} == {
        "https://de.wikipedia.org/w/index.php?oldid=10",
        "https://de.wikipedia.org/w/index.php?oldid=50",
    }
    assert [json.loads(line) for line in path.read_text().splitlines()] == articles
    with pytest.raises(RuntimeError, match="only 2 german articles"):
        wikipedia.sample("german", day, day, 3, 512, 42, path)
