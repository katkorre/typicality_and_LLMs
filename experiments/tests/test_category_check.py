"""Tests of the check of translated against English category names."""

import math

import pandas as pd
import pytest

from conftest import FakeModel


@pytest.fixture
def named_dataset(tmp_path):
    """Spanish members of three translated categories and of animal, whose
    Spanish name equals the English one."""
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "concept": ["clothing", "furniture", "body part", "animal"],
            "spanish": ["Poncho", "Silla", "Mano", "Oso"],
            "typ_es": [0.9, 0.2, 0.5, 0.8],
        },
        index=[9, 13, 18, 30],
    ).to_csv(path)
    return path


def test_both_names_are_asked_and_compared(named_dataset, backend, build):
    """Each member is rated with both names, and the summary compares only the members
    whose name changes."""

    def reply(prompt):
        # The English name changes the rating of Silla only.
        return "2" if '"furniture"' in prompt else "5"

    backend.model = FakeModel(reply=reply)
    check = build("category_check", named_dataset, setting="likert_7")
    check.run()

    results = pd.read_csv(check.directory / "results.csv", index_col="row")
    assert results["category_translated"].tolist() == [
        "ropa",
        "mueble",
        "parte del cuerpo",
        "animal",
    ]
    assert results.loc[13, ["rating_translated", "rating_english"]].tolist() == [5, 2]
    assert (
        '"ropa"' in backend.model.prompts[0]
        and '"clothing"' in backend.model.prompts[1]
    )
    assert all("1 y 7" in prompt for prompt in backend.model.prompts)
    assert backend.model.decodings[0]["temperature"] == 0.0

    summary = pd.read_csv(check.directory / "summary.csv").iloc[0]
    assert summary["members"] == 4 and summary["changed_name"] == 3
    assert summary["same"] == pytest.approx(2 / 3)

    build("category_check", named_dataset, setting="likert_7").run()
    assert backend.loads == 1, "finished results build no model"


def test_yes_no_compares_the_log_odds(named_dataset, backend, build):
    """The yes_no setting scores both names and counts the members whose more likely
    answer flips."""

    def logprobs(prompt, answers):
        flip = "furniture" in prompt
        return [math.log(0.2 if flip else 0.8), math.log(0.8 if flip else 0.2)]

    backend.model = FakeModel(logprobs=logprobs)
    check = build("category_check", named_dataset, setting="yes_no")
    check.run()
    results = pd.read_csv(check.directory / "results.csv", index_col="row")
    assert results.loc[13, "logp_yes_english"] == pytest.approx(math.log(0.2))
    summary = pd.read_csv(check.directory / "summary.csv").iloc[0]
    assert summary["flipped"] == pytest.approx(1 / 3)
    assert check.directory.parts[-3:] == ("yes_no", "llama", "spanish")


def test_missing_answers_count_as_neither_same_nor_flipped(dataset, build):
    """An unparsed rating or a missing log-probability is left out of the comparison."""
    df = pd.DataFrame(
        {
            "concept": ["a", "b", "c"],
            "category_translated": ["x", "y", "z"],
            "typ_es": [0.1, 0.5, 0.9],
            "rating_translated": [5, math.nan, 6],
            "rating_english": [5, math.nan, 4],
            "logp_yes_translated": [-0.1, -0.1, math.nan],
            "logp_no_translated": [-3.0, -3.0, -3.0],
            "logp_yes_english": [-0.1, -3.0, -0.1],
            "logp_no_english": [-3.0, -0.1, -3.0],
        }
    )
    rated = build("category_check", dataset, setting="likert_7").summarize(df)
    assert rated["scored_translated"] == 2
    assert rated["same"] == pytest.approx(1 / 2)
    scored = build("category_check", dataset, setting="yes_no").summarize(df)
    assert scored["flipped"] == pytest.approx(1 / 2)
