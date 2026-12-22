"""Tests of experiment 1, rating, in its four settings."""

import json
import math

import pandas as pd
import pytest
from cinnamon.registry import Registry

from conftest import FakeModel


def test_rating_decodes_greedily_and_resumes_without_rescoring(dataset, backend, build):
    """Rating decodes greedily, stores the raw answers, resumes, and refuses other
    settings unless overwritten."""
    backend.model = FakeModel(reply=lambda p: "nope" if "Mano" in p else " 6.")
    rating = build("rating", dataset, setting="likert_7")
    rating.run()
    results = pd.read_csv(
        rating.directory / "results.csv", index_col="row", dtype={"response": str}
    )
    assert results.index.tolist() == [9, 13, 18]
    assert results["english"].tolist() == ["poncho", "chair", "hand"]
    assert results["rating"].tolist()[:2] == [6, 6] and math.isnan(
        results["rating"][18]
    )
    assert results["response"].tolist() == [" 6.", " 6.", "nope"]
    assert backend.model.decodings[0] == {
        "max_new_tokens": 10,
        "temperature": 0.0,
        "top_p": 0.9,
    }
    assert "«ropa»" in backend.model.prompts[0]
    assert "«parte del cuerpo»" in backend.model.prompts[2]

    build("rating", dataset, setting="likert_7").run()
    assert backend.loads == 1, "finished results build no model"
    with pytest.raises(ValueError, match="other settings"):
        build("rating", dataset, setting="likert_7", limit=2).run()

    build("rating", dataset, setting="likert_7", limit=2, overwrite=True).run()
    metadata = json.loads((rating.directory / "metadata.json").read_text())
    assert metadata["settings"]["limit"] == 2
    assert metadata["settings"]["model"] == "llama"
    assert metadata["settings"]["model_name"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert metadata["settings"]["category_names"]["clothing"] == "ropa"
    assert metadata["settings"]["setting"] == "likert_7"
    assert [run["overwrite"] for run in metadata["runs"]] == [True]
    assert rating.directory.parts[-3:] == ("likert_7", "llama", "spanish")


@pytest.mark.parametrize(
    "setting, replies, ratings",
    [
        ("likert_5", ["4", "6", "**5**"], [4, None, 5]),
        ("continuous", ["0,85", "1.5", " .5."], [0.85, None, 0.5]),
    ],
)
def test_each_scale_parses_its_own_range(
    dataset, backend, build, setting, replies, ratings
):
    """The 1 to 5 and the continuous settings ask their own prompt, and parse only the
    answers on their scale."""
    answers = dict(zip(["Poncho", "Silla", "Mano"], replies))
    reply = lambda prompt: next(a for m, a in answers.items() if m in prompt)  # noqa: E731
    backend.model = FakeModel(reply=reply)
    rating = build("rating", dataset, setting=setting)
    rating.run()
    results = pd.read_csv(rating.directory / "results.csv", index_col="row")
    assert [None if math.isnan(r) else r for r in results["rating"]] == ratings
    assert results["scored"].all()
    scale = "1 y 5" if setting == "likert_5" else "0 y 1"
    assert all(scale in prompt for prompt in backend.model.prompts)


def test_yes_no_stores_probabilities_and_log_probabilities(dataset, backend, build):
    """The yes_no setting stores both probabilities and log-probabilities, and a
    missing answer is final."""

    def logprobs(prompt, answers):
        assert answers == [["Sí", "Si"], ["No"]]
        return [math.log(0.9), math.log(0.05)] if "Poncho" in prompt else [-1, math.nan]

    backend.model = FakeModel(logprobs=logprobs)
    rating = build("rating", dataset, setting="yes_no")
    rating.run()
    results = pd.read_csv(rating.directory / "results.csv", index_col="row")
    assert results["p_yes"][9] == pytest.approx(0.9)
    assert results["logp_no"][9] == pytest.approx(math.log(0.05))
    assert math.isnan(results["p_no"][13]) and results["scored"].all()
    assert "Sí o No" in backend.model.prompts[0]
    assert not backend.model.decodings, "yes_no generates nothing"

    build("rating", dataset, setting="yes_no").run()
    assert backend.loads == 1, "a missing answer is final"


def test_an_english_prompt_keeps_the_members_in_their_language(dataset, backend, build):
    """An English prompt names the category in English and the member in Spanish, scores
    Yes and No, and leaves the native results alone."""
    build("rating", dataset, setting="likert_7").run()
    rating = build("rating", dataset, setting="likert_7", prompt_language="english")
    rating.run()
    assert backend.model.prompts[3] == (
        "You are a cognitive psychology expert.\n"
        'Rate how typical the item "Poncho" is of the category "clothing".\n'
        'Respond with ONLY one integer from 1 to 7, where 1 means "not typical at all" '
        'and 7 means "extremely typical".'
    )
    parts = ("english_prompt", "likert_7", "llama", "spanish")
    assert rating.directory.parts[-4:] == parts
    metadata = json.loads((rating.directory / "metadata.json").read_text())
    assert metadata["settings"]["language"] == "spanish"
    assert metadata["settings"]["category_names"] is None
    build("rating", dataset, setting="likert_7").run()
    build("rating", dataset, setting="likert_7", prompt_language="english").run()
    assert backend.loads == 2, "both runs are finished"

    def logprobs(prompt, answers):
        assert answers == [["Yes"], ["No"]]
        return [-1, -2]

    backend.model = FakeModel(logprobs=logprobs)
    build("rating", dataset, setting="yes_no", prompt_language="english").run()
    assert 'Is "Poncho" a prototypical example' in backend.model.prompts[0]


def test_a_failed_model_build_records_no_run(dataset, build, monkeypatch):
    """A model that fails to build leaves no run record behind."""
    rating = build("rating", dataset, setting="likert_7")
    building = Registry.from_key

    def broken(key, **overrides):
        if key.name == "model":
            raise OSError("cannot load")
        return building(key, **overrides)

    monkeypatch.setattr(Registry, "from_key", broken)
    with pytest.raises(OSError):
        rating.run()
    assert not (rating.directory / "metadata.json").exists()
