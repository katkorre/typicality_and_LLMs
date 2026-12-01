"""Tests of experiment 3, fill_gap."""

import json

import pandas as pd
import pytest

import run
from conftest import FakeModel


def test_fill_gap_scores_every_member_as_the_completion(dataset, backend, build):
    """Each member is scored as the answer to the template of its category, with its
    total and mean log-probability, and finished results build no model."""

    def completion(prompt, member):
        return -2.0 * len(member), len(member) // 2

    backend.model = FakeModel(completion=completion)
    fill_gap = build("fill_gap", dataset, template="indefinite_prod")
    fill_gap.run()
    results = pd.read_csv(fill_gap.directory / "results.csv", index_col="row")
    assert results.loc[9, ["logprob", "tokens", "mean_logprob"]].tolist() == [
        -12.0,
        3,
        -4.0,
    ]
    assert results["scored"].all()
    assert backend.model.prompts[0] == "Nombre un ejemplo de la categoría ropa: ___"
    assert not backend.model.decodings, "fill_gap generates nothing"
    metadata = json.loads((fill_gap.directory / "metadata.json").read_text())
    assert metadata["settings"]["template"] == "indefinite_prod"
    assert fill_gap.directory.parts[-3:] == ("indefinite_prod", "llama", "spanish")

    build("fill_gap", dataset, template="indefinite_prod").run()
    assert backend.loads == 1, "finished results build no model"


def test_templates_name_the_category_without_an_article(dataset, backend, build):
    """The templates name the category as a category, so a mass noun such as
    clothing takes no article."""
    backend.model = FakeModel(completion=lambda prompt, member: (-1.0, 1))
    build("fill_gap", dataset, template="generic", language="english").run()
    assert "One example of the category clothing is ___." in backend.model.prompts


def test_gpt_does_not_run_fill_gap():
    """GPT scores only the first answer token, so fill_gap runs the open models."""
    assert run.models_of("fill_gap") == {
        "llama",
        "gemma",
        "qwen",
        "ministral",
        "eurollm",
        "salamandra",
    }
    with pytest.raises(ValueError, match="no model gpt"):
        run.prepare("fill_gap", ["gpt"])
