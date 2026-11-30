"""Tests of experiment 1, rating."""

import json
import math

import pandas as pd
import pytest

from components import models
from components.rating import Rating
from conftest import FakeModel


def test_rating_seeds_by_row_and_resumes_without_rescoring(dataset, backend, build):
    backend.model = FakeModel(reply=lambda p: "nope" if "Mano" in p else " 6.")
    rating = build(Rating, dataset, seed=10)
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
    assert backend.model.seeds == [19, 23, 28]
    assert '"ropa"' in backend.model.prompts[0]
    assert '"parte del cuerpo"' in backend.model.prompts[2]

    build(Rating, dataset, seed=10).run()
    assert backend.loads == 1, "finished results load no model"
    with pytest.raises(ValueError, match="other settings"):
        build(Rating, dataset, seed=11).run()

    build(Rating, dataset, seed=11, overwrite=True).run()
    assert backend.model.seeds[-3:] == [20, 24, 29]
    metadata = json.loads((rating.directory / "metadata.json").read_text())
    assert metadata["settings"]["seed"] == 11
    assert metadata["settings"]["category_names"]["clothing"] == "ropa"
    assert [run["overwrite"] for run in metadata["runs"]] == [True]
    build(Rating, dataset, seed=11).run()


def test_a_failed_model_load_records_no_run(dataset, build, monkeypatch):
    def broken(**kwargs):
        raise OSError("cannot load")

    monkeypatch.setitem(models.BACKENDS, "hf", broken)
    rating = build(Rating, dataset, seed=0)
    with pytest.raises(OSError):
        rating.run()
    assert not (rating.directory / "metadata.json").exists()
