"""Tests of experiment 1, rating."""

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
    rating = build("rating", dataset)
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
    assert '"ropa"' in backend.model.prompts[0]
    assert '"parte del cuerpo"' in backend.model.prompts[2]

    build("rating", dataset).run()
    assert backend.loads == 1, "finished results build no model"
    with pytest.raises(ValueError, match="other settings"):
        build("rating", dataset, limit=2).run()

    build("rating", dataset, limit=2, overwrite=True).run()
    metadata = json.loads((rating.directory / "metadata.json").read_text())
    assert metadata["settings"]["limit"] == 2
    assert metadata["settings"]["model"] == "llama"
    assert metadata["settings"]["model_name"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert metadata["settings"]["category_names"]["clothing"] == "ropa"
    assert [run["overwrite"] for run in metadata["runs"]] == [True]


def test_a_failed_model_build_records_no_run(dataset, build, monkeypatch):
    """A model that fails to build leaves no run record behind."""
    rating = build("rating", dataset)
    building = Registry.from_key

    def broken(key, **overrides):
        if key.name == "model":
            raise OSError("cannot load")
        return building(key, **overrides)

    monkeypatch.setattr(Registry, "from_key", broken)
    with pytest.raises(OSError):
        rating.run()
    assert not (rating.directory / "metadata.json").exists()
