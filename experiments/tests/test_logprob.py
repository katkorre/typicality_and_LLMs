"""Tests of experiment 3, logprob."""

import math

import pandas as pd
import pytest

from components.logprob import Logprob
from conftest import FakeModel


def test_logprob_stores_probabilities_and_log_probabilities(dataset, backend, build):
    def logprobs(prompt, answers):
        assert answers == [["Sí", "Si"], ["No"]]
        return [math.log(0.9), math.log(0.05)] if "Poncho" in prompt else [-1, math.nan]

    backend.model = FakeModel(logprobs=logprobs)
    logprob = build(Logprob, dataset)
    logprob.run()
    results = pd.read_csv(logprob.directory / "results.csv", index_col="row")
    assert results["p_yes"][9] == pytest.approx(0.9)
    assert results["logp_no"][9] == pytest.approx(math.log(0.05))
    assert math.isnan(results["p_no"][13]) and results["scored"].all()
    assert "Sí o No" in backend.model.prompts[0]

    build(Logprob, dataset).run()
    assert backend.loads == 1, "a missing answer is final"
