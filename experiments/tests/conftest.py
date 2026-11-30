"""Fixtures shared by the tests of the rating, pairwise and logprob experiments."""

from types import SimpleNamespace

import pandas as pd
import pytest

from components import models


class FakeModel(models.ChatModel):
    """Answers with ``reply(prompt)`` and records every seed and prompt."""

    def __init__(self, reply=lambda prompt: "5", logprobs=None):
        self.reply = reply
        self.logprobs = logprobs
        self.seeds, self.prompts = [], []

    def reseed(self, seed):
        self.seeds.append(seed)

    def generate(self, prompts):
        self.prompts += prompts
        return [self.reply(prompt) for prompt in prompts]

    def answer_logprobs(self, prompt, answers):
        self.prompts.append(prompt)
        return self.logprobs(prompt, answers)


@pytest.fixture
def dataset(tmp_path):
    """A dataset of five rows, three of them with a Spanish member."""
    path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "concept": ["clothing", "clothing", "furniture", "body part", "animal"],
            "spanish": ["Poncho", None, "Silla", "Mano", "  "],
            "english": ["poncho", "trousers", "chair", "hand", "bear"],
            "typ_es": [0.9466666666666667, None, 0.1, 0.2, 0.5],
            "typ_en": [0.1, 0.2, 0.3, 0.4, 0.5],
        },
        index=[9, 11, 13, 18, 19],
    ).to_csv(path)
    return path


@pytest.fixture
def backend(monkeypatch):
    """Serve ``backend.model`` as the hf backend and count its loads."""
    holder = SimpleNamespace(model=FakeModel(), loads=0)

    def load(**kwargs):
        holder.loads += 1
        return holder.model

    monkeypatch.setitem(models.BACKENDS, "hf", load)
    return holder


@pytest.fixture
def build(tmp_path):
    """Build a component of experiments 1 to 3 on ``dataset``, Spanish, with
    small defaults changed by ``overrides``."""

    def make(component, dataset, **overrides):
        params = dict(
            dataset_path=str(dataset),
            results_dir=str(tmp_path / "results"),
            language="spanish",
            limit=None,
            overwrite=False,
            backend="hf",
            model_tag="llama",
            model_name="unused",
        )
        return component(**params | overrides)

    return make
