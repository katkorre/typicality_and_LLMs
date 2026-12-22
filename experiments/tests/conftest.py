"""Fixtures shared by the tests of every experiment."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from cinnamon.registry import Registry

from components import models


@pytest.fixture(scope="session", autouse=True)
def registry():
    """Build the registry once, as run.py does."""
    Registry.build(directory=Path(__file__).parents[1])


class FakeModel(models.ChatModel):
    """Answers with ``reply(prompt)`` and records every seed, prompt and
    decoding."""

    def __init__(self, reply=lambda prompt: "5", logprobs=None, completion=None):
        self.reply = reply
        self.logprobs = logprobs
        self.completion = completion
        self.seeds, self.prompts, self.decodings = [], [], []

    def reseed(self, seed):
        self.seeds.append(seed)

    def generate(self, prompts, **decoding):
        self.prompts += prompts
        self.decodings.append(decoding)
        return [self.reply(prompt) for prompt in prompts]

    def answer_logprobs(self, prompt, answers):
        self.prompts.append(prompt)
        return self.logprobs(prompt, answers)

    def completion_logprob(self, prompt, completion):
        self.prompts.append(prompt)
        return self.completion(prompt, completion)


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
    """Build ``backend.model`` for every model key, and count the builds.

    The keys of the experiments still build through the registry.
    """
    holder = SimpleNamespace(model=FakeModel(), loads=0)
    build = Registry.from_key

    def from_key(key, **overrides):
        if key.name == "model":
            holder.loads += 1
            return holder.model
        return build(key, **overrides)

    monkeypatch.setattr(Registry, "from_key", from_key)
    return holder


@pytest.fixture
def build(tmp_path):
    """Build the Llama configuration of ``experiment`` in Spanish on
    ``dataset``, with ``overrides`` applied.

    An override named after a filter of run.py, such as ``setting``, selects
    the key instead. The prompts are native unless an override says otherwise.
    """

    def make(experiment, dataset, **overrides):
        from run import FILTERS, select_keys

        filters = {"language": ["spanish"]}
        filters |= {
            name: [overrides.pop(name)] for name in FILTERS if name in overrides
        }
        if experiment in ("rating", "pairwise"):
            filters.setdefault("prompt_language", ["native"])
        (key,) = select_keys(experiment, ["llama"], filters)
        params = {
            "dataset_path": str(dataset),
            "results_dir": str(tmp_path / "results"),
        }
        return Registry.from_key(key, **params | overrides)

    return make
