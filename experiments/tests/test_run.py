"""Tests of the registry and of the command line of run.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from cinnamon.registry import Registry

import run
from components.evaluation import Evaluation
from components.game import Scattergories
from components.logprob import Logprob
from components.pairwise import Pairwise
from components.rating import Rating

CLASSES = {
    "rating": Rating,
    "pairwise": Pairwise,
    "logprob": Logprob,
    "scattergories": Scattergories,
    "evaluation": Evaluation,
}


def test_every_key_builds_the_component_of_its_experiment():
    Registry.build(directory=Path.cwd())
    for experiment, component in CLASSES.items():
        keys = run.select_keys(experiment, None, {})
        assert keys
        for key in keys[:6]:
            assert isinstance(Registry.from_key(key), component)
    for experiment in ("rating", "pairwise", "logprob"):
        assert run.models_of(experiment) == {"llama", "gemma", "gpt"}
        for model in run.models_of(experiment):
            keys = run.select_keys(experiment, [model], {"language": None})
            assert len(keys) == 3
            built = Registry.from_key(keys[0])
            assert built.directory.parts[-2] == model
    assert len(run.select_keys("evaluation", None, {})) == 2


def test_run_checks_the_options_of_each_experiment(monkeypatch):
    built = []

    def from_key(key, **overrides):
        built.append((key, overrides))
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(run.Registry, "from_key", from_key)
    for argv in (
        ["rating", "--model", "random"],
        ["rating", "--model", "llama", "--rounds", "with_history"],
        ["pairwise", "--model", "gpt", "--seeds", "1"],
        ["scattergories", "--model", "llama", "--overwrite"],
        ["evaluation", "--model", "llama"],
        ["evaluation", "--language", "german"],
    ):
        monkeypatch.setattr(sys, "argv", ["run.py", *argv])
        with pytest.raises(SystemExit):
            run.main()

    argv = ["run.py", "logprob", "--model", "gemma", "gpt", "--language", "german"]
    monkeypatch.setattr(sys, "argv", argv + ["--overwrite", "--sanity-check"])
    run.main()
    assert len(built) == 2
    assert built[0][1] == {
        "overwrite": True,
        "limit": 3,
        "results_dir": "../results/sanity_check/logprob",
    }
    built.clear()
    monkeypatch.setattr(sys, "argv", ["run.py", "rating"])
    run.main()
    assert len(built) == 9


def test_run_applies_the_filters_and_overrides(monkeypatch, capsys):

    played = []

    class Game:
        def __init__(self, key, overrides):
            self.key, self.overrides = key, overrides

        def run(self):
            played.append(self)

    monkeypatch.setattr(
        run.Registry, "from_key", lambda key, **overrides: Game(key, overrides)
    )
    argv = ["run.py", "scattergories", "--model", "random", "--language", "spanish"]
    argv += ["--rounds"]
    argv += ["with_history", "--use-strategies", "false", "--seeds", "7", "8"]
    monkeypatch.setattr(sys, "argv", argv + ["--sanity-check"])
    run.main()
    assert len(played) == 1
    assert played[0].overrides == {
        "seeds": [7, 8],
        "limit": 3,
        "results_dir": "../results/sanity_check/scattergories",
    }

    played.clear()
    argv = ["run.py", "scattergories", "--model", "random", "--list"]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    assert not played
    assert len(capsys.readouterr().out.splitlines()) == 24
