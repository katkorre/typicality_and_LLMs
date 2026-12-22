"""Tests of the registry and of the command line of run.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from cinnamon.registry import Registry

import run
from components.evaluation import Evaluation
from components.fill_gap import FillGap
from components.neurons import Neurons
from components.pairwise import Pairwise
from components.rating import Rating
from components.scattergories import Scattergories

CLASSES = {
    "rating": Rating,
    "pairwise": Pairwise,
    "fill_gap": FillGap,
    "scattergories": Scattergories,
    "neurons": Neurons,
    "evaluation": Evaluation,
}


def test_every_key_builds_the_component_of_its_experiment():
    """Every registered key builds the component of its experiment, for every model and
    language."""
    Registry.build(directory=Path.cwd())
    for experiment, component in CLASSES.items():
        keys = run.select_keys(experiment, None, {})
        assert keys
        for key in keys[:6]:
            assert isinstance(Registry.from_key(key), component)
    # The German and Spanish members of rating and pairwise also have an English
    # prompt, in every setting.
    for experiment, count in (("rating", 5 * 4), ("pairwise", 5), ("fill_gap", 3 * 2)):
        for model in run.models_of(experiment):
            keys = run.select_keys(experiment, [model], {"language": None})
            assert len(keys) == count
            built = Registry.from_key(keys[0])
            assert built.directory.parts[-2] == model
    assert run.models_of("rating") == {
        "llama",
        "gemma",
        "qwen",
        "ministral",
        "eurollm",
        "salamandra",
        "gpt",
    }
    assert run.models_of("neurons") == {
        "llama",
        "gemma",
        "qwen",
        "ministral",
        "eurollm",
        "salamandra",
    }
    assert run.models_of("neuron_perplexity") == run.models_of("neurons")
    assert len(run.select_keys("evaluation", None, {})) == 8


def test_every_open_model_names_its_repository():
    """The cluster scripts read the Hugging Face repository of a model key from its
    configuration."""
    assert run.model_repository("qwen") == "Qwen/Qwen3.5-9B"
    assert run.model_repository("ministral").endswith("-2512-BF16")
    for model in ("llama", "gemma", "eurollm", "salamandra"):
        assert "/" in run.model_repository(model)


def test_run_checks_the_options_of_each_experiment(monkeypatch):
    """run.py rejects options that do not apply to the experiment, and passes the
    overrides of the others."""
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
        ["pairwise", "--setting", "yes_no"],
        ["rating", "--template", "generic"],
        ["fill_gap", "--model", "gpt"],
        ["fill_gap", "--prompt-language", "english"],
    ):
        monkeypatch.setattr(sys, "argv", ["run.py", *argv])
        with pytest.raises(SystemExit):
            run.main()

    argv = ["run.py", "rating", "--model", "gemma", "gpt", "--language", "german"]
    argv += ["--setting", "yes_no", "likert_5", "--prompt-language", "native"]
    monkeypatch.setattr(sys, "argv", argv + ["--overwrite", "--sanity-check"])
    run.main()
    assert len(built) == 4
    assert built[0][1] == {
        "overwrite": True,
        "limit": 3,
        "results_dir": "../results/sanity_check/rating",
    }
    built.clear()
    monkeypatch.setattr(sys, "argv", ["run.py", "rating"])
    run.main()
    assert len(built) == 7 * 5 * 4
    built.clear()
    monkeypatch.setattr(sys, "argv", ["run.py", "fill_gap", "--template", "generic"])
    run.main()
    assert len(built) == 6 * 3


def test_an_english_prompt_takes_german_and_spanish_members_only():
    """English members have no second English prompt, which would repeat their native
    run, and every model runs the others."""
    for experiment, settings in (("rating", 4), ("pairwise", 1)):
        keys = run.select_keys(experiment, None, {"prompt_language": ["english"]})
        languages = [Registry.retrieve_variant_values(key)["language"] for key in keys]
        assert set(languages) == {"german", "spanish"}
        assert len(keys) == 7 * 2 * settings


def test_run_applies_the_filters_and_overrides(monkeypatch, capsys):
    """run.py selects the Scattergories games of the filters and passes the seeds and
    the sanity check."""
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


def test_run_experiment_takes_python_values(monkeypatch):
    """A notebook passes one value or a list, booleans and numbers, and gets the
    built components back."""
    built = []

    def from_key(key, **overrides):
        component = SimpleNamespace(key=key, overrides=overrides, run=lambda: None)
        built.append(component)
        return component

    monkeypatch.setattr(run.Registry, "from_key", from_key)
    components = run.run_experiment(
        "scattergories",
        ["random"],
        language="spanish",
        rounds="with_history_sampling",
        use_strategies=True,
        num_rounds=52,
        seeds=[7],
    )
    assert components == built and len(built) == 1
    assert built[0].overrides == {"seeds": [7]}
    run.run_experiment("evaluation", overrides={"results_dir": "elsewhere"})
    assert all(c.overrides == {"results_dir": "elsewhere"} for c in built[1:])
    with pytest.raises(ValueError, match="scattergories only"):
        run.prepare("rating", seeds=[1])
