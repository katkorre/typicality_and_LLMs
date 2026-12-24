"""Tests of experiment 4, Scattergories."""

import json
import logging
from pathlib import Path

import pandas as pd
import pytest
from cinnamon.registry import Registry

from components import models
from components.agent import Agent, AgentAnswer
from components.scattergories import Scattergories
from configurations.base import GPT, LLAMA, RANDOM
from utility.dataset import load_gold, load_members
from utility.prompts import (
    SCATTERGORIES_PROMPTS,
    SCATTERGORIES_SCORES,
    SCATTERGORIES_STRATEGIES,
)
from utility.records import model_tag
from utility.scoring import initial, score_answers, score_answers_with_typicality

DATASET = "../data/typicalities_dataset.csv"


class ScriptedModel(models.ChatModel):
    """Answers every prompt with the next scripted output."""

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.prompts = []

    def reseed(self, seed):
        pass

    def generate(self, prompts, **decoding):
        self.prompts += prompts
        return [next(self.outputs) for _ in prompts]


def make_game(**overrides) -> Scattergories:
    """Build a game with small defaults, changed by ``overrides``."""
    params = dict(
        dataset_path=DATASET,
        results_dir="unused",
        language="english",
        use_strategies=False,
        rounds="without_history",
        num_rounds=5,
        num_agents=2,
        letters=set("abc"),
        seeds=[1],
        limit=None,
        model=LLAMA,
        temperature=0.8,
        top_p=0.9,
        max_new_tokens=30,
    )
    return Scattergories(**params | overrides)


def test_prompts_name_the_category_in_their_language():
    """The Scattergories prompts name the category in the language of the prompt."""
    german = Agent("a", None, ["furniture"], "german").build_prompt("t", "furniture")
    assert "Kategorie Möbel" in german and "furniture" not in german
    spanish = Agent("a", None, ["body part"], "spanish").build_prompt("p", "body part")
    assert "categoría parte del cuerpo" in spanish


def test_load_gold_keeps_the_members_of_one_language():
    """The gold members of a language keep only the categories with members in it."""
    gold = load_gold(DATASET, "german")
    assert list(gold.columns) == ["category", "member", "typicality", "spellings"]
    assert gold["member"].notna().all()
    assert "Bär" in set(gold["member"])
    # Categories without German members are not played in German.
    assert "profession" in set(gold["category"])
    assert "jewelry" not in set(gold["category"])


def test_a_member_answers_to_every_spelling_of_the_table():
    """A member that the dataset spells with a sense in brackets or a slash answers
    to the spellings of the table, and the senses of one word merge into one
    member with their mean typicality."""
    english = load_gold(DATASET, "english").set_index(["category", "member"])
    hook = english.loc[("hardware", "hook")]
    assert hook["spellings"] == ("hook",)
    members = load_members(DATASET, "english").set_index("english")
    senses = members.loc[["hook (door catch)", "hook (hanging)"], "typ_en"]
    assert hook["typicality"] == pytest.approx(senses.mean())
    spanish = load_gold(DATASET, "spanish").set_index(["category", "member"])
    assert spanish.loc[("animal", "mono"), "spellings"] == ("mono", "monos")
    assert not any("(" in m or "/" in m for m in english.index.get_level_values(1))


def test_an_accented_vowel_starts_with_its_plain_vowel():
    """An accented initial vowel matches the plain letter of the round, and ñ does
    not match n."""
    assert [initial(w) for w in ("Águila", "ärmel", "ñandú", "", "Bär")] == [
        "a",
        "a",
        "ñ",
        "",
        "b",
    ]
    answers = [
        AgentAnswer("a", {"animal": "águila"}),
        AgentAnswer("b", {"animal": "ñu"}),
    ]
    scores = score_answers(answers, ["animal"], {"animal": {"águila"}}, "a")
    assert scores["animal_points"].tolist() == [20, 0]


def test_score_answers_follows_the_rules():
    """Game points follow the rules for shared, unique, invalid and blank answers."""
    answers = [
        AgentAnswer("a", {"animal": "cat", "tool": "", "fruit": "cherry"}),
        AgentAnswer("b", {"animal": "cat", "tool": "chisel", "fruit": "dog"}),
    ]
    members = {"animal": {"cat"}, "tool": {"chisel"}}
    scores = score_answers(
        answers, ["animal", "tool", "fruit"], members, "c"
    ).set_index("agent")
    assert scores.loc["a", "animal_points"] == 5
    assert scores.loc["b", "tool_points"] == 20
    assert scores.loc["a", "fruit_points"] == 20
    assert scores.loc["b", "fruit_points"] == 0
    assert scores.loc["a", "fruit_valid_points"] == 0
    assert scores.loc["b", "total_valid"] == 25


def test_a_word_is_valid_only_in_its_own_category():
    """A gold word scores valid points only in its own category."""
    answers = [AgentAnswer("a", {"animal": "chair", "furniture": "chair"})]
    members = {"animal": {"cat"}, "furniture": {"chair"}}
    scores = score_answers(answers, ["animal", "furniture"], members, "c").iloc[0]
    assert scores["animal_points"] == 20 and scores["animal_valid_points"] == 0
    assert scores["furniture_valid_points"] == 20


def test_a_used_word_scores_zero_even_when_shared():
    """A word used before with the same letter scores 0, even when shared."""
    answers = [
        AgentAnswer("a", {"animal": "cat"}),
        AgentAnswer("b", {"animal": "cat"}),
        AgentAnswer("c", {"animal": "cow"}),
    ]
    scores = score_answers(
        answers,
        ["animal"],
        {"animal": {"cat", "cow"}},
        "c",
        used_words={"animal": {"cat"}},
    ).set_index("agent")
    assert scores.loc["a", "animal_points"] == 0
    assert scores.loc["b", "animal_points"] == 0
    assert scores.loc["c", "animal_points"] == 20


def test_typicality_is_read_within_the_category():
    """The typicality of an answer is ranked within its own category."""
    gold = pd.DataFrame(
        {
            "category": ["animal", "animal", "tool"],
            "member": ["Cat", "Cow", "Chisel"],
            "typicality": [0.9, 0.5, 0.7],
            "spellings": [("cat",), ("cow",), ("chisel",)],
        }
    )
    answers = [AgentAnswer("a", {"animal": "cow", "tool": "cat"}, "neutral")]
    items, summary = score_answers_with_typicality(
        answers, gold, "C", ["animal", "tool"]
    )
    items = items.set_index("category")
    assert items.loc["animal", "is_valid"]
    assert items.loc["animal", "typicality_rank"] == 2
    assert not items.loc["tool", "in_gold_category"]
    assert summary.loc[0, "penalized_mean_typicality"] == pytest.approx(0.25)


def test_play_game_writes_every_round(tmp_path):
    """A game writes the four tables of every round and marks its end."""
    gold = load_gold(DATASET, "english")
    categories = ["animal", "fruit"]
    make_game().play_game(
        ScriptedModel(["Cat", "Cherry", "Cow", "Cherry"] * 2),
        gold=gold,
        categories=categories,
        letters="cb",
        seed=1,
        save_path=tmp_path,
    )
    for name in ("outputs", "scores", "typicality_scores", "summary"):
        assert (tmp_path / "round_1" / f"{name}.csv").exists()
    scores = pd.read_csv(tmp_path / "round_1" / "scores.csv")
    assert scores["animal_points"].tolist() == [10, 10]
    assert scores["fruit_points"].tolist() == [5, 5]
    assert (tmp_path / "round_2" / "scores.csv").exists()
    assert (tmp_path / "game_info.txt").exists()


def test_history_gives_the_scores_and_the_used_words(tmp_path):
    """With history, the prompts show the scores and the words already used."""
    gold = load_gold(DATASET, "english")
    model = ScriptedModel(["Cat", "Cow", "Cat", "Crab"])
    make_game(rounds="with_history").play_game(
        model,
        gold=gold,
        categories=["animal"],
        letters="cc",
        seed=1,
        save_path=tmp_path,
    )
    assert "Your score" not in model.prompts[0]
    assert "Your score after the previous rounds: 10 points." in model.prompts[2]
    assert "Scores of the other agents: 10 points." in model.prompts[2]
    assert "in previous rounds: cat, cow." in model.prompts[2]
    scores = pd.read_csv(tmp_path / "round_2" / "scores.csv")
    assert scores["animal_points"].tolist() == [0, 20]


@pytest.mark.parametrize("rounds", ["without_history", "with_history"])
def test_every_letter_is_played_once(rounds):
    """Games without sampling play each letter once, in a seeded order with history."""
    game = make_game(rounds=rounds, letters=set("hgfedcba"))
    assert sorted(game.letter_sequence(1)) == list("abcdefgh")
    if rounds == "without_history":
        assert game.letter_sequence(1) == "abcdefgh"
    assert game.letter_sequence(1) == game.letter_sequence(1)
    if rounds == "with_history":
        assert game.letter_sequence(1) != game.letter_sequence(2)
    game.rounds = "with_history_sampling"
    assert len(game.letter_sequence(1)) == 5


def test_a_random_game_runs_end_to_end(tmp_path):
    """A game of the random model runs every seed and round."""
    make_game(
        results_dir=str(tmp_path),
        language="spanish",
        use_strategies=True,
        rounds="with_history_sampling",
        num_rounds=4,
        seeds=[1, 2],
        model=RANDOM,
    ).run()
    games = sorted(tmp_path.glob("random/spanish/strategies/*/seed_*/game_info.txt"))
    assert len(games) == 2
    assert len(list(games[0].parent.glob("round_*/scores.csv"))) == 4


def test_a_finished_game_is_skipped(tmp_path, monkeypatch, caplog):
    """A finished game is skipped without building the model."""
    caplog.set_level(logging.INFO)
    for seed in (1, 2):
        path = tmp_path / "llama" / "english" / "strategies" / "with_history"
        path = path / f"seed_{seed}"
        path.mkdir(parents=True)
        (path / "game_info.txt").write_text("done")

    def refuse(key, **overrides):
        raise AssertionError("the model loads although every game is played")

    monkeypatch.setattr(Registry, "from_key", refuse)
    make_game(
        results_dir=str(tmp_path),
        use_strategies=True,
        rounds="with_history",
        seeds=[1, 2],
    ).run()
    assert "2 already played" in caplog.text


def test_every_condition_is_registered_and_selectable():
    """Every Scattergories condition is registered, and the filters select it, defaults
    included."""
    from run import models_of, select_keys

    _, invalid = Registry.build(directory=Path.cwd())
    models = models_of("scattergories")
    assert models == {
        "llama",
        "gemma",
        "qwen",
        "ministral",
        "eurollm",
        "salamandra",
        "gpt",
        "random",
    }
    invalid = [key for key in invalid if key.name == "scattergories"]
    assert len(invalid) == len(models) * 3 * 2 * 2
    assert all(
        "num_rounds=52" in key.tags and "rounds=with_history_sampling" not in key.tags
        for key in invalid
    )
    no_filter = dict.fromkeys(["language", "rounds", "use_strategies", "num_rounds"])
    for model in models:
        keys = select_keys("scattergories", [model], no_filter)
        assert len(keys) == 3 * 2 * 4
        game = Registry.from_key(keys[0])
        assert isinstance(game, Scattergories) and model_tag(game.model) == model

    defaults = {
        "language": ["english"],
        "rounds": ["without_history"],
        "use_strategies": ["false"],
        "num_rounds": ["26"],
    }
    (default,) = select_keys("scattergories", ["llama"], defaults)
    assert default.tags == frozenset()
    german = select_keys(
        "scattergories", ["llama", "gemma"], no_filter | {"language": ["german"]}
    )
    assert len(german) == 2 * 2 * 4
    assert all(Registry.from_key(key).language == "german" for key in german)


def test_an_interrupted_game_resumes_exactly(tmp_path):
    """A game interrupted mid-round resumes with the same answers as an uninterrupted
    one."""
    import shutil

    def play(results_dir):
        make_game(
            results_dir=str(results_dir),
            language="spanish",
            use_strategies=True,
            rounds="with_history_sampling",
            num_rounds=6,
            model=RANDOM,
        ).run()
        return results_dir / "random/spanish/strategies/with_history_sampling_6/seed_1"

    full = play(tmp_path / "full")
    resumed = play(tmp_path / "resumed")
    (resumed / "game_info.txt").unlink()
    for round_idx in (4, 5, 6):
        shutil.rmtree(resumed / f"round_{round_idx}")
    (resumed / "round_3" / "summary.csv").unlink()
    play(tmp_path / "resumed")

    for name in ("outputs", "scores", "summary"):
        for round_idx in range(1, 7):
            path = f"round_{round_idx}/{name}.csv"
            assert (full / path).read_text() == (resumed / path).read_text(), path


def test_a_game_records_its_prompts_and_refuses_other_settings(tmp_path):
    """A game records the prompts it fills, and an unfinished game resumes only with
    the recorded settings."""

    def play(rounds, **overrides):
        make_game(
            results_dir=str(tmp_path),
            language="spanish",
            use_strategies=rounds != "without_history",
            rounds=rounds,
            model=RANDOM,
            **overrides,
        ).run()

    def recorded(game):
        path = tmp_path / "random" / "spanish" / game / "seed_1" / "metadata.json"
        return json.loads(path.read_text())

    play("without_history")
    settings = recorded("no_strategies/without_history")["settings"]
    assert settings["prompt"] == SCATTERGORIES_PROMPTS["Spanish"]
    assert settings["letters"] == "abc" and settings["num_agents"] == 2
    assert not {"strategies", "scores", "used_words"} & settings.keys()

    play("with_history")
    game = "strategies/with_history"
    settings = recorded(game)["settings"]
    assert settings["strategies"].keys() == SCATTERGORIES_STRATEGIES.keys()
    assert settings["scores"] == SCATTERGORIES_SCORES["Spanish"]

    (tmp_path / "random" / "spanish" / game / "seed_1" / "game_info.txt").unlink()
    with pytest.raises(ValueError, match="other settings"):
        play("with_history", temperature=0.5)
    play("with_history")
    assert len(recorded(game)["runs"]) == 2


def test_a_model_without_a_seed_plays_only_the_first():
    """A model without a seed, such as GPT, plays only the first seed."""
    assert make_game(model=GPT, seeds=[1, 2, 3]).seeds == [1]
    assert make_game(model=LLAMA, seeds=[1, 2, 3]).seeds == [1, 2, 3]
