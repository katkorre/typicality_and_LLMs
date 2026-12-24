"""Scattergories games between agents that share one model.

A game gives every agent the same categories and one letter per round. Each
agent answers every category with one word starting with that letter. The
dataset lists the members of each category with their typicality, per
language. A language plays only the categories that hold members in it.

A game plays its rounds in one of three settings. Without history, every round
is independent and the letters follow alphabetical order. With history,
each agent also receives its cumulative points and those of the other agents,
and the letters follow a seeded permutation. With history and sampling, each
round draws its letter at random, so a letter can return. A word that any agent
used in an earlier round with the same letter and category then scores 0
points, and the prompt lists these words.
"""

import logging
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from components.agent import Agent, AgentAnswer
from components.models import ChatModel
from utility.dataset import load_gold
from utility.prompts import (
    CATEGORY_NAMES,
    SCATTERGORIES_PROMPTS,
    SCATTERGORIES_SCORES,
    SCATTERGORIES_STRATEGIES,
    SCATTERGORIES_STRATEGY_HEADER,
    SCATTERGORIES_USED_WORDS,
)
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    model_tag,
    record_run,
)
from utility.scoring import (
    initial,
    score_answers,
    score_answers_with_typicality,
)

logger = logging.getLogger(__name__)


class Scattergories:
    """Play every seed of one language with one model, in one round setting.

    The model loads once. A finished game is skipped, and an unfinished game
    resumes at its first unfinished round, so a run that stops continues where
    it stopped when started again. Every round reseeds the model, so its outcome
    does not depend on the games or rounds played before it in the same run. A
    model without a seed, such as GPT, plays only the first seed.

    Every game records its settings and prompts in ``metadata.json``. An
    unfinished game with other recorded settings raises an error, since its
    rounds would not match.
    """

    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        use_strategies: bool,
        rounds: str,
        num_rounds: int,
        num_agents: int,
        letters: set[str],
        seeds: list[int],
        limit: int | None,
        model: RegistrationKey,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ):
        self.dataset_path = dataset_path
        self.results_dir = Path(results_dir)
        self.language = language
        self.use_strategies = use_strategies
        self.rounds = rounds
        self.num_rounds = num_rounds
        self.num_agents = num_agents
        self.letters = "".join(sorted(letters))
        self.limit = limit
        self.model = model
        self.decoding = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        model_config = Registry.retrieve_configuration(registration_key=model)
        self.model_name = getattr(model_config, "model_name", model_tag(model))
        self.seeds = seeds if model_config.seeded else seeds[:1]

    def build_agents(self, llm: ChatModel, categories: list[str]) -> list[Agent]:
        """Return one agent per strategy, or ``num_agents`` agents without one."""
        if self.use_strategies:
            return [
                Agent(
                    f"{strategy}_agent",
                    llm,
                    categories,
                    self.language,
                    strategy=strategy,
                    decoding=self.decoding,
                )
                for strategy in SCATTERGORIES_STRATEGIES
            ]
        return [
            Agent(
                f"agent_{idx}", llm, categories, self.language, decoding=self.decoding
            )
            for idx in range(self.num_agents)
        ]

    def letter_sequence(self, seed: int) -> str:
        """Return the letter of every round of a game played with ``seed``."""
        rng = random.Random(seed)
        if self.rounds == "without_history":
            return self.letters
        if self.rounds == "with_history":
            return "".join(rng.sample(self.letters, len(self.letters)))
        return "".join(rng.choices(self.letters, k=self.num_rounds))

    def settings(self, seed: int) -> dict:
        """Return the settings of the game with ``seed``, for the run record.

        The prompts are the templates that the game fills: the strategies only
        with strategies, and the points and used words only with history.
        """
        language = self.language.capitalize()
        prompts = {"prompt": SCATTERGORIES_PROMPTS[language]}
        if self.use_strategies:
            prompts["strategy_header"] = SCATTERGORIES_STRATEGY_HEADER[language]
            prompts["strategies"] = {
                name: texts[language]
                for name, texts in SCATTERGORIES_STRATEGIES.items()
            }
        if self.rounds != "without_history":
            prompts["scores"] = SCATTERGORIES_SCORES[language]
            prompts["used_words"] = SCATTERGORIES_USED_WORDS[language]
        return {
            "dataset_path": self.dataset_path,
            "language": self.language,
            "limit": self.limit,
            "use_strategies": self.use_strategies,
            "num_agents": (
                len(SCATTERGORIES_STRATEGIES)
                if self.use_strategies
                else self.num_agents
            ),
            "rounds": self.rounds,
            "letters": self.letter_sequence(seed),
            "seed": seed,
            **self.decoding,
            **model_settings(self.model),
            **prompts,
            "category_names": CATEGORY_NAMES.get(language),
            **library_versions(),
        }

    def play_game(
        self,
        llm: ChatModel,
        gold: pd.DataFrame,
        categories: list[str],
        letters: str,
        seed: int,
        save_path: Path,
    ):
        """Play one round per letter, and write each round under ``save_path``.

        In a setting with history, every agent receives the cumulative points of
        all agents from the second round on. ``game_info.txt`` is written last, so
        its presence marks a finished game.

        A round is finished once its ``summary.csv`` exists. A finished round is
        read back instead of played, so an interrupted game resumes at its first
        unfinished round. Every round reseeds the model from ``seed`` and its
        index, so a resumed game samples like an uninterrupted one.
        """
        history = self.rounds != "without_history"
        agents = self.build_agents(llm, categories)
        members = {
            category: {word for words in spellings for word in words}
            for category, spellings in gold.groupby("category")["spellings"]
        }

        game_info = (
            f"Model: {self.model_name}\n"
            f"Round setting: {self.rounds}\n"
            f"Seed: {seed}\n"
            f"Rounds: {len(letters)}\n"
            f"Language: {self.language}\n"
            f"Agents: {len(agents)}\n"
            f"Strategies enabled: {self.use_strategies}\n"
            f"History: {history}\n"
            f"Letters: {letters}\n"
            f"Categories: {len(categories)}\n"
            f"Valid words: {sum(len(words) for words in members.values())}\n"
        )
        logger.info(game_info)

        totals = {agent.name: 0 for agent in agents}
        used: defaultdict[tuple[str, str], set[str]] = defaultdict(set)

        def record(scores_df: pd.DataFrame, answers: list[AgentAnswer], letter: str):
            for agent_name, points in zip(scores_df["agent"], scores_df["total"]):
                totals[agent_name] += int(points)
            for answer in answers:
                for category, word in answer.answers.items():
                    if initial(word) == letter.lower():
                        used[letter, category].add(word)

        for round_idx, letter in enumerate(letters, start=1):
            round_path = save_path / f"round_{round_idx}"
            if (round_path / "summary.csv").exists():
                logger.info(f"Round #{round_idx} - Letter {letter}, already played")
                scores_df = pd.read_csv(
                    round_path / "scores.csv", keep_default_na=False, dtype=str
                )
                answers = [
                    AgentAnswer(row["agent"], {c: row[c] for c in categories})
                    for _, row in scores_df.iterrows()
                ]
                record(scores_df, answers, letter)
                continue

            logger.info(f"Round #{round_idx} - Letter {letter}")
            llm.reseed(seed * 100 + round_idx)
            used_words = {category: used[letter, category] for category in categories}
            answers, outputs = [], []
            for agent in agents:
                scores = None
                if history and round_idx > 1:
                    others = [
                        points for name, points in totals.items() if name != agent.name
                    ]
                    scores = (totals[agent.name], others)
                answer, raw = agent.play(
                    letter,
                    scores,
                    {
                        category: tuple(sorted(words))
                        for category, words in used_words.items()
                    },
                )
                answers.append(answer)
                outputs += [
                    {"agent": agent.name, "category": category, "output": out}
                    for category, out in zip(categories, raw)
                ]

            round_path.mkdir(parents=True, exist_ok=True)
            round_path.joinpath("round_info.txt").write_text(
                f"Round #{round_idx} - Letter {letter}"
            )
            pd.DataFrame(outputs).to_csv(round_path / "outputs.csv", index=False)
            scores_df = score_answers(
                answers,
                categories=categories,
                members=members,
                round_letter=letter.lower(),
                used_words=used_words,
            )
            scores_df.to_csv(round_path / "scores.csv", index=False)
            record(scores_df, answers, letter)
            typicality, summary = score_answers_with_typicality(
                answers, gold=gold, letter=letter, categories=categories
            )
            typicality.to_csv(round_path / "typicality_scores.csv", index=False)
            summary.to_csv(round_path / "summary.csv", index=False)

        save_path.joinpath("game_info.txt").write_text(game_info)

    def run(self):
        strategy_dir = "strategies" if self.use_strategies else "no_strategies"
        rounds_dir = self.rounds
        if self.rounds == "with_history_sampling":
            rounds_dir = f"{self.rounds}_{self.num_rounds}"
        game_dir = self.results_dir / model_tag(self.model) / self.language
        game_dir = game_dir / strategy_dir / rounds_dir
        games = [(seed, game_dir / f"seed_{seed}") for seed in self.seeds]
        pending = [game for game in games if not (game[1] / "game_info.txt").exists()]
        done = len(games) - len(pending)
        logger.info(f"{len(games)} games, {done} already played")
        if not pending:
            return
        for seed, save_path in pending:
            # The answers are generated, without log-probabilities.
            check_settings(
                save_path,
                self.settings(seed),
                overwrite=False,
                results=None,
                unused=("top_logprobs",),
            )

        llm = Registry.from_key(self.model)
        logger.info(f"Model loaded: {self.model_name}")

        gold = load_gold(self.dataset_path, self.language)
        categories = gold["category"].unique().tolist()[: self.limit]
        for seed, save_path in pending:
            record_run(save_path, self.settings(seed), overwrite=False)
            self.play_game(
                llm,
                gold=gold,
                categories=categories,
                letters=self.letter_sequence(seed),
                seed=seed,
                save_path=save_path,
            )
            logger.info(f"Game written to {save_path}")
