"""Experiment 2: choose the more typical of two members of one category.

Every pair of members of a category is asked once. Each pair draws which
member is option A from ``seed`` and the dataset rows of both members, so a
preference for a position spreads over the members instead of favoring those
that come first in the dataset. The draw depends on nothing else, so a run
that resumes asks every pair in the same order. The answer must be one of
``CHOICES``. ``results.csv`` holds one row per pair, in the order of
``COLUMNS``: the dataset rows of option A and option B, the category, both
members, the winner and the raw answer.
``components.evaluation.PairwiseEvaluation`` fits a Bradley-Terry model on the
winners, which gives each member a typicality score.

With ``prompt_language`` ``english``, the prompt and the category name are in
English, while the members keep their language. The draw ignores the prompt, so
both prompts show every pair in the same order.

The results grow by one batch of pairs at a time, so a run that stops resumes
at its first missing pair. An answer that cannot be parsed is final and keeps
an empty winner.
"""

import itertools
import logging
import random

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.parsing import parse_choice
from utility.prompts import CATEGORY_NAMES, PAIRWISE_PROMPTS, category_name
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    prompt_root,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)

#: The answers that name option A and option B, as the prompts ask for them.
CHOICES = "AB"
#: The columns of results.csv. The first two identify a pair.
COLUMNS = ["row_a", "row_b", "category", "item_a", "item_b", "winner", "response"]


class Pairwise:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        model: RegistrationKey,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        overwrite: bool,
        seed: int,
        batch_size: int,
        prompt_language: str,
    ):
        self.dataset_path = dataset_path
        root = prompt_root(results_dir, prompt_language)
        self.directory = run_dir(str(root), model, language)
        self.language = language
        self.prompt_language = (
            language if prompt_language == "native" else prompt_language
        )
        self.limit = limit
        self.model = model
        self.decoding = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        self.overwrite = overwrite
        self.seed = seed
        self.batch_size = batch_size
        self.prompt = PAIRWISE_PROMPTS[self.prompt_language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            **self.decoding,
            "choices": CHOICES,
            "seed": seed,
            **model_settings(model),
            "prompt": self.prompt,
            "category_names": CATEGORY_NAMES.get(self.prompt_language.capitalize()),
            **library_versions(),
        }

    def pairs(self, members: pd.DataFrame) -> list[tuple]:
        """Return the dataset rows, category and members of every pair of
        members of each category, option A first.

        A string seeds the draw of each pair, and Python hashes a string seed
        with SHA-512, so the draw repeats in every process.
        """
        pairs = []
        for category, group in members.groupby("concept", sort=False):
            for first, second in itertools.combinations(
                group[self.language].items(), 2
            ):
                draw = random.Random(f"{self.seed}:{first[0]}:{second[0]}").random()
                (row_a, a), (row_b, b) = (
                    (second, first) if draw < 0.5 else (first, second)
                )
                pairs.append((row_a, row_b, category, a, b))
        return pairs

    def run(self):
        # The answers are generated, without log-probabilities.
        check_settings(
            self.directory, self.settings, self.overwrite, unused=("top_logprobs",)
        )
        results = self.directory / "results.csv"
        done = set()
        if results.exists() and not self.overwrite:
            asked = pd.read_csv(results, usecols=COLUMNS[:2])
            done = set(asked.itertuples(index=False, name=None))
        members = load_members(self.dataset_path, self.language, self.limit)
        todo = [pair for pair in self.pairs(members) if pair[:2] not in done]
        logger.info(f"{len(done) + len(todo)} pairs, {len(todo)} to ask")
        if not todo:
            return

        llm = Registry.from_key(self.model)
        record_run(self.directory, self.settings, self.overwrite)
        if self.overwrite:
            results.unlink(missing_ok=True)
        failures = 0
        for start in range(0, len(todo), self.batch_size):
            batch = todo[start : start + self.batch_size]
            prompts = [
                self.prompt.format(
                    category=category_name(category, self.prompt_language), a=a, b=b
                )
                for _, _, category, a, b in batch
            ]
            rows = []
            for pair, response in zip(batch, llm.generate(prompts, **self.decoding)):
                choice = parse_choice(response, CHOICES)
                failures += choice is None
                winner = dict(zip(CHOICES, pair[3:5])).get(choice)
                rows.append((*pair, winner, response))
            pd.DataFrame(rows, columns=COLUMNS).to_csv(
                results, mode="a", header=not results.exists(), index=False
            )
        logger.info(f"{failures} of {len(todo)} answers could not be parsed")
