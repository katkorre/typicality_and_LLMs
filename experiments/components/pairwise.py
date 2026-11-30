"""Experiment 2: choose the more typical of two members of one category.

Every pair of members of a category is asked once, the member that comes first
in the dataset as option A. The answer must be one of ``choices``, A or B.
``results.csv`` holds one row per pair, in the order of ``columns``: the
dataset rows of both members, the category, both members, the winner and the
raw answer. A Bradley-Terry model fitted on the winners gives each member a
typicality score; the fit is not part of this component.

The results grow by one batch of pairs at a time, so a run that stops resumes
at its first missing pair. An answer that cannot be parsed is final and keeps
an empty winner.
"""

import itertools
import logging

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.parsing import parse_choice
from utility.prompts import CATEGORY_NAMES, PAIRWISE_PROMPTS, category_name
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)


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
        choices: str,
        columns: list[str],
        batch_size: int,
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(results_dir, model, language)
        self.language = language
        self.limit = limit
        self.model = model
        self.decoding = {
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
        }
        self.overwrite = overwrite
        self.choices = choices
        self.columns = columns
        self.batch_size = batch_size
        self.prompt = PAIRWISE_PROMPTS[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            **self.decoding,
            "choices": choices,
            **model_settings(model),
            "prompt": self.prompt,
            "category_names": CATEGORY_NAMES.get(language.capitalize()),
            **library_versions(),
        }

    def pairs(self, members: pd.DataFrame) -> list[tuple]:
        """Return the dataset rows, category and members of every pair of
        members of each category, in dataset order."""
        return [
            (row_a, row_b, category, a, b)
            for category, group in members.groupby("concept", sort=False)
            for (row_a, a), (row_b, b) in itertools.combinations(
                group[self.language].items(), 2
            )
        ]

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        done = set()
        if results.exists() and not self.overwrite:
            asked = pd.read_csv(results, usecols=self.columns[:2])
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
                    category=category_name(category, self.language), a=a, b=b
                )
                for _, _, category, a, b in batch
            ]
            rows = []
            for pair, response in zip(batch, llm.generate(prompts, **self.decoding)):
                choice = parse_choice(response, self.choices)
                failures += choice is None
                winner = dict(zip(self.choices, pair[3:5])).get(choice)
                rows.append((*pair, winner, response))
            pd.DataFrame(rows, columns=self.columns).to_csv(
                results, mode="a", header=not results.exists(), index=False
            )
        logger.info(f"{failures} of {len(todo)} answers could not be parsed")
