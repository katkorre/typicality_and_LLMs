"""Experiment 2: choose the more typical of two members of one category.

Every pair of members of a category is asked once, the member that comes first
in the dataset as option A. The answer must be the single letter A or B.
``results.csv`` holds one row per pair: the dataset rows of both members, the
category, both members, the winner and the raw answer. A Bradley-Terry model
fitted on the winners gives each member a typicality score; the fit is not
part of this component.

The results grow by one batch of pairs at a time, so a run that stops resumes
at its first missing pair. An answer that cannot be parsed is final and keeps
an empty winner.
"""

import itertools
import logging

import pandas as pd

from components.models import BACKENDS
from utility.dataset import load_members
from utility.parsing import parse_choice
from utility.prompts import CATEGORY_NAMES, PAIRWISE, category_name
from utility.records import check_settings, library_versions, record_run, run_dir

logger = logging.getLogger(__name__)

COLUMNS = ["row_a", "row_b", "category", "item_a", "item_b", "winner", "response"]


def pairs(members: pd.DataFrame, language: str) -> list[tuple]:
    """Return the dataset rows, category and members of every pair of members
    of each category, in dataset order."""
    return [
        (row_a, row_b, category, a, b)
        for category, group in members.groupby("concept", sort=False)
        for (row_a, a), (row_b, b) in itertools.combinations(group[language].items(), 2)
    ]


class Pairwise:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        overwrite: bool,
        backend: str,
        model_tag: str,
        batch_size: int,
        **model_args,
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(results_dir, model_tag, language)
        self.language = language
        self.limit = limit
        self.overwrite = overwrite
        self.backend = backend
        self.batch_size = batch_size
        self.model_args = model_args
        self.prompt = PAIRWISE[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            "backend": backend,
            "model_tag": model_tag,
            "batch_size": batch_size,
            **model_args,
            "prompt": self.prompt,
            "category_names": CATEGORY_NAMES.get(language.capitalize()),
            **library_versions(),
        }

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        done = set()
        if results.exists() and not self.overwrite:
            asked = pd.read_csv(results, usecols=["row_a", "row_b"])
            done = set(asked.itertuples(index=False, name=None))
        members = load_members(self.dataset_path, self.language, self.limit)
        todo = [pair for pair in pairs(members, self.language) if pair[:2] not in done]
        logger.info("%d pairs, %d to ask", len(done) + len(todo), len(todo))
        if not todo:
            return

        llm = BACKENDS[self.backend](
            dataset_path=self.dataset_path,
            batch_size=self.batch_size,
            **self.model_args,
        )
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
            for pair, response in zip(batch, llm.generate(prompts)):
                choice = parse_choice(response, "AB")
                failures += choice is None
                winner = {"A": pair[3], "B": pair[4]}.get(choice)
                rows.append((*pair, winner, response))
            pd.DataFrame(rows, columns=COLUMNS).to_csv(
                results, mode="a", header=not results.exists(), index=False
            )
        logger.info("%d of %d answers could not be parsed", failures, len(todo))
