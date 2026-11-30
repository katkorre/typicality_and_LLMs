"""Experiment 1: rate how typical each member is of its category, from 1 to 7.

The model answers once per member, and the answer must be a single digit from
1 to 7. ``results.csv`` holds the dataset rows of the language, with the
rating and the raw answer of every member. An answer that cannot be parsed is
final and keeps an empty rating.

Every member samples with ``seed`` plus its dataset row, so its answer does not
depend on the members scored before it. A Hugging Face model in deterministic
mode then repeats every answer on the same hardware and software.
"""

import logging
import math

import pandas as pd

from components.models import BACKENDS
from utility.dataset import load_members
from utility.parsing import parse_choice
from utility.prompts import CATEGORY_NAMES, RATING, category_name
from utility.records import check_settings, library_versions, record_run, run_dir

logger = logging.getLogger(__name__)

RATINGS = "1234567"


class Rating:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        seed: int,
        overwrite: bool,
        backend: str,
        model_tag: str,
        **model_args,
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(results_dir, model_tag, language)
        self.language = language
        self.limit = limit
        self.seed = seed
        self.overwrite = overwrite
        self.backend = backend
        self.model_args = model_args
        self.prompt = RATING[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            "seed": seed,
            "backend": backend,
            "model_tag": model_tag,
            **model_args,
            "prompt": self.prompt,
            "category_names": CATEGORY_NAMES.get(language.capitalize()),
            **library_versions(),
        }

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        if results.exists() and not self.overwrite:
            df = pd.read_csv(results, index_col="row", dtype={"response": str})
        else:
            df = load_members(self.dataset_path, self.language, self.limit)
            df = df.assign(rating=math.nan, response=None)
        pending = df[df["response"].isna()]
        logger.info("%d members, %d to rate", len(df), len(pending))
        if pending.empty:
            return

        llm = BACKENDS[self.backend](dataset_path=self.dataset_path, **self.model_args)
        record_run(self.directory, self.settings, self.overwrite)
        for row, item in pending.iterrows():
            llm.reseed(self.seed + row)
            prompt = self.prompt.format(
                member=item[self.language],
                category=category_name(item["concept"], self.language),
            )
            response = llm.generate([prompt])[0]
            choice = parse_choice(response, RATINGS)
            df.loc[row, ["rating", "response"]] = choice and int(choice), response
            df.to_csv(results)

        failures = df["rating"].isna().sum()
        logger.info("%d of %d answers could not be parsed", failures, len(df))
