"""Experiment 1: rate how typical each member is of its category, from 1 to 7.

The model answers once per member, and the answer must be one of ``choices``.
``results.csv`` holds the dataset rows of the language with the rating and the
raw answer of every member. An answer that cannot be parsed is final and keeps
an empty rating. The prompts are asked one at a time, so an answer never
depends on the other prompts of a batch.
"""

import logging
import math

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.parsing import parse_choice
from utility.prompts import CATEGORY_NAMES, RATING_PROMPTS, category_name
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)


class Rating:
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
        self.prompt = RATING_PROMPTS[language.capitalize()]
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

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        if results.exists() and not self.overwrite:
            df = pd.read_csv(results, index_col="row", dtype={"response": str})
        else:
            df = load_members(self.dataset_path, self.language, self.limit)
            df = df.assign(rating=math.nan, response=None)
        pending = df[df["response"].isna()]
        logger.info(f"{len(df)} members, {len(pending)} to rate")
        if pending.empty:
            return

        llm = Registry.from_key(self.model)
        record_run(self.directory, self.settings, self.overwrite)
        for row, item in pending.iterrows():
            prompt = self.prompt.format(
                member=item[self.language],
                category=category_name(item["concept"], self.language),
            )
            response = llm.generate([prompt], **self.decoding)[0]
            choice = parse_choice(response, self.choices)
            df.loc[row, ["rating", "response"]] = choice and int(choice), response
            df.to_csv(results)

        failures = df["rating"].isna().sum()
        logger.info(f"{failures} of {len(df)} answers could not be parsed")
