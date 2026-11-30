"""Experiment 3: score whether each member is a prototypical example.

The prompt asks for one word, yes or no. ``results.csv`` holds the dataset
rows of the language, with the probability and the log-probability of each
answer. The log-odds log P(yes) - log P(no) rank the members without the
saturation of P(yes) / (P(yes) + P(no)), which rounds to exactly 1 above
log-odds 36.8. A probability below about 5e-324 is 0.

An API model scores an answer only from the alternatives of its first token,
so an answer can be missing; the run reports how many.
"""

import logging
import math

import pandas as pd

from components.models import BACKENDS
from utility.dataset import load_members
from utility.prompts import (
    CATEGORY_NAMES,
    LOGPROB,
    LOGPROB_ANSWERS,
    category_name,
)
from utility.records import check_settings, library_versions, record_run, run_dir

logger = logging.getLogger(__name__)

COLUMNS = ["p_yes", "p_no", "logp_yes", "logp_no"]


class Logprob:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        overwrite: bool,
        backend: str,
        model_tag: str,
        **model_args,
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(results_dir, model_tag, language)
        self.language = language
        self.limit = limit
        self.overwrite = overwrite
        self.backend = backend
        self.model_args = model_args
        self.prompt = LOGPROB[language.capitalize()]
        self.answers = LOGPROB_ANSWERS[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            "backend": backend,
            "model_tag": model_tag,
            **model_args,
            "prompt": self.prompt,
            "answers": self.answers,
            "category_names": CATEGORY_NAMES.get(language.capitalize()),
            **library_versions(),
        }

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        if results.exists() and not self.overwrite:
            df = pd.read_csv(results, index_col="row")
        else:
            df = load_members(self.dataset_path, self.language, self.limit)
            df = df.assign(scored=False, **dict.fromkeys(COLUMNS, math.nan))
        pending = df[~df["scored"]]
        logger.info("%d members, %d to score", len(df), len(pending))
        if pending.empty:
            return

        llm = BACKENDS[self.backend](dataset_path=self.dataset_path, **self.model_args)
        record_run(self.directory, self.settings, self.overwrite)
        for row, item in pending.iterrows():
            prompt = self.prompt.format(
                member=item[self.language],
                category=category_name(item["concept"], self.language),
            )
            logp_yes, logp_no = llm.answer_logprobs(
                prompt, [self.answers["yes"], self.answers["no"]]
            )
            df.loc[row, ["scored", *COLUMNS]] = (
                True,
                math.exp(logp_yes),
                math.exp(logp_no),
                logp_yes,
                logp_no,
            )
            df.to_csv(results)

        missing = df[["logp_yes", "logp_no"]].isna().any(axis=1).sum()
        low = (df["p_yes"] + df["p_no"] < 0.5).sum()
        logger.info(
            "%d of %d members miss an answer probability, and %d put less than "
            "half of the probability on yes and no",
            missing,
            len(df),
            low,
        )
