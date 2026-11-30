"""Experiment 3: score whether each member is a prototypical example.

The prompt asks for one word, yes or no. ``results.csv`` holds the dataset
rows of the language with, in the order of ``columns``, the probability and
the log-probability of each answer. The log-odds log P(yes) - log P(no) rank
the members without the saturation of P(yes) / (P(yes) + P(no)), which rounds
to exactly 1 above log-odds 36.8. A probability below about 5e-324 is 0.

An API model scores an answer only from the alternatives of its first token,
so an answer can be missing; the run reports how many.
"""

import logging
import math

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.prompts import (
    CATEGORY_NAMES,
    LOGPROB_ANSWERS,
    LOGPROB_PROMPTS,
    category_name,
)
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)


class Logprob:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        model: RegistrationKey,
        overwrite: bool,
        columns: list[str],
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(results_dir, model, language)
        self.language = language
        self.limit = limit
        self.model = model
        self.overwrite = overwrite
        self.columns = columns
        self.prompt = LOGPROB_PROMPTS[language.capitalize()]
        self.answers = LOGPROB_ANSWERS[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            **model_settings(model),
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
            df = df.assign(scored=False, **dict.fromkeys(self.columns, math.nan))
        pending = df[~df["scored"]]
        logger.info(f"{len(df)} members, {len(pending)} to score")
        if pending.empty:
            return

        llm = Registry.from_key(self.model)
        record_run(self.directory, self.settings, self.overwrite)
        for row, item in pending.iterrows():
            prompt = self.prompt.format(
                member=item[self.language],
                category=category_name(item["concept"], self.language),
            )
            logp_yes, logp_no = llm.answer_logprobs(
                prompt, [self.answers["yes"], self.answers["no"]]
            )
            values = [math.exp(logp_yes), math.exp(logp_no), logp_yes, logp_no]
            df.loc[row, ["scored", *self.columns]] = (True, *values)
            df.to_csv(results)

        p_yes, p_no, logp_yes, logp_no = (df[column] for column in self.columns)
        missing = (logp_yes.isna() | logp_no.isna()).sum()
        low = (p_yes + p_no < 0.5).sum()
        logger.info(
            f"{missing} of {len(df)} members miss an answer probability, and "
            f"{low} put less than half of the probability on yes and no"
        )
