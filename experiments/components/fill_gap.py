"""Experiment 3: score each member as the completion of a sentence with a gap.

A template holds an incomplete sentence about the category, such as
``One example of a bird is ___.``, and the model receives it as the prompt.
Each member is scored by teacher forcing its tokens as the answer, so nothing
is generated or sampled. ``results.csv`` holds the dataset rows of the
language with the log-probability of the member, its number of tokens, and
their ratio, the mean log-probability per token. The mean corrects for the
length of the member, since every further token lowers the total.

Only a model that scores its whole answer runs this experiment. An API model
returns the alternatives of the first answer token only.
"""

import logging
import math
from pathlib import Path

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.prompts import (
    CATEGORY_NAMES,
    FILL_GAP_PROMPTS,
    category_name,
    indefinite_article,
)
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)

#: The columns of results.csv: the total log-probability of the member, its
#: number of tokens and their ratio.
COLUMNS = ["logprob", "tokens", "mean_logprob"]


class FillGap:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        language: str,
        limit: int | None,
        model: RegistrationKey,
        template: str,
        overwrite: bool,
    ):
        self.dataset_path = dataset_path
        self.directory = run_dir(str(Path(results_dir) / template), model, language)
        self.language = language
        self.limit = limit
        self.model = model
        self.template = template
        self.overwrite = overwrite
        self.prompt = FILL_GAP_PROMPTS[template][language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            "template": template,
            **model_settings(model),
            "prompt": self.prompt,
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
        logger.info(f"{len(df)} members, {len(pending)} to score")
        if pending.empty:
            return

        llm = Registry.from_key(self.model)
        record_run(self.directory, self.settings, self.overwrite)
        for row, item in pending.iterrows():
            category = category_name(item["concept"], self.language)
            prompt = self.prompt.format(
                category=category, article=indefinite_article(category)
            )
            logprob, tokens = llm.completion_logprob(prompt, item[self.language])
            df.loc[row, ["scored", *COLUMNS]] = (
                True,
                logprob,
                tokens,
                logprob / tokens,
            )
            df.to_csv(results)
