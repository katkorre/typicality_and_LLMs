"""Experiment 1: rate how typical each member is of its category.

The model answers one prompt per member, in one of four settings. The settings
``likert_7`` and ``likert_5`` ask for an integer on a scale from 1 to 7 and
from 1 to 5, and the answer must be one of the integers of the scale. The
setting ``continuous`` asks for a number between 0 and 1, which may use a
decimal point or a decimal comma. In these three settings, ``results.csv``
holds the dataset rows of the language with the rating and the raw answer of
every member. An answer that cannot be parsed keeps an empty rating.

The setting ``yes_no`` asks whether the member is a prototypical example, and
scores the answers yes and no without generating. ``results.csv`` then holds
the probability and the log-probability of each answer. The log-odds
log P(yes) - log P(no) rank the members without the saturation of
P(yes) / (P(yes) + P(no)), which rounds to exactly 1 above log-odds 36.8. A
probability below about 5e-324 is 0. An API model scores an answer only from
the alternatives of its first token, so an answer can be missing, and the run
reports how many.

With ``prompt_language`` ``english``, the prompt, the category name and the
answers yes and no are in English, while the members keep their language.

Every answer is final, so a run resumes the members that are not scored yet.
The prompts are asked one at a time, so an answer never depends on the other
prompts of a batch.
"""

import logging
import math
from pathlib import Path

import pandas as pd
from cinnamon.registry import RegistrationKey, Registry

from utility.dataset import load_members
from utility.parsing import parse_choice, parse_number
from utility.prompts import (
    CATEGORY_NAMES,
    RATING_PROMPTS,
    YES_NO_ANSWERS,
    category_name,
)
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    prompt_root,
    record_run,
    run_dir,
)

logger = logging.getLogger(__name__)

#: The lowest and the highest rating of each setting that asks for a rating.
SCALES = {"likert_7": (1, 7), "likert_5": (1, 5), "continuous": (0, 1)}
#: The columns of results.csv for the rating and the raw answer, in every
#: setting but yes_no.
RATING_COLUMNS = ["rating", "response"]
#: The columns of results.csv for the probability of yes and of no, then their
#: log-probabilities, in the yes_no setting.
YES_NO_COLUMNS = ["p_yes", "p_no", "logp_yes", "logp_no"]


def parse_rating(response: str, setting: str) -> float | None:
    """Return the rating that ``response`` consists of in ``setting``, or None."""
    low, high = SCALES[setting]
    if setting == "continuous":
        return parse_number(response, low, high)
    choice = parse_choice(response, [str(n) for n in range(low, high + 1)])
    return choice and int(choice)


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
        setting: str,
        overwrite: bool,
        prompt_language: str,
    ):
        self.dataset_path = dataset_path
        root = prompt_root(results_dir, prompt_language) / setting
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
        self.setting = setting
        self.overwrite = overwrite
        self.prompt = RATING_PROMPTS[setting][self.prompt_language.capitalize()]
        self.answers = YES_NO_ANSWERS[self.prompt_language.capitalize()]
        self.columns = YES_NO_COLUMNS if setting == "yes_no" else RATING_COLUMNS
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            "setting": setting,
            **({"answers": self.answers} if setting == "yes_no" else self.decoding),
            **model_settings(model),
            "prompt": self.prompt,
            "category_names": CATEGORY_NAMES.get(self.prompt_language.capitalize()),
            **library_versions(),
        }

    def ask(self, llm, member: str, category: str) -> list:
        """Return the values of one prompt, in the order of ``columns``."""
        prompt = self.prompt.format(member=member, category=category)
        if self.setting == "yes_no":
            logp_yes, logp_no = llm.answer_logprobs(
                prompt, [self.answers["yes"], self.answers["no"]]
            )
            return [math.exp(logp_yes), math.exp(logp_no), logp_yes, logp_no]
        response = llm.generate([prompt], **self.decoding)[0]
        return [parse_rating(response, self.setting), response]

    def load(self, results: Path) -> pd.DataFrame:
        """Return the results to resume, or the members with empty ``columns``.

        The column ``scored`` marks the members with final answers. A column
        whose name holds ``response`` holds text.
        """
        columns = self.columns
        responses = [column for column in columns if "response" in column]
        if results.exists() and not self.overwrite:
            return pd.read_csv(
                results, index_col="row", dtype=dict.fromkeys(responses, str)
            )
        df = load_members(self.dataset_path, self.language, self.limit)
        empty = {
            column: None if column in responses else math.nan for column in columns
        }
        return df.assign(scored=False, **empty)

    def run(self):
        # Only yes_no reads log-probabilities.
        unused = () if self.setting == "yes_no" else ("top_logprobs",)
        check_settings(self.directory, self.settings, self.overwrite, unused=unused)
        results = self.directory / "results.csv"
        df = self.load(results)
        pending = df[~df["scored"]]
        logger.info(f"{len(df)} members, {len(pending)} to rate")
        if not pending.empty:
            llm = Registry.from_key(self.model)
            record_run(self.directory, self.settings, self.overwrite)
            for row, item in pending.iterrows():
                category = category_name(item["concept"], self.prompt_language)
                values = self.ask(llm, item[self.language], category)
                df.loc[row, ["scored", *self.columns]] = (True, *values)
                df.to_csv(results)

        if self.setting == "yes_no":
            p_yes, p_no, logp_yes, logp_no = (df[column] for column in self.columns)
            missing = (logp_yes.isna() | logp_no.isna()).sum()
            low = (p_yes + p_no < 0.5).sum()
            logger.info(
                f"{missing} of {len(df)} members miss an answer probability, and "
                f"{low} put less than half of the probability on yes and no"
            )
        else:
            failures = df[self.columns[0]].isna().sum()
            logger.info(f"{failures} of {len(df)} answers could not be parsed")
