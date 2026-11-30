"""Check whether the language of the category name changes the answers.

The rating and logprob experiments name the category in the language of the
prompt, for example ``Möbel`` for ``furniture``. This check asks both prompts
of every member twice, once with the translated category name and once with
the English one, and keeps everything else equal. Both experiments decode
without sampling, so any difference comes from the name.

``results.csv`` holds the dataset rows of the language, the translated name
and, in the order of ``columns``, the rating and raw answer with each name and
the yes and no log-probabilities with each name. ``summary.csv`` compares the
two names over the members whose name differs between the two languages,
since an identical name gives an identical prompt. A comparison counts only
the members with both answers, and the summary reports how many ratings
parsed with each name.
"""

import logging

import numpy as np
import pandas as pd
from cinnamon.registry import RegistrationKey, Registry
from scipy.stats import spearmanr

from utility.dataset import load_members, typicality_column
from utility.parsing import parse_choice
from utility.prompts import (
    CATEGORY_NAMES,
    LOGPROB_ANSWERS,
    LOGPROB_PROMPTS,
    RATING_PROMPTS,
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


class CategoryCheck:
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
        self.rating = RATING_PROMPTS[language.capitalize()]
        self.logprob = LOGPROB_PROMPTS[language.capitalize()]
        self.answers = LOGPROB_ANSWERS[language.capitalize()]
        self.settings = {
            "dataset_path": dataset_path,
            "language": language,
            "limit": limit,
            **self.decoding,
            "choices": choices,
            **model_settings(model),
            "rating_prompt": self.rating,
            "logprob_prompt": self.logprob,
            "answers": self.answers,
            "category_names": CATEGORY_NAMES.get(language.capitalize()),
            **library_versions(),
        }

    def rate(self, llm, member: str, category: str) -> tuple:
        """Return the rating, or None, and the raw answer of one rating prompt."""
        prompt = self.rating.format(member=member, category=category)
        response = llm.generate([prompt], **self.decoding)[0]
        choice = parse_choice(response, self.choices)
        return (choice and int(choice)), response

    def score(self, llm, member: str, category: str) -> list[float]:
        """Return the yes and no log-probabilities of one logprob prompt."""
        prompt = self.logprob.format(member=member, category=category)
        return llm.answer_logprobs(prompt, [self.answers["yes"], self.answers["no"]])

    @staticmethod
    def same(a: pd.Series, b: pd.Series) -> float:
        """Share of identical values among the members with both values."""
        keep = a.notna() & b.notna()
        return (a[keep] == b[keep]).mean()

    @staticmethod
    def flipped(a: pd.Series, b: pd.Series) -> float:
        """Share of members whose more likely answer, yes or no, changes."""
        keep = a.notna() & b.notna()
        return (np.sign(a[keep]) != np.sign(b[keep])).mean()

    @staticmethod
    def spearman(a: pd.Series, b: pd.Series) -> float:
        keep = a.notna() & b.notna()
        return spearmanr(a[keep], b[keep]).statistic if keep.sum() > 2 else np.nan

    def summarize(self, df: pd.DataFrame) -> dict:
        """Compare the two names over the members whose name changes."""
        changed = df[df["category_translated"] != df["concept"]]
        human = changed[typicality_column(self.language)]
        (
            translated,
            _,
            english,
            _,
            yes_translated,
            no_translated,
            yes_english,
            no_english,
        ) = (changed[column] for column in self.columns)
        odds_translated = yes_translated - no_translated
        odds_english = yes_english - no_english
        return {
            "members": len(df),
            "changed_name": len(changed),
            "rating_parsed_translated": int(translated.notna().sum()),
            "rating_parsed_english": int(english.notna().sum()),
            "rating_same": self.same(translated, english),
            "rating_abs_diff": (translated - english).abs().mean(),
            "rating_spearman": self.spearman(translated, english),
            "rating_human_translated": self.spearman(translated, human),
            "rating_human_english": self.spearman(english, human),
            "logodds_abs_diff": (odds_translated - odds_english).abs().mean(),
            "logodds_flipped": self.flipped(odds_translated, odds_english),
            "logodds_spearman": self.spearman(odds_translated, odds_english),
            "logodds_human_translated": self.spearman(odds_translated, human),
            "logodds_human_english": self.spearman(odds_english, human),
        }

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        responses = [column for column in self.columns if "response" in column]
        if results.exists() and not self.overwrite:
            df = pd.read_csv(
                results, index_col="row", dtype=dict.fromkeys(responses, str)
            )
        else:
            df = load_members(self.dataset_path, self.language, self.limit)
            translated = df["concept"].map(lambda c: category_name(c, self.language))
            df = df.assign(
                category_translated=translated, **dict.fromkeys(self.columns)
            )
        pending = df[df[responses[0]].isna()]
        logger.info(f"{len(df)} members, {len(pending)} to check")
        if not pending.empty:
            llm = Registry.from_key(self.model)
            record_run(self.directory, self.settings, self.overwrite)
            for row, item in pending.iterrows():
                member = item[self.language]
                translated, english = item["category_translated"], item["concept"]
                df.loc[row, self.columns] = (
                    *self.rate(llm, member, translated),
                    *self.rate(llm, member, english),
                    *self.score(llm, member, translated),
                    *self.score(llm, member, english),
                )
                df.to_csv(results)

        summary = pd.DataFrame([self.summarize(df)])
        summary.to_csv(self.directory / "summary.csv", index=False)
        logger.info(f"{self.directory}\n{summary.T.to_string(header=False)}")
