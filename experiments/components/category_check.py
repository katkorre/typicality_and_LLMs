"""Check whether the language of the category name changes the answers.

The settings of experiment 1 name the category in the language of the prompt,
for example ``Möbel`` for ``furniture``. This check asks the prompt of one
setting twice per member, once with the translated category name and once
with the English one, and keeps everything else equal. The settings decode
without sampling, so any difference comes from the name.

``results.csv`` holds the dataset rows of the language, the translated name,
and the columns of the setting with each name, suffixed with ``_translated``
and ``_english``. ``summary.csv`` compares the two names over the members
whose name differs between the two languages, since an identical name gives
an identical prompt. A rating setting compares the ratings, and the yes_no
setting compares the log-odds log P(yes) - log P(no). A comparison counts only
the members with both scores, and the summary reports how many scores exist
with each name.
"""

import logging

import numpy as np
import pandas as pd
from cinnamon.registry import Registry
from scipy.stats import spearmanr

from components.rating import Rating
from utility.dataset import typicality_column
from utility.prompts import category_name
from utility.records import check_settings, record_run

logger = logging.getLogger(__name__)


class CategoryCheck(Rating):
    #: The two names of a category, which suffix the columns of each answer.
    names = ("translated", "english")

    @property
    def named_columns(self) -> list[str]:
        """The columns of the setting with each name, translated first."""
        return [f"{column}_{name}" for name in self.names for column in self.columns]

    def scores(self, df: pd.DataFrame, name: str) -> pd.Series:
        """Return the rating, or the log-odds, of every member with ``name``."""
        if self.setting == "yes_no":
            _, _, logp_yes, logp_no = self.columns
            return df[f"{logp_yes}_{name}"] - df[f"{logp_no}_{name}"]
        return df[f"{self.columns[0]}_{name}"]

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
        translated, english = (self.scores(changed, name) for name in self.names)
        if self.setting == "yes_no":
            agreement = {"flipped": self.flipped(translated, english)}
        else:
            agreement = {"same": self.same(translated, english)}
        return {
            "members": len(df),
            "changed_name": len(changed),
            "scored_translated": int(translated.notna().sum()),
            "scored_english": int(english.notna().sum()),
            **agreement,
            "abs_diff": (translated - english).abs().mean(),
            "spearman": self.spearman(translated, english),
            "human_translated": self.spearman(translated, human),
            "human_english": self.spearman(english, human),
        }

    def run(self):
        check_settings(self.directory, self.settings, self.overwrite)
        results = self.directory / "results.csv"
        df = self.load(results, self.named_columns)
        translated = df["concept"].map(lambda c: category_name(c, self.language))
        df["category_translated"] = translated
        pending = df[~df["scored"]]
        logger.info(f"{len(df)} members, {len(pending)} to check")
        if not pending.empty:
            llm = Registry.from_key(self.model)
            record_run(self.directory, self.settings, self.overwrite)
            for row, item in pending.iterrows():
                member = item[self.language]
                values = [
                    *self.ask(llm, member, item["category_translated"]),
                    *self.ask(llm, member, item["concept"]),
                ]
                df.loc[row, ["scored", *self.named_columns]] = (True, *values)
                df.to_csv(results)

        summary = pd.DataFrame([self.summarize(df)])
        summary.to_csv(self.directory / "summary.csv", index=False)
        logger.info(f"{self.directory}\n{summary.T.to_string(header=False)}")
