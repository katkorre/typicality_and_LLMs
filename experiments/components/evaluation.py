"""Agreement of experiments 1 and 3 with the human norms.

For every setting, model and language with results, the evaluation correlates
the model scores with the human typicality, with Pearson and Spearman
coefficients and their p-values. The setting is a setting of experiment 1 or
a template of experiment 3, and its results lie in
``results_dir/<experiment>/<setting>/<model>/<language>``.

A rating scores a member directly. A yes_no member scores its log-odds
log P(yes) - log P(no), since the ratio P(yes) / (P(yes) + P(no)) saturates
near 0 and 1 and lowers a linear correlation. A fill_gap member has two
scores, its total log-probability and its mean log-probability per token, and
each gives one row.

The evaluation also compares the scales of experiment 1 with the human norms,
which lie between 0 and 1. It maps a rating from 1 to 7 as ``(r - 1) / 6``, a
rating from 1 to 5 as ``(r - 1) / 4``, keeps a continuous rating, and uses the
ratio for yes_no. It reports the mean and median of both, the mean difference
between the model and the humans, and that difference per quartile of human
typicality. It also reports the share of values above 0.9 and below 0.1. A
log-probability has no such scale, so fill_gap reports correlations only.

The results go to ``results_dir/<experiment>/evaluation.csv``, one row per
setting, score, model and language. A row with fewer than four scored
members, the fewest that fill the four quartiles, reports only their number.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from components.rating import SCALES
from utility.dataset import typicality_column

logger = logging.getLogger(__name__)


class Evaluation:
    def __init__(self, results_dir: str, experiment: str, quartiles: list[str]):
        self.directory = Path(results_dir) / experiment
        self.experiment = experiment
        self.quartiles = quartiles

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        """Return, by name, each score to correlate and its value between 0 and
        1, or None without one."""
        if setting in SCALES:
            low, high = SCALES[setting]
            return {"rating": (df["rating"], (df["rating"] - low) / (high - low))}
        if setting == "yes_no":
            odds = df["logp_yes"] - df["logp_no"]
            return {"log_odds": (odds, df["p_yes"] / (df["p_yes"] + df["p_no"]))}
        return {
            "logprob": (df["logprob"], None),
            "mean_logprob": (df["mean_logprob"], None),
        }

    def agreement(
        self, score: pd.Series, unit: pd.Series | None, human: pd.Series
    ) -> dict:
        """Compare a model score, and its value ``unit`` between 0 and 1, with
        the human typicality."""
        keep = score.notna() & human.notna()
        score, human = score[keep], human[keep]
        if len(score) < len(self.quartiles):
            return {"n": len(score)}
        pearson = pearsonr(score, human)
        spearman = spearmanr(score, human)
        row = {
            "n": len(score),
            "pearson_r": pearson.statistic,
            "pearson_p": pearson.pvalue,
            "spearman_r": spearman.statistic,
            "spearman_p": spearman.pvalue,
        }
        if unit is None:
            return row
        unit = unit[keep]
        # Equal norms share a quartile, as with pd.qcut. A tie on a quartile
        # edge can leave a quartile empty, where pd.qcut would raise an error.
        edges = human.quantile([0.25, 0.5, 0.75])
        position = np.searchsorted(edges, human, side="left")
        quartile = pd.Series(np.take(self.quartiles, position), index=human.index)
        difference = unit - human
        by_quartile = difference.groupby(quartile).mean().reindex(self.quartiles)
        return row | {
            "model_mean": unit.mean(),
            "model_median": unit.median(),
            "human_mean": human.mean(),
            "human_median": human.median(),
            "mean_difference": difference.mean(),
            **{f"difference_{name}": by_quartile[name] for name in self.quartiles},
            "model_above_0.9": (unit > 0.9).mean(),
            "model_below_0.1": (unit < 0.1).mean(),
            "human_above_0.9": (human > 0.9).mean(),
            "human_below_0.1": (human < 0.1).mean(),
        }

    def run(self):
        rows = []
        for path in sorted(self.directory.glob("*/*/*/results.csv")):
            setting, model, language = path.parts[-4:-1]
            df = pd.read_csv(path, index_col="row")
            human = df[typicality_column(language)]
            for name, (score, unit) in self.scores(df, setting).items():
                rows.append(
                    {
                        "setting": setting,
                        "score": name,
                        "model": model,
                        "language": language,
                        **self.agreement(score, unit, human),
                    }
                )
        if not rows:
            raise FileNotFoundError(f"no results under {self.directory}")
        table = pd.DataFrame(rows)
        table.to_csv(self.directory / "evaluation.csv", index=False)
        logger.info(f"{self.directory / 'evaluation.csv'}\n{table.to_string()}")
