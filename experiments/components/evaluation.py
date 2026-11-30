"""Agreement of the rating and logprob experiments with the human norms.

For every model and language with results, the evaluation correlates the model
scores with the human typicality, with Pearson and Spearman coefficients and
their p-values. A rating scores a member directly. A logprob member scores its
log-odds log P(yes) - log P(no), since the ratio P(yes) / (P(yes) + P(no))
saturates near 0 and 1 and lowers a linear correlation.

The evaluation also compares the two scales. It maps a rating from 1 to 7 to
the interval from 0 to 1, as the human norms are, and uses the ratio for
logprob. It reports the mean and median of both, the mean difference between
the model and the humans, and that difference per quartile of human
typicality. It also reports the share of values above 0.9 and below 0.1.

The results go to ``results_dir/<experiment>/evaluation.csv``, one row per
model and language. A model and language with fewer than four scored members,
the fewest that fill the four quartiles, report only their number of members.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from utility.dataset import typicality_column

logger = logging.getLogger(__name__)


class Evaluation:
    def __init__(self, results_dir: str, experiment: str, quartiles: list[str]):
        self.directory = Path(results_dir) / experiment
        self.experiment = experiment
        self.quartiles = quartiles

    def scores(self, df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Return the score to correlate and its value between 0 and 1."""
        if self.experiment == "rating":
            return df["rating"], (df["rating"] - 1) / 6
        odds = df["logp_yes"] - df["logp_no"]
        return odds, df["p_yes"] / (df["p_yes"] + df["p_no"])

    def agreement(self, df: pd.DataFrame, language: str) -> dict:
        """Compare the model scores in ``df`` with the human typicality."""
        score, unit = self.scores(df)
        human = df[typicality_column(language)]
        keep = score.notna() & human.notna()
        score, unit, human = score[keep], unit[keep], human[keep]
        if len(score) < len(self.quartiles):
            return {"n": len(score)}
        pearson = pearsonr(score, human)
        spearman = spearmanr(score, human)
        # Equal norms share a quartile, as with pd.qcut. A tie on a quartile
        # edge can leave a quartile empty, where pd.qcut would raise an error.
        edges = human.quantile([0.25, 0.5, 0.75])
        position = np.searchsorted(edges, human, side="left")
        quartile = pd.Series(np.take(self.quartiles, position), index=human.index)
        difference = unit - human
        by_quartile = difference.groupby(quartile).mean().reindex(self.quartiles)
        return {
            "n": len(score),
            "pearson_r": pearson.statistic,
            "pearson_p": pearson.pvalue,
            "spearman_r": spearman.statistic,
            "spearman_p": spearman.pvalue,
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
        for path in sorted(self.directory.glob("*/*/results.csv")):
            model, language = path.parent.parent.name, path.parent.name
            df = pd.read_csv(path, index_col="row")
            rows.append(
                {"model": model, "language": language, **self.agreement(df, language)}
            )
        if not rows:
            raise FileNotFoundError(f"no results under {self.directory}")
        table = pd.DataFrame(rows)
        table.to_csv(self.directory / "evaluation.csv", index=False)
        logger.info(f"{self.directory / 'evaluation.csv'}\n{table.to_string()}")
