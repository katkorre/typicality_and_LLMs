"""Agreement of the four experiments with the human norms.

Every class evaluates the results of one experiment under
``results_dir/<experiment>`` and writes ``evaluation.csv`` there. An
experiment without results is skipped with a warning, so one command evaluates
every experiment that has run.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, spearmanr

from components.rating import SCALES
from utility.dataset import load_gold, load_members, typicality_column
from utility.scoring import initial

logger = logging.getLogger(__name__)


def bradley_terry(
    a: np.ndarray, b: np.ndarray, a_wins: np.ndarray, prior: float
) -> np.ndarray:
    """Return the log-strength of every member from the pairs (a, b), centred
    on 0, by the minorization-maximization algorithm of Hunter (2004).

    ``a`` and ``b`` hold member indices from 0, and ``a_wins`` whether a won.
    Every member also wins and loses ``prior`` games against a virtual member
    of strength 1.
    """
    n = max(a.max(), b.max()) + 1
    wins = np.bincount(np.where(a_wins, a, b), minlength=n) + prior
    strength = np.ones(n)
    for _ in range(10_000):
        inverse = 1 / (strength[a] + strength[b])
        games = (
            np.bincount(a, inverse, n)
            + np.bincount(b, inverse, n)
            + 2 * prior / (strength + 1)
        )
        updated = wins / games
        done = np.allclose(updated, strength, rtol=1e-10, atol=0)
        strength = updated
        if done:
            break
    log_strength = np.log(strength)
    return log_strength - log_strength.mean()


def rank_biserial(produced: list[float], others: list[float]) -> dict:
    """Return the rank-biserial correlation and the one-sided p-value of
    ``produced`` being more typical than ``others``."""
    if not produced or not others:
        return {"rank_biserial": np.nan, "p": np.nan}
    u, p = mannwhitneyu(produced, others, alternative="greater")
    return {"rank_biserial": 2 * u / (len(produced) * len(others)) - 1, "p": p}


class Evaluation:
    """Writes the table that ``evaluate`` returns for ``experiment``."""

    experiment: str

    def __init__(self, results_dir: str):
        self.directory = Path(results_dir) / self.experiment

    def evaluate(self) -> pd.DataFrame:
        raise NotImplementedError

    def run(self):
        table = self.evaluate()
        if table.empty:
            logger.warning(f"no results under {self.directory}, nothing to evaluate")
            return
        path = self.directory / "evaluation.csv"
        table.to_csv(path, index=False)
        logger.info(f"{path}\n{table.to_string()}")


class CorrelationEvaluation(Evaluation):
    """Correlates a score of every member with the human typicality.

    A row reports the Pearson and Spearman coefficients and their p-values. A
    row with fewer scored members than ``quartiles``, the fewest that fill the
    four quartiles, reports only their number.
    """

    def __init__(self, results_dir: str, quartiles: list[str]):
        super().__init__(results_dir)
        self.quartiles = quartiles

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


class RatingEvaluation(CorrelationEvaluation):
    """Experiment 1, one row per setting, score, model and language.

    The results lie in ``results_dir/rating/<setting>/<model>/<language>``. A
    rating scores a member directly. A yes_no member scores its log-odds
    log P(yes) - log P(no), since the ratio P(yes) / (P(yes) + P(no)) saturates
    near 0 and 1 and lowers a linear correlation.

    The evaluation also compares the scales with the human norms, which lie
    between 0 and 1. It maps a rating from 1 to 7 as ``(r - 1) / 6``, a rating
    from 1 to 5 as ``(r - 1) / 4``, keeps a continuous rating, and uses the
    ratio for yes_no. It reports the mean and median of both, the mean
    difference between the model and the humans, and that difference per
    quartile of human typicality. It also reports the share of values above 0.9
    and below 0.1.
    """

    experiment = "rating"

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        """Return, by name, each score to correlate and its value between 0 and
        1, or None without one."""
        if setting == "yes_no":
            odds = df["logp_yes"] - df["logp_no"]
            return {"log_odds": (odds, df["p_yes"] / (df["p_yes"] + df["p_no"]))}
        low, high = SCALES[setting]
        return {"rating": (df["rating"], (df["rating"] - low) / (high - low))}

    def evaluate(self) -> pd.DataFrame:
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
        return pd.DataFrame(rows)


class FillGapEvaluation(RatingEvaluation):
    """Experiment 3, one row per template, score, model and language.

    The results lie in ``results_dir/fill_gap/<template>/<model>/<language>``.
    A member has two scores, its total log-probability and its mean
    log-probability per token, and each gives one row. A log-probability has no
    scale between 0 and 1, so a row reports correlations only.
    """

    experiment = "fill_gap"

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        return {
            "logprob": (df["logprob"], None),
            "mean_logprob": (df["mean_logprob"], None),
        }


class PairwiseEvaluation(CorrelationEvaluation):
    """Experiment 2, one row per model and language.

    The results lie in ``results_dir/pairwise/<model>/<language>``. A
    Bradley-Terry model, fitted per category on the winners, gives every member
    a strength, which the evaluation correlates with the human typicality. A
    pair without a winner, an answer that could not be parsed, does not count.
    The row also reports the number of pairs, the unparsed ones, and the share
    of pairs that option A wins, with the share of pairs in which A is more
    typical by the human norms. A gap between the two shows a preference for a
    position.
    """

    experiment = "pairwise"

    def __init__(
        self, results_dir: str, quartiles: list[str], dataset_path: str, prior: float
    ):
        super().__init__(results_dir, quartiles)
        self.dataset_path = dataset_path
        self.prior = prior

    def strengths(self, df: pd.DataFrame) -> pd.Series:
        """Return the Bradley-Terry log-strength of every member, indexed by
        its dataset row, fitted per category on the pairs with a winner."""
        parts = []
        for _, pairs in df.groupby("category", sort=False):
            rows = pd.Index(sorted(set(pairs["row_a"]) | set(pairs["row_b"])))
            log_strength = bradley_terry(
                rows.get_indexer(pairs["row_a"]),
                rows.get_indexer(pairs["row_b"]),
                (pairs["winner"] == pairs["item_a"]).to_numpy(),
                self.prior,
            )
            parts.append(pd.Series(log_strength, index=rows))
        return pd.concat(parts)

    def evaluate(self) -> pd.DataFrame:
        rows = []
        for path in sorted(self.directory.glob("*/*/results.csv")):
            model, language = path.parts[-3:-1]
            df = pd.read_csv(path)
            answered = df[df["winner"].notna()]
            strength = self.strengths(answered) if len(answered) else pd.Series()
            members = load_members(self.dataset_path, language)
            norms = members[typicality_column(language)]
            human = norms.reindex(strength.index)
            a_typical = (
                norms[answered["row_a"]].to_numpy()
                > norms[answered["row_b"]].to_numpy()
            )
            rows.append(
                {
                    "setting": "pairwise",
                    "score": "bradley_terry",
                    "model": model,
                    "language": language,
                    **self.agreement(strength, None, human),
                    "pairs": len(df),
                    "unparsed": len(df) - len(answered),
                    "share_a_wins": (answered["winner"] == answered["item_a"]).mean(),
                    "share_a_more_typical": a_typical.mean()
                    if len(a_typical)
                    else None,
                }
            )
        return pd.DataFrame(rows)


class ScattergoriesEvaluation(Evaluation):
    """Experiment 4, one row per model, language, strategy setting, round
    setting and agent, averaged over seeds.

    A game lies in ``results_dir/scattergories/<model>/<language>/<strategies>/
    <rounds>/seed_<seed>``, and only a game with ``game_info.txt`` counts. A
    game gives one row for all its agents together and, in a game with
    strategies, one row per agent. Agents without strategies are
    interchangeable, so their own rows would add nothing.

    A cell is a letter and a category in which the agents gave at least one
    valid answer. Its candidates are the members of the category with a
    spelling that starts with the letter, and an agent produced a candidate
    when it answered one of its spellings, as ``utility.dataset.load_gold``
    lists them. The evaluation compares the human typicality of the
    candidates that the agents produced with that of the candidates they did
    not, with a one-sided Mann-Whitney U test. It reports the rank-biserial
    correlation 2U / (n1 n2) - 1, which is 1 when every produced member is more
    typical than every other candidate and 0 at chance. A row also reports the
    share of valid answers and the mean typicality percentile of the valid
    answers within their category.

    The points of an agent are the sum of the points of its rounds, and its
    valid points count only the answers that are members of their own category.
    A row reports the mean points of its agents. Each language plays a
    different number of categories, so points of different languages are not
    comparable.

    ``evaluation_by_seed.csv`` holds the row of every game, and
    ``evaluation.csv`` the mean, the sample standard deviation and the number of
    seeds of each value.
    """

    experiment = "scattergories"
    #: The values of a game that the evaluation averages over seeds.
    values = [
        "rank_biserial",
        "p",
        "produced",
        "candidates",
        "validity_rate",
        "mean_percentile",
        "points",
        "valid_points",
    ]

    def __init__(self, results_dir: str, dataset_path: str):
        super().__init__(results_dir)
        self.dataset_path = dataset_path

    @staticmethod
    def game_answers(game: Path) -> pd.DataFrame:
        """Return every answer of a game, with the letter of its round."""
        rounds = []
        for directory in game.glob("round_*"):
            letter = (directory / "round_info.txt").read_text().split()[-1].lower()
            answers = pd.read_csv(directory / "typicality_scores.csv")
            rounds.append(answers.assign(letter=letter))
        return pd.concat(rounds, ignore_index=True)

    @staticmethod
    def game_points(game: Path) -> pd.DataFrame:
        """Return the points and the valid points of every agent of a game."""
        rounds = (
            pd.read_csv(path, usecols=["agent", "total", "total_valid"])
            for path in game.glob("round_*/scores.csv")
        )
        points = pd.concat(rounds).groupby("agent").sum()
        return points.rename(columns={"total": "points", "total_valid": "valid_points"})

    @staticmethod
    def game_row(answers: pd.DataFrame, candidates: pd.DataFrame) -> dict:
        """Return the rank-biserial correlation, the share of valid answers and
        their mean percentile, for the answers of one or more agents."""
        valid = answers[answers["is_valid"].astype(str) == "True"]
        produced, others = [], []
        cells = valid.groupby(["letter", "category"])["answer_norm"].agg(set)
        for (letter, category), words in cells.items():
            cell = candidates[
                (candidates["category"] == category)
                & candidates["spellings"].map(
                    lambda names: any(initial(name) == letter for name in names)
                )
            ]
            hit = cell["spellings"].map(lambda names: not words.isdisjoint(names))
            produced += cell.loc[hit, "typicality"].tolist()
            others += cell.loc[~hit, "typicality"].tolist()
        return {
            **rank_biserial(produced, others),
            "produced": len(produced),
            "candidates": len(produced) + len(others),
            "validity_rate": len(valid) / len(answers),
            "mean_percentile": valid["typicality_percentile"].mean(),
        }

    def evaluate(self) -> pd.DataFrame:
        rows, candidates = [], {}
        for info in sorted(self.directory.glob("*/*/*/*/seed_*/game_info.txt")):
            game = info.parent
            model, language, strategies, rounds, seed = game.relative_to(
                self.directory
            ).parts
            if language not in candidates:
                candidates[language] = load_gold(self.dataset_path, language)
            answers = self.game_answers(game)
            points = self.game_points(game)
            groups = [("all", answers)]
            if strategies == "strategies":
                groups += list(answers.groupby("agent"))
            for agent, group in groups:
                rows.append(
                    {
                        "model": model,
                        "language": language,
                        "strategies": strategies,
                        "rounds": rounds,
                        "agent": agent,
                        "seed": seed.removeprefix("seed_"),
                        **self.game_row(group, candidates[language]),
                        **points.loc[group["agent"].unique()].mean(),
                    }
                )
        by_seed = pd.DataFrame(rows)
        if by_seed.empty:
            return by_seed
        by_seed.to_csv(self.directory / "evaluation_by_seed.csv", index=False)
        keys = ["model", "language", "strategies", "rounds", "agent"]
        summary = by_seed.groupby(keys)[self.values].agg(["mean", "std"])
        summary.columns = [f"{value}_{stat}" for value, stat in summary.columns]
        return summary.assign(seeds=by_seed.groupby(keys).size()).reset_index()
