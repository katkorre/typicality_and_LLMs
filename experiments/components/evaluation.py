"""Agreement of the four experiments with the human norms.

Every class evaluates the results of one experiment under
``results_dir/<experiment>`` and writes ``evaluation.csv`` there. An
experiment without results is skipped with a warning, so one command evaluates
every experiment that has run.
"""

import functools
import itertools
import logging
import re
import warnings
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from cinnamon.registry import RegistrationKey, Registry
from scipy.stats import chi2, mannwhitneyu, pearsonr, rankdata, spearmanr
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from components.neurons import correlations, load_recording
from components.pairwise import CHOICES
from components.rating import SCALES, parse_rating
from utility.dataset import LANGUAGE_CODES, load_gold, load_members, typicality_column
from utility.parsing import PARSE_STATUSES, parse_answer, parse_choice
from utility.records import prompt_root
from utility.scoring import initial

logger = logging.getLogger(__name__)


def bradley_terry(
    a: np.ndarray,
    b: np.ndarray,
    a_wins: np.ndarray,
    prior: float,
    position: bool = False,
) -> tuple[np.ndarray, float]:
    """Return the log-strength of every member from the pairs (a, b), centred
    on 0, and the advantage of option A, by the minorization-maximization
    algorithm of Hunter (2004).

    ``a`` and ``b`` hold member indices from 0, and ``a_wins`` whether a won.
    Every member also wins and loses ``prior`` games against a virtual member
    of strength 1, which take no position. With ``position``, option A wins
    with probability theta * s_a / (theta * s_a + s_b), as a home team does in
    the model of Hunter (2004), and theta is fitted. The strengths then do not
    absorb a preference for a position. Without ``position``, theta stays 1.
    """
    n = max(a.max(), b.max()) + 1
    wins = np.bincount(np.where(a_wins, a, b), minlength=n) + prior
    strength, theta = np.ones(n), 1.0
    # The algorithm converges linearly, in several thousand iterations on the
    # pairs of one model and language.
    for _ in range(100_000):
        inverse = 1 / (theta * strength[a] + strength[b])
        games = (
            np.bincount(a, theta * inverse, n)
            + np.bincount(b, inverse, n)
            + 2 * prior / (strength + 1)
        )
        updated = wins / games
        done = np.allclose(updated, strength, rtol=1e-10, atol=0)
        strength = updated
        if position:
            expected = strength[a] / (theta * strength[a] + strength[b])
            updated_theta = a_wins.sum() / expected.sum()
            done = done and np.isclose(updated_theta, theta, rtol=1e-10, atol=0)
            theta = updated_theta
        if done:
            break
    else:
        logger.warning("Bradley-Terry did not converge in 100000 iterations")
    log_strength = np.log(strength)
    return log_strength - log_strength.mean(), float(theta)


def reparse(
    responses: pd.Series,
    parse: Callable[[str], object],
    first_line: bool,
    frames: Iterable[str] = (),
) -> tuple[pd.Series, dict]:
    """Parse every raw answer again, and return the values and the number of
    answers of each status of ``PARSE_STATUSES``.

    An exact answer keeps its value, and so does a framed answer, which only
    ``frames`` produce. A first-line answer keeps its value only when
    ``first_line`` holds, and an invalid answer, a generation error, never has
    one. A missing answer is invalid.
    """
    parsed = [
        parse_answer(text, parse, frames) for text in responses.fillna("").astype(str)
    ]
    values = pd.Series([value for value, _ in parsed], index=responses.index)
    status = pd.Series([status for _, status in parsed], index=responses.index)
    keep = status.isin(["exact", "framed"]) | (status.eq("first_line") & first_line)
    counts = {name: int(status.eq(name).sum()) for name in PARSE_STATUSES}
    return values.where(keep), counts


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
        self.directory.mkdir(parents=True, exist_ok=True)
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

    def members(self) -> list[dict]:
        """Return one entry per setting, score, model and language.

        An entry holds those four names, a ``table`` and its ``counts``. The
        table is indexed by dataset row and holds the model ``score``, the
        ``human`` typicality and the ``concept`` of every member, and the
        ``unit`` value of the score between 0 and 1 when it has one. The counts
        are further fields of the evaluation row. A pairwise entry also holds
        the ``winners``, option A or B, indexed by the rows of both members.
        """
        raise NotImplementedError

    def evaluate(self) -> pd.DataFrame:
        rows = []
        for entry in self.members():
            table = entry["table"]
            rows.append(
                {
                    name: entry[name]
                    for name in ("setting", "score", "model", "language")
                }
                | self.agreement(table["score"], table.get("unit"), table["human"])
                | entry["counts"]
            )
        return pd.DataFrame(rows)


class RatingEvaluation(CorrelationEvaluation):
    """Experiment 1, one row per setting, score, model and language.

    The results lie in ``results_dir/rating/<setting>/<model>/<language>``. A
    rating scores a member directly. A yes_no member scores its log-odds
    log P(yes) - log P(no), since the ratio P(yes) / (P(yes) + P(no)) saturates
    near 0 and 1 and lowers a linear correlation. GPT returns only the likeliest
    first tokens, so the less likely of yes and no can be missing. The rest of
    the probability, 1 - P of the other answer, then stands in for it. Without
    the stand-in, the evaluation would drop the members that GPT is surest of.

    The evaluation also compares the scales with the human norms, which lie
    between 0 and 1. It maps a rating from 1 to 7 as ``(r - 1) / 6``, a rating
    from 1 to 5 as ``(r - 1) / 4``, keeps a continuous rating, and uses the
    ratio for yes_no. It reports the mean and median of both, the mean
    difference between the model and the humans, and that difference per
    quartile of human typicality. It also reports the share of values above 0.9
    and below 0.1.

    The evaluation parses every raw answer again, rather than reading the
    stored rating, and counts the answers of each status of
    ``utility.parsing.parse_answer``. A model of ``first_line_models`` also
    keeps the ratings on the first line of an answer, since it follows them
    with an explanation, and a model of ``answer_frames`` keeps the ratings
    inside its frames. Every other model keeps the exact answers only.
    """

    experiment = "rating"

    def __init__(
        self,
        results_dir: str,
        quartiles: list[str],
        first_line_models: list[str],
        answer_frames: dict[str, list[str]],
    ):
        super().__init__(results_dir, quartiles)
        self.first_line_models = first_line_models
        self.answer_frames = answer_frames

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        """Return, by name, each score to correlate and its value between 0 and
        1, or None without one."""
        if setting == "yes_no":
            # The API rounds a log-probability near 0 to 0. The floor keeps the
            # stand-in finite, below that of every other answer.
            rest_of_yes, rest_of_no = (
                np.log((-np.expm1(df[name])).clip(lower=1e-6))
                for name in ("logp_yes", "logp_no")
            )
            odds = df["logp_yes"].fillna(rest_of_no) - df["logp_no"].fillna(rest_of_yes)
            p_yes = df["p_yes"].fillna(1 - df["p_no"])
            p_no = df["p_no"].fillna(1 - df["p_yes"])
            return {"log_odds": (odds, p_yes / (p_yes + p_no))}
        low, high = SCALES[setting]
        return {"rating": (df["rating"], (df["rating"] - low) / (high - low))}

    def members(self) -> list[dict]:
        entries = []
        for path in sorted(self.directory.glob("*/*/*/results.csv")):
            setting, model, language = path.parts[-4:-1]
            df = pd.read_csv(path, index_col="row")
            counts = {}
            if setting in SCALES:
                ratings, counts = reparse(
                    df["response"],
                    partial(parse_rating, setting=setting),
                    model in self.first_line_models,
                    self.answer_frames.get(model, ()),
                )
                df["rating"] = pd.to_numeric(ratings)
            for name, (score, unit) in self.scores(df, setting).items():
                table = pd.DataFrame(
                    {
                        "score": score,
                        "human": df[typicality_column(language)],
                        "concept": df["concept"],
                    }
                )
                if unit is not None:
                    table["unit"] = unit
                entries.append(
                    {
                        "setting": setting,
                        "score": name,
                        "model": model,
                        "language": language,
                        "table": table,
                        "counts": counts,
                    }
                )
        return entries


class FillGapEvaluation(RatingEvaluation):
    """Experiment 3, one row per template, score, model and language.

    The results lie in ``results_dir/fill_gap/<template>/<model>/<language>``.
    A member has two scores, its total log-probability and its mean
    log-probability per token, and each gives one row. A log-probability has no
    scale between 0 and 1, so a row reports correlations only.
    """

    experiment = "fill_gap"

    def __init__(self, results_dir: str, quartiles: list[str]):
        super().__init__(results_dir, quartiles, first_line_models=[], answer_frames={})

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        return {
            "logprob": (df["logprob"], None),
            "mean_logprob": (df["mean_logprob"], None),
        }


class PairwiseEvaluation(CorrelationEvaluation):
    """Experiment 2, one row per score, model and language.

    The results lie in ``results_dir/pairwise/<model>/<language>``. A
    Bradley-Terry model, fitted on the winners, gives every member a strength
    within its category, which the evaluation correlates with the human
    typicality. The score ``bradley_terry`` comes from the plain model, and
    ``bradley_terry_position`` from a model that also fits the advantage of
    option A, reported as ``a_advantage``, so a preference for a position does
    not move the strengths. A
    pair without a winner does not count. The evaluation parses every raw
    answer again, as ``RatingEvaluation`` does, so a model of
    ``first_line_models`` also keeps the choices on the first line of an
    answer, and a model of ``answer_frames`` keeps the choices inside its
    frames. The row also reports the number of pairs and the answers of each
    parse status, and the share of pairs that option A wins, with the share of
    pairs in which A is more typical by the human norms. A gap between the two
    shows a preference for a position.
    """

    experiment = "pairwise"

    def __init__(
        self,
        results_dir: str,
        quartiles: list[str],
        dataset_path: str,
        prior: float,
        first_line_models: list[str],
        answer_frames: dict[str, list[str]],
    ):
        super().__init__(results_dir, quartiles)
        self.dataset_path = dataset_path
        self.prior = prior
        self.first_line_models = first_line_models
        self.answer_frames = answer_frames

    def strengths(self, df: pd.DataFrame, position: bool) -> tuple[pd.Series, float]:
        """Return the Bradley-Terry log-strength of every member, indexed by
        its dataset row and centred within its category, and the advantage of
        option A, fitted on the pairs with a winner.

        One fit covers every category, which share no pair, so their strengths
        equal those of one fit per category. With ``position``, the categories
        share a single advantage of option A.
        """
        rows = pd.Index(sorted(set(df["row_a"]) | set(df["row_b"])))
        log_strength, advantage = bradley_terry(
            rows.get_indexer(df["row_a"]),
            rows.get_indexer(df["row_b"]),
            (df["winner"] == df["item_a"]).to_numpy(),
            self.prior,
            position,
        )
        category = (
            pd.concat(
                [
                    df[["row_a", "category"]].set_axis(["row", "category"], axis=1),
                    df[["row_b", "category"]].set_axis(["row", "category"], axis=1),
                ]
            )
            .drop_duplicates("row")
            .set_index("row")["category"]
        )
        strength = pd.Series(log_strength, index=rows)
        centre = strength.groupby(category.reindex(rows)).transform("mean")
        return strength - centre, advantage

    def members(self) -> list[dict]:
        entries = []
        for path in sorted(self.directory.glob("*/*/results.csv")):
            model, language = path.parts[-3:-1]
            df = pd.read_csv(path)
            choices, counts = reparse(
                df["response"],
                partial(parse_choice, choices=CHOICES),
                model in self.first_line_models,
                self.answer_frames.get(model, ()),
            )
            option_b = df["item_b"].where(choices.eq(CHOICES[1]))
            df["winner"] = df["item_a"].where(choices.eq(CHOICES[0]), option_b)
            winners = choices.set_axis(pd.MultiIndex.from_frame(df[["row_a", "row_b"]]))
            answered = df[df["winner"].notna()]
            members = load_members(self.dataset_path, language)
            norms = members[typicality_column(language)]
            a_typical = (
                norms[answered["row_a"]].to_numpy()
                > norms[answered["row_b"]].to_numpy()
            )
            counts |= {
                "pairs": len(df),
                "share_a_wins": (answered["winner"] == answered["item_a"]).mean(),
                "share_a_more_typical": a_typical.mean() if len(a_typical) else None,
            }
            for score, position in (
                ("bradley_terry", False),
                ("bradley_terry_position", True),
            ):
                strength, advantage = (
                    self.strengths(answered, position)
                    if len(answered)
                    else (pd.Series(dtype=float), 1.0)
                )
                table = pd.DataFrame(
                    {
                        "score": strength,
                        "human": norms.reindex(strength.index),
                        "concept": members["concept"].reindex(strength.index),
                    }
                )
                entries.append(
                    {
                        "setting": "pairwise",
                        "score": score,
                        "model": model,
                        "language": language,
                        "table": table,
                        "counts": counts | {"a_advantage": advantage},
                        "winners": winners,
                    }
                )
        return entries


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


def mixed_effects(data: pd.DataFrame, random_categories: bool) -> dict:
    """Fit the human typicality on the model score with one slope per language,
    and test whether the slopes differ.

    ``data`` holds the ``score``, ``human``, ``concept`` and ``language`` of
    every member. Both values are standardized within each language, so a
    slope is in standard deviations of the norms per standard deviation of the
    score. Every concept, a category of the dataset, has its own intercept: a
    random intercept of a linear mixed model when ``random_categories`` holds,
    and otherwise a fixed one of an ordinary least-squares model, for data with
    too few categories to estimate their variance. The likelihood-ratio test
    compares the model with one that shares a single slope across the
    languages, both fitted by maximum likelihood. A mixed fit converges when
    statsmodels warns of no convergence problem and its likelihood is finite,
    which fails when the category variance lies on the boundary of zero.
    """
    data = data.copy()
    for column in ("score", "human"):
        grouped = data.groupby("language")[column]
        mean, std = grouped.transform("mean"), grouped.transform("std")
        data[column] = (data[column] - mean) / std
    languages = sorted(data["language"].unique())

    def fit(slopes: str):
        formula = f"human ~ 0 + C(language) + {slopes}"
        if not random_categories:
            return smf.ols(f"{formula} + C(concept)", data).fit(), True
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model = smf.mixedlm(formula, data, groups=data["concept"])
            # BFGS, the default, stops short on some of these fits, where
            # Powell converges.
            result = model.fit(reml=False, method=["powell", "lbfgs"])
        problems = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return result, result.converged and not problems and np.isfinite(result.llf)

    per_language, per_language_ok = fit("C(language):score")
    common, common_ok = fit("score")
    lr = 2 * (per_language.llf - common.llf)
    row = {"n": len(data), "categories": data["concept"].nunique()}
    for language in languages:
        name = f"C(language)[{language}]:score"
        row[f"slope_{language}"] = per_language.params[name]
        row[f"p_{language}"] = per_language.pvalues[name]
    return row | {
        "lr": lr,
        "lr_p": chi2.sf(lr, len(languages) - 1),
        "converged": bool(per_language_ok and common_ok),
    }


class MixedEffectsEvaluation(Evaluation):
    """Mixed models of the human typicality on the scores of each experiment.

    For every experiment of ``evaluations`` and every model with results in
    the three languages, ``mixed_effects`` fits the score that ``scores``
    selects, as a setting and a score of the experiment's ``evaluation.csv``.
    It fits once on every member, with a random intercept per category, and
    once on the shared members, the dataset rows with human typicality in all
    three languages. The shared members fall in too few categories to estimate
    a category variance, so their categories have fixed intercepts. A model
    without results in every language is skipped with a warning. The table goes to
    ``results_dir/mixed_effects/evaluation.csv``.
    """

    experiment = "mixed_effects"

    def __init__(
        self,
        results_dir: str,
        dataset_path: str,
        evaluations: dict[str, RegistrationKey],
        scores: dict[str, list[str]],
    ):
        super().__init__(results_dir)
        self.results_dir = results_dir
        self.dataset_path = dataset_path
        self.evaluations = evaluations
        self.scores = scores

    def evaluate(self) -> pd.DataFrame:
        dataset = pd.read_csv(self.dataset_path, index_col=0)
        norms = dataset[[typicality_column(name) for name in LANGUAGE_CODES]]
        shared = norms.notna().all(axis=1)
        rows = []
        for experiment, model, data in selected_scores(
            self.results_dir, self.evaluations, self.scores
        ):
            in_shared = shared.reindex(data["member"], fill_value=False)
            if set(data["language"]) != set(LANGUAGE_CODES):
                logger.warning(f"{experiment} of {model} lacks a language, not fitted")
                continue
            for subset, part, random_categories in (
                ("all", data, True),
                ("shared", data[in_shared.to_numpy()], False),
            ):
                rows.append(
                    {
                        "experiment": experiment,
                        "setting": self.scores[experiment][0],
                        "score": self.scores[experiment][1],
                        "model": model,
                        "subset": subset,
                        "category_intercepts": "random"
                        if random_categories
                        else "fixed",
                        **mixed_effects(part, random_categories),
                    }
                )
        return pd.DataFrame(rows)


class CategoryEvaluation(Evaluation):
    """Spearman correlation of the selected score of each experiment with the
    human norms, within every category of every model and language.

    The scores come from ``selected_scores``, as in ``MixedEffectsEvaluation``.
    A category counts when at least ``min_members`` of its members have a
    score and a norm. A category whose scores or norms are all equal has no
    correlation. It counts among the categories, but not among the significant
    ones, nor in the median, quartiles and range of the correlations.

    ``evaluation_by_category.csv`` holds the correlation of every category,
    and ``evaluation.csv`` one row per experiment, model and language: the
    number of categories, the median, first and third quartile, minimum and
    maximum of their correlations, and the share of categories with
    ``p < 0.05``.
    """

    experiment = "per_category"

    def __init__(
        self,
        results_dir: str,
        evaluations: dict[str, RegistrationKey],
        scores: dict[str, list[str]],
        min_members: int,
    ):
        super().__init__(results_dir)
        self.results_dir = results_dir
        self.evaluations = evaluations
        self.scores = scores
        self.min_members = min_members

    def evaluate(self) -> pd.DataFrame:
        rows = []
        for experiment, model, data in selected_scores(
            self.results_dir, self.evaluations, self.scores
        ):
            groups = data.groupby(["language", "concept"])
            for (language, category), part in groups:
                if len(part) < self.min_members:
                    continue
                constant = part["score"].nunique() < 2 or part["human"].nunique() < 2
                r, p = (
                    (np.nan, np.nan)
                    if constant
                    else spearmanr(part["score"], part["human"])
                )
                rows.append(
                    {
                        "experiment": experiment,
                        "model": model,
                        "language": language,
                        "category": category,
                        "n": len(part),
                        "spearman_r": r,
                        "spearman_p": p,
                    }
                )
        by_category = pd.DataFrame(rows)
        if by_category.empty:
            return by_category
        self.directory.mkdir(parents=True, exist_ok=True)
        by_category.to_csv(self.directory / "evaluation_by_category.csv", index=False)
        keys = ["experiment", "model", "language"]
        r = by_category.groupby(keys, sort=False)["spearman_r"]
        significant = by_category["spearman_p"] < 0.05
        return pd.DataFrame(
            {
                "categories": r.size(),
                "median": r.median(),
                "q1": r.quantile(0.25),
                "q3": r.quantile(0.75),
                "min": r.min(),
                "max": r.max(),
                "significant": significant.groupby(
                    [by_category[key] for key in keys], sort=False
                ).mean(),
            }
        ).reset_index()


def selected_scores(
    results_dir: str,
    evaluations: dict[str, RegistrationKey],
    scores: dict[str, list[str]],
):
    """Yield the experiment, the model and the members of every model that the
    evaluation of an experiment scores in the setting and score that ``scores``
    selects for it, as named in its ``evaluation.csv``.

    The members of every language come together, with the columns ``member``,
    ``score``, ``human``, ``concept`` and ``language``. A member without a
    score or a norm is left out.
    """
    built = Registry.from_keys(evaluations, results_dir=results_dir)
    for experiment, evaluation in built.items():
        setting, score = scores[experiment]
        tables = {}
        for entry in evaluation.members():
            if (entry["setting"], entry["score"]) == (setting, score):
                table = entry["table"].assign(language=entry["language"])
                tables.setdefault(entry["model"], []).append(table)
        for model, parts in sorted(tables.items()):
            data = (
                pd.concat(parts)
                .dropna(subset=["score", "human"])
                .rename_axis("member")
                .reset_index()
            )
            yield experiment, model, data


def spearman_change(
    native: pd.Series, english: pd.Series, human: pd.Series, draws: int = 2000
) -> dict:
    """Return the Spearman correlation of two scores of the same members with
    ``human``, and the change from ``native`` to ``english``.

    The 95% interval of the change comes from a seeded bootstrap that resamples
    the members, and keeps the two scores of a member together. The interval is
    missing when a score is constant in a draw.
    """
    rows = np.random.default_rng(0).integers(len(human), size=(draws, len(human)))

    def draw_correlations(score: pd.Series) -> np.ndarray:
        x, y = (
            rankdata(values.to_numpy()[rows], axis=1) - (len(human) + 1) / 2
            for values in (score, human)
        )
        with np.errstate(invalid="ignore"):
            return (x * y).sum(axis=1) / np.sqrt(
                (x**2).sum(axis=1) * (y**2).sum(axis=1)
            )

    before = spearmanr(native, human).statistic
    after = spearmanr(english, human).statistic
    change = draw_correlations(english) - draw_correlations(native)
    low, high = np.quantile(change, [0.025, 0.975])
    return {
        "spearman_native": before,
        "spearman_english": after,
        "change": after - before,
        "change_low": low,
        "change_high": high,
    }


class PromptLanguageEvaluation(Evaluation):
    """Effect of an English prompt on the German and Spanish members, one row per
    experiment, setting, score, model and language.

    The evaluations of ``evaluations`` score the runs with native prompts and
    those with English prompts, with the same parse rules. A row compares the
    two on the ``n`` members with a norm and a score in both. It reports the
    correlation of each with the norms and their change, from
    ``spearman_change``. The column ``spearman_between`` correlates the two
    scores. The column ``same_answer`` is the share of equal answers among the
    questions answered in both: the ratings, the likelier of yes and no, or the
    winners of the pairs. The columns ``invalid_native`` and ``invalid_english``
    count the invalid answers. A run with English prompts without its native run
    is skipped with a warning.
    The table goes to ``results_dir/prompt_language/evaluation.csv``.
    """

    experiment = "prompt_language"

    def __init__(self, results_dir: str, evaluations: dict[str, RegistrationKey]):
        super().__init__(results_dir)
        self.results_dir = results_dir
        self.evaluations = evaluations

    @staticmethod
    def answers(entry: dict) -> pd.Series:
        """Return the answer to every question of ``entry``."""
        if "winners" in entry:
            return entry["winners"].dropna()
        score = entry["table"]["score"].dropna()
        return score > 0 if entry["setting"] == "yes_no" else score

    def evaluate(self) -> pd.DataFrame:
        names = ("setting", "score", "model", "language")
        built = Registry.from_keys(self.evaluations, results_dir=self.results_dir)
        rows = []
        for experiment, evaluation in built.items():
            runs = {}
            for prompt in ("native", "english"):
                evaluation.directory = prompt_root(
                    Path(self.results_dir) / experiment, prompt
                )
                runs[prompt] = {
                    tuple(entry[name] for name in names): entry
                    for entry in evaluation.members()
                }
            for key, english in runs["english"].items():
                native = runs["native"].get(key)
                if native is None:
                    logger.warning(f"{experiment} {key} lacks its native run, skipped")
                    continue
                scores = pd.DataFrame(
                    {
                        "native": native["table"]["score"],
                        "english": english["table"]["score"],
                        "human": native["table"]["human"],
                    }
                ).dropna()
                row = {"experiment": experiment, **dict(zip(names, key))}
                row["n"] = len(scores)
                if len(scores) >= 4:
                    row |= spearman_change(
                        scores["native"], scores["english"], scores["human"]
                    )
                    row["spearman_between"] = spearmanr(
                        scores["native"], scores["english"]
                    ).statistic
                both = pd.concat(
                    [self.answers(native), self.answers(english)], axis=1, join="inner"
                )
                row["same_answer"] = both.iloc[:, 0].eq(both.iloc[:, 1]).mean()
                row["invalid_native"] = native["counts"].get("invalid")
                row["invalid_english"] = english["counts"].get("invalid")
                rows.append(row)
        return pd.DataFrame(rows)


def expected_overlap(sets: list[np.ndarray], width: int) -> tuple[float, float]:
    """Return the mean and the standard deviation of the number of neurons that
    random sets share, with as many neurons per layer as each of ``sets``.

    Within a layer of ``width`` neurons, a random neuron lies in a set of n
    neurons with probability n / width, independently across the sets. For
    two sets, the variance is that of the hypergeometric overlap. For more
    sets, it treats the neurons as independent, which slightly overstates it.
    """
    layers = max(int(s.max()) for s in sets) // width + 1
    shares = np.array([np.bincount(s // width, minlength=layers) / width for s in sets])
    probability = shares.prod(axis=0)
    mean = width * probability
    if len(sets) == 2:
        na, nb = shares * width
        variance = mean * (1 - na / width) * (width - nb) / (width - 1)
    else:
        variance = width * probability * (1 - probability)
    return float(mean.sum()), float(np.sqrt(variance.sum()))


def aligned_correlation(
    activations, columns: np.ndarray, signs: np.ndarray, rows, members, **options
) -> float:
    """Return the mean correlation of the neurons ``columns`` with the norms on
    ``rows``, each signed by its correlation where it was selected. The
    ``options`` of ``correlations`` choose another target or controls."""
    values = np.asarray(activations[:, columns], dtype=np.float32)
    return float(np.mean(signs * correlations(values, rows, members, **options)))


def bootstrap_interval(values: np.ndarray, draws: int = 2000) -> tuple[float, float]:
    """Return the 95% bootstrap interval of the mean of ``values``, seeded."""
    rng = np.random.default_rng(0)
    means = rng.choice(values, size=(draws, len(values))).mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def range_drop(
    reference: pd.Series, ablated: pd.Series, human: pd.Series, draws: int = 200
) -> float:
    """Return the drop in the Spearman correlation with ``human`` that the
    distribution of the ``ablated`` ratings would cause alone.

    An ablation that gives most members one rating lowers the correlation even
    when it keeps the order of the members. The members take the sorted ablated
    ratings in the order of their ``reference`` ratings, with ties broken at
    random, seeded. The result is the mean drop over the ``draws``. The random
    ties add noise, so it rather overstates the effect of the distribution.
    Only the members with every value count.
    """
    data = pd.DataFrame(
        {"reference": reference, "ablated": ablated, "human": human}
    ).dropna()
    if len(data) < 4 or data["ablated"].nunique() < 2:
        return np.nan
    rng = np.random.default_rng(0)
    values = np.sort(data["ablated"].to_numpy())
    kept = np.empty(len(data))
    correlations_kept = []
    for _ in range(draws):
        kept[np.lexsort((rng.random(len(data)), data["reference"]))] = values
        correlations_kept.append(spearmanr(kept, data["human"]).statistic)
    base = spearmanr(data["reference"], data["human"]).statistic
    return float(base - np.mean(correlations_kept))


class NeuronEvaluation(Evaluation):
    """The neuron analysis of ``components.neurons``, in five tables under
    ``results_dir/neurons``. Only the members with a word frequency count.

    ``selection.csv`` holds one row per model, seed and language. It reports
    the mean absolute correlation of the selected neurons on the selection
    half, and their mean correlation on the held-out half, each signed by its
    correlation on the selection half. The random sets give the same mean,
    with its standard deviation across the sets.

    ``overlap.csv`` compares the selected sets of two languages, and of all
    three, per model and seed. It reports the neurons they share, their
    Jaccard index, and the mean and the standard deviation of the neurons
    that random sets share, with as many neurons per layer.

    ``transfer.csv`` correlates the neurons selected in one language with the
    norms of another, on all its members and on the members of every
    language, signed as on the held-out half, against the random sets.

    ``confound.csv`` asks whether the selected neurons track the norms or the
    rating that the model is about to give, since the last token of the
    prompt precedes the answer. Per model, seed and language, on the
    held-out members with a valid reference rating, it correlates the
    ratings with the norms, and the neurons, signed as in ``selection.csv``,
    with the norms and with the ratings. Each correlation of the neurons
    also appears with the other variable removed, a partial correlation, and
    the random sets give the same means.

    ``evaluation.csv`` holds one row per model, ablated set and target
    language. It reports the Spearman correlation of the ratings with the
    norms, on all members and, for the language of the set, on its held-out
    half, with the answers of each parse status. Each correlation also
    appears as its drop from the reference without ablation, and a selected
    set reports the z-score of its drop among the drops of its random sets,
    and of its matched sets when they exist. A selected set also reports
    ``range_drop``, the drop that the distribution of its ratings would cause
    alone, with the order of the members unchanged.
    The perplexity of the articles appears with its ratio to the reference
    and the 95% bootstrap interval, over the articles, of the mean change in
    negative log-likelihood per token.
    """

    experiment = "neurons"

    def __init__(
        self,
        results_dir: str,
        first_line_models: list[str],
        answer_frames: dict[str, list[str]],
    ):
        super().__init__(results_dir)
        self.first_line_models = first_line_models
        self.answer_frames = answer_frames

    def run(self):
        tables = self.tables()
        if not tables:
            logger.warning(f"no results under {self.directory}, nothing to evaluate")
            return
        for name, table in tables.items():
            path = self.directory / f"{name}.csv"
            table.to_csv(path, index=False)
            logger.info(f"{path}\n{table.to_string()}")

    def tables(self) -> dict[str, pd.DataFrame]:
        rows = {
            "selection": [],
            "overlap": [],
            "transfer": [],
            "confound": [],
            "evaluation": [],
        }
        for model_dir in sorted(
            path.parent for path in self.directory.glob("*/selection")
        ):
            model = model_dir.name
            recordings = {
                path.parent.name: load_recording(model_dir, path.parent.name)
                for path in sorted(model_dir.glob("*/activations.npy"))
            }
            sets = {
                (int(path.parent.name.removeprefix("seed_")), path.stem): np.load(path)
                for path in sorted(model_dir.glob("selection/seed_*/*.npz"))
            }
            if not recordings or {language for _, language in sets} - recordings.keys():
                logger.warning(f"{model_dir} lacks its activations, skipped")
                continue
            width = np.load(model_dir / next(iter(recordings)) / "means.npy").shape[1]
            for (seed, language), found in sets.items():
                rows["selection"].append(
                    {"model": model, "seed": seed, "language": language}
                    | self.selection_row(found, *recordings[language])
                )
            for seed in sorted({seed for seed, _ in sets}):
                found = {lang: sets[s, lang] for s, lang in sets if s == seed}
                for row in self.overlap_rows(found, width):
                    rows["overlap"].append({"model": model, "seed": seed} | row)
                for row in self.transfer_rows(found, recordings):
                    rows["transfer"].append({"model": model, "seed": seed} | row)
            for (seed, language), found in sets.items():
                ratings = self.reference_ratings(model_dir, language)
                if ratings is not None:
                    rows["confound"].append(
                        {"model": model, "seed": seed, "language": language}
                        | self.confound_row(found, *recordings[language], ratings)
                    )
            for row in self.ablation_rows(model_dir, sets, recordings):
                rows["evaluation"].append({"model": model} | row)
        return {name: pd.DataFrame(table) for name, table in rows.items() if table}

    @staticmethod
    def selection_row(found, members: pd.DataFrame, activations) -> dict:
        known = members["frequency"] > 0
        selection = members["concept"].isin(found["selection_categories"])
        held_out = np.flatnonzero(known & ~selection)
        correlation = found["correlation"]

        def aligned(columns):
            signs = np.sign(correlation[columns])
            return aligned_correlation(activations, columns, signs, held_out, members)

        random = [aligned(columns) for columns in found["random"]]
        selected = found["selected"]
        return {
            "n_selection": int((known & selection).sum()),
            "n_held_out": len(held_out),
            "neurons": len(selected),
            "selection_abs_r": float(np.abs(correlation[selected]).mean()),
            "held_out_r": aligned(selected),
            "random_held_out_r": float(np.mean(random)),
            "random_held_out_sd": float(np.std(random, ddof=1)),
        }

    @staticmethod
    def overlap_rows(found: dict, width: int) -> list[dict]:
        languages = sorted(found)
        groups = [
            *itertools.combinations(languages, 2),
            *([tuple(languages)] if len(languages) > 2 else []),
        ]
        rows = []
        for group in groups:
            sets = [found[language]["selected"] for language in group]
            shared = len(functools.reduce(np.intersect1d, sets))
            mean, sd = expected_overlap(sets, width)
            rows.append(
                {
                    "languages": "+".join(group),
                    "shared": shared,
                    "jaccard": shared / len(functools.reduce(np.union1d, sets)),
                    "random_shared": mean,
                    "random_shared_sd": sd,
                }
            )
        return rows

    @staticmethod
    def transfer_rows(found: dict, recordings: dict) -> list[dict]:
        everywhere = functools.reduce(
            pd.Index.intersection, [members.index for members, _ in recordings.values()]
        )
        rows = []
        for source, target in itertools.permutations(sorted(found), 2):
            if target not in recordings:
                continue
            members, activations = recordings[target]
            known = members["frequency"] > 0
            correlation = found[source]["correlation"]
            subsets = {
                "all": np.flatnonzero(known),
                "shared": np.flatnonzero(known & members.index.isin(everywhere)),
            }
            for subset, rows_of in subsets.items():

                def aligned(columns):
                    signs = np.sign(correlation[columns])
                    return aligned_correlation(
                        activations, columns, signs, rows_of, members
                    )

                random = [aligned(columns) for columns in found[source]["random"]]
                rows.append(
                    {
                        "source": source,
                        "target": target,
                        "members": subset,
                        "n": len(rows_of),
                        "r": aligned(found[source]["selected"]),
                        "random_r": float(np.mean(random)),
                        "random_sd": float(np.std(random, ddof=1)),
                    }
                )
        return rows

    def ratings(self, directory: Path, model: str) -> tuple[pd.Series, dict]:
        """Return the 1 to 7 ratings of ``directory/results.csv``, parsed as in
        the rating experiment, and the number of answers of each status."""
        df = pd.read_csv(
            directory / "results.csv", index_col="row", dtype={"response": str}
        )
        parse = partial(parse_rating, setting="likert_7")
        ratings, counts = reparse(
            df["response"],
            parse,
            model in self.first_line_models,
            self.answer_frames.get(model, ()),
        )
        return pd.to_numeric(ratings), counts

    def reference_ratings(self, model_dir: Path, language: str) -> pd.Series | None:
        """Return the ratings of ``language`` without ablation, or None before
        they exist."""
        directory = model_dir / "ablation" / "none" / language
        if not (directory / "results.csv").exists():
            return None
        return self.ratings(directory, model_dir.name)[0]

    @staticmethod
    def confound_row(found, members: pd.DataFrame, activations, ratings) -> dict:
        members = members.assign(rating=ratings.reindex(members.index))
        held_out = np.flatnonzero(
            (members["frequency"] > 0)
            & ~members["concept"].isin(found["selection_categories"])
            & members["rating"].notna()
        )
        correlation = found["correlation"]
        options = {
            "human": {},
            "rating": {"target": "rating"},
            "human_without_rating": {"controls": ("rating",)},
            "rating_without_human": {"target": "rating", "controls": ("human",)},
        }

        def aligned(columns):
            signs = np.sign(correlation[columns])
            return {
                name: aligned_correlation(
                    activations, columns, signs, held_out, members, **option
                )
                for name, option in options.items()
            }

        selected = aligned(found["selected"])
        random = pd.DataFrame([aligned(columns) for columns in found["random"]])
        own = members[["rating"]].to_numpy()
        ratings_human = correlations(own, held_out, members)[0]
        return (
            {"n_held_out": len(held_out), "rating_human_r": float(ratings_human)}
            | selected
            | {f"random_{name}": float(random[name].mean()) for name in options}
        )

    def ablation_rows(self, model_dir: Path, sets: dict, recordings: dict) -> list:
        def outcome(directory: Path, language: str) -> dict:
            ratings, counts = self.ratings(directory, model_dir.name)
            perplexity = pd.read_csv(directory / "perplexity.csv")
            members = recordings[language][0]
            return {
                "ratings": ratings,
                "counts": counts,
                "members": members[members["frequency"] > 0],
                "nll": (perplexity["nll"] / perplexity["tokens"]).to_numpy(),
                "perplexity": np.exp(
                    perplexity["nll"].sum() / perplexity["tokens"].sum()
                ),
            }

        def spearman(result: dict, categories=None) -> tuple[float, int]:
            members = result["members"]
            if categories is not None:
                members = members[members["concept"].isin(categories)]
            data = pd.DataFrame(
                {"rating": result["ratings"], "human": members["human"]}
            ).dropna()
            if len(data) < 4:
                return np.nan, len(data)
            return spearmanr(data["rating"], data["human"]).statistic, len(data)

        reference = {
            language: outcome(model_dir / "ablation" / "none" / language, language)
            for language in recordings
            if (model_dir / "ablation" / "none" / language / "perplexity.csv").exists()
        }
        rows = []
        for path in sorted(model_dir.glob("ablation/*/*/*/perplexity.csv")):
            seed_name, set_name, target = path.parts[-4:-1]
            if target not in reference:
                continue
            seed = int(seed_name.removeprefix("seed_"))
            source, kind, number = re.fullmatch(
                r"(.+?)(?:_(random|matched)_(\d+))?", set_name
            ).groups()
            result = outcome(path.parent, target)
            base = reference[target]
            r, n = spearman(result)
            r_base, _ = spearman(base)
            r_held, n_held, r_held_base = np.nan, 0, np.nan
            if source == target:
                held_out = sets[seed, source]["held_out_categories"]
                r_held, n_held = spearman(result, held_out)
                r_held_base = spearman(base, held_out)[0]
            low, high = bootstrap_interval(result["nll"] - base["nll"])
            rows.append(
                {
                    "seed": seed,
                    "source": source,
                    "set": f"{kind}_{number}" if kind else "selected",
                    "target": target,
                    "n": n,
                    "spearman_r": r,
                    "drop": r_base - r,
                    "range_drop": np.nan
                    if kind
                    else range_drop(
                        base["ratings"], result["ratings"], base["members"]["human"]
                    ),
                    "n_held_out": n_held,
                    "held_out_r": r_held,
                    "held_out_drop": r_held_base - r_held,
                    **result["counts"],
                    "perplexity": result["perplexity"],
                    "perplexity_ratio": result["perplexity"] / base["perplexity"],
                    "nll_change_low": low,
                    "nll_change_high": high,
                }
            )
        references = []
        for language, base in reference.items():
            r, n = spearman(base)
            references.append(
                {
                    "set": "none",
                    "target": language,
                    "n": n,
                    "spearman_r": r,
                    **base["counts"],
                    "perplexity": base["perplexity"],
                }
            )
        rows = references + rows
        table = pd.DataFrame(rows)
        if "seed" in table:
            keys = pd.MultiIndex.from_frame(table[["seed", "source", "target"]])
            for column in ("drop", "held_out_drop"):
                for kind, name in (
                    ("random", f"{column}_z"),
                    ("matched", f"{column}_matched_z"),
                ):
                    controls = table[table["set"].str.startswith(kind)]
                    if controls.empty:
                        continue
                    stats = controls.groupby(["seed", "source", "target"])[column].agg(
                        ["mean", "std"]
                    )
                    mean = stats["mean"].reindex(keys).to_numpy()
                    sd = stats["std"].reindex(keys).to_numpy()
                    z = (table[column].to_numpy() - mean) / sd
                    table[name] = np.where(table["set"] == "selected", z, np.nan)
        return table.to_dict("records")
