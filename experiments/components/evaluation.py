"""Agreement of the four experiments with the human norms.

Every class evaluates the results of one experiment under
``results_dir/<experiment>`` and writes ``evaluation.csv`` there. An
experiment without results is skipped with a warning, so one command evaluates
every experiment that has run.
"""

import logging
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from cinnamon.registry import RegistrationKey, Registry
from scipy.stats import chi2, mannwhitneyu, pearsonr, spearmanr
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from components.pairwise import CHOICES
from components.rating import SCALES, parse_rating
from utility.dataset import LANGUAGE_CODES, load_gold, load_members, typicality_column
from utility.parsing import PARSE_STATUSES, parse_answer, parse_choice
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
    responses: pd.Series, parse: Callable[[str], object], first_line: bool
) -> tuple[pd.Series, dict]:
    """Parse every raw answer again, and return the values and the number of
    answers of each status of ``PARSE_STATUSES``.

    An exact answer keeps its value. A first-line answer keeps its value only
    when ``first_line`` holds, and an invalid answer, a generation error,
    never has one. A missing answer is invalid.
    """
    parsed = [parse_answer(text, parse) for text in responses.fillna("").astype(str)]
    values = pd.Series([value for value, _ in parsed], index=responses.index)
    status = pd.Series([status for _, status in parsed], index=responses.index)
    keep = status.eq("exact") | (status.eq("first_line") & first_line)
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
        are further fields of the evaluation row.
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
    near 0 and 1 and lowers a linear correlation.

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
    with an explanation. Every other model keeps the exact answers only.
    """

    experiment = "rating"

    def __init__(
        self, results_dir: str, quartiles: list[str], first_line_models: list[str]
    ):
        super().__init__(results_dir, quartiles)
        self.first_line_models = first_line_models

    @staticmethod
    def scores(df: pd.DataFrame, setting: str) -> dict:
        """Return, by name, each score to correlate and its value between 0 and
        1, or None without one."""
        if setting == "yes_no":
            odds = df["logp_yes"] - df["logp_no"]
            return {"log_odds": (odds, df["p_yes"] / (df["p_yes"] + df["p_no"]))}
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
        super().__init__(results_dir, quartiles, first_line_models=[])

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
    answer. The row also reports the number of pairs and the answers of each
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
    ):
        super().__init__(results_dir, quartiles)
        self.dataset_path = dataset_path
        self.prior = prior
        self.first_line_models = first_line_models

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
            )
            option_b = df["item_b"].where(choices.eq(CHOICES[1]))
            df["winner"] = df["item_a"].where(choices.eq(CHOICES[0]), option_b)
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
        evaluations = Registry.from_keys(self.evaluations, results_dir=self.results_dir)
        rows = []
        for experiment, evaluation in evaluations.items():
            setting, score = self.scores[experiment]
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
                in_shared = shared.reindex(data["member"], fill_value=False)
                if set(data["language"]) != set(LANGUAGE_CODES):
                    logger.warning(
                        f"{experiment} of {model} lacks a language, not fitted"
                    )
                    continue
                for subset, part, random_categories in (
                    ("all", data, True),
                    ("shared", data[in_shared.to_numpy()], False),
                ):
                    rows.append(
                        {
                            "experiment": experiment,
                            "setting": setting,
                            "score": score,
                            "model": model,
                            "subset": subset,
                            "category_intercepts": "random"
                            if random_categories
                            else "fixed",
                            **mixed_effects(part, random_categories),
                        }
                    )
        return pd.DataFrame(rows)
