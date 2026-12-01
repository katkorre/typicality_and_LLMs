"""Tests of the evaluation of the four experiments."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from components.evaluation import (
    FillGapEvaluation,
    PairwiseEvaluation,
    RatingEvaluation,
    ScattergoriesEvaluation,
    bradley_terry,
    rank_biserial,
)

QUARTILES = ["low", "mid_low", "mid_high", "high"]
DATASET = "../data/typicalities_dataset.csv"
RATING = ("likert_7", "continuous", "likert_5", "yes_no")


def agreement(df, setting, score=None):
    """Return the agreement of the first score, or of ``score``, of ``setting``."""
    evaluation = (RatingEvaluation if setting in RATING else FillGapEvaluation)(
        "unused", QUARTILES
    )
    scores = evaluation.scores(df, setting)
    score, unit = scores[score or next(iter(scores))]
    return evaluation.agreement(score, unit, df["typ_en"])


def results(n=40, seed=0):
    """Rows whose model scores follow the human norms with noise."""
    rng = np.random.default_rng(seed)
    human = rng.uniform(0, 1, n)
    logodds = 12 * (human - 0.5) + rng.normal(0, 1, n)
    p_yes = 1 / (1 + np.exp(-logodds))
    return pd.DataFrame(
        {
            "typ_en": human,
            "rating": np.clip(np.round(1 + 6 * human + rng.normal(0, 0.5, n)), 1, 7),
            "p_yes": p_yes,
            "p_no": 1 - p_yes,
            "logp_yes": np.log(p_yes),
            "logp_no": np.log(1 - p_yes),
            "logprob": logodds - 20,
            "mean_logprob": (logodds - 20) / rng.integers(1, 4, n),
        }
    ).rename_axis("row")


def test_rating_agreement_matches_scipy():
    """The rating correlations and the bias equal those computed directly with scipy
    and pandas."""
    df = results()
    df.loc[3, "rating"] = math.nan
    row = agreement(df, "likert_7")
    kept = df.dropna()
    assert row["n"] == 39
    assert row["pearson_r"] == pytest.approx(pearsonr(kept.rating, kept.typ_en)[0])
    assert row["spearman_r"] == pytest.approx(spearmanr(kept.rating, kept.typ_en)[0])
    unit = (kept.rating - 1) / 6
    assert row["model_mean"] == pytest.approx(unit.mean())
    assert row["mean_difference"] == pytest.approx((unit - kept.typ_en).mean())


@pytest.mark.parametrize(
    "setting, low, high", [("likert_5", 1, 5), ("continuous", 0, 1)]
)
def test_each_scale_maps_to_the_unit_interval(setting, low, high):
    """A 1 to 5 rating maps as (r - 1) / 4, and a continuous rating stays as it is."""
    df = results()
    df["rating"] = low + (high - low) * df["typ_en"].round(1)
    row = agreement(df, setting)
    assert row["model_mean"] == pytest.approx(df["typ_en"].round(1).mean())


def test_yes_no_correlates_the_log_odds():
    """The yes_no setting correlates the log-odds with the norms and computes the bias
    on the ratio."""
    df = results()
    row = agreement(df, "yes_no")
    logodds = df.logp_yes - df.logp_no
    assert row["pearson_r"] == pytest.approx(pearsonr(logodds, df.typ_en)[0])
    ratio = df.p_yes / (df.p_yes + df.p_no)
    assert row["model_above_0.9"] == pytest.approx((ratio > 0.9).mean())
    quartiles = [row[f"difference_{q}"] for q in ("low", "mid_low", "mid_high", "high")]
    assert all(map(math.isfinite, quartiles))


def test_fill_gap_correlates_both_scores_without_a_scale():
    """A fill_gap template correlates the total and the mean log-probability, and
    reports no bias."""
    df = results()
    row = agreement(df, "generic", "mean_logprob")
    assert row["spearman_r"] == pytest.approx(spearmanr(df.mean_logprob, df.typ_en)[0])
    assert "model_mean" not in row
    assert list(FillGapEvaluation.scores(df, "generic")) == ["logprob", "mean_logprob"]


def test_evaluation_writes_one_row_per_setting_score_model_and_language(
    tmp_path, caplog
):
    """The evaluation writes one row per results directory and score, and skips an
    experiment without results with a warning."""
    for setting in ("likert_7", "yes_no"):
        for model in ("gemma", "llama"):
            directory = tmp_path / "rating" / setting / model / "english"
            directory.mkdir(parents=True)
            results(seed=len(model)).to_csv(directory / "results.csv")
    RatingEvaluation(str(tmp_path), QUARTILES).run()
    table = pd.read_csv(tmp_path / "rating" / "evaluation.csv")
    assert table[["setting", "score", "model"]].values.tolist() == [
        ["likert_7", "rating", "gemma"],
        ["likert_7", "rating", "llama"],
        ["yes_no", "log_odds", "gemma"],
        ["yes_no", "log_odds", "llama"],
    ]
    FillGapEvaluation(str(tmp_path), QUARTILES).run()
    assert "no results under" in caplog.text
    assert not (tmp_path / "fill_gap" / "evaluation.csv").exists()


def test_too_few_scores_report_only_their_number():
    """Fewer than four scored members report only their number, instead of failing."""
    df = results(n=10)
    df.loc[3:, "rating"] = math.nan
    assert agreement(df, "likert_7") == {"n": 3}


def test_quartiles_keep_equal_norms_together_as_qcut_does():
    """On the real Spanish norms, the bias per quartile equals the one of pd.qcut."""
    from utility.dataset import load_members

    members = load_members("../data/typicalities_dataset.csv", "spanish")
    rng = np.random.default_rng(1)
    df = members.assign(
        typ_en=members["typ_es"], rating=rng.integers(1, 8, len(members))
    )
    row = agreement(df, "likert_7")
    kept = df.dropna(subset=["typ_en"])
    quartile = pd.qcut(kept.typ_en, 4, labels=["low", "mid_low", "mid_high", "high"])
    expected = ((kept.rating - 1) / 6 - kept.typ_en).groupby(quartile, observed=False)
    for name, value in expected.mean().items():
        assert row[f"difference_{name}"] == pytest.approx(value)


def test_a_tie_on_a_quartile_edge_leaves_that_quartile_empty():
    """Ties on the quartile edges leave a quartile empty, as NaN, instead of failing."""
    df = results(n=8)
    df["typ_en"] = [0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.9]
    row = agreement(df, "likert_7")
    assert math.isnan(row["difference_mid_low"]) or math.isnan(
        row["difference_mid_high"]
    )
    assert math.isfinite(row["difference_low"]) and math.isfinite(
        row["difference_high"]
    )


def test_bradley_terry_orders_the_members_by_their_wins():
    """Bradley-Terry orders the members by how often they win, and the prior keeps
    a member that wins every pair finite."""
    a = np.array([0, 0, 1, 0, 0, 1])
    b = np.array([1, 2, 2, 1, 2, 2])
    a_wins = np.array([True, True, True, True, True, True])
    strength = bradley_terry(a, b, a_wins, prior=1.0)
    assert strength[0] > strength[1] > strength[2]
    assert np.isfinite(strength).all()
    assert strength.sum() == pytest.approx(0)


def test_rank_biserial_is_one_when_every_produced_member_is_more_typical():
    """The rank-biserial correlation is 1 when the produced members are the most
    typical, -1 when they are the least, and NaN without both groups."""
    assert rank_biserial([0.8, 0.9], [0.1, 0.2, 0.3])["rank_biserial"] == 1
    assert rank_biserial([0.1], [0.5, 0.9])["rank_biserial"] == -1
    assert math.isnan(rank_biserial([], [0.5])["rank_biserial"])


def test_pairwise_correlates_the_strengths_and_counts_the_pairs(tmp_path):
    """Pairwise correlates the Bradley-Terry strength with the norms, ignores pairs
    without a winner, and reports the share of pairs that A wins."""
    from utility.dataset import load_members

    members = load_members(DATASET, "english", limit=2)
    rows = []
    for category, group in members.groupby("concept", sort=False):
        ranked = list(group["english"].items())
        for i, (row_a, a) in enumerate(ranked):
            for row_b, b in ranked[i + 1 :]:
                human = members["typ_en"]
                winner = a if human[row_a] >= human[row_b] else b
                rows.append((row_a, row_b, category, a, b, winner, "A"))
    rows[0] = rows[0][:5] + (None, "?")
    directory = tmp_path / "pairwise" / "llama" / "english"
    directory.mkdir(parents=True)
    columns = ["row_a", "row_b", "category", "item_a", "item_b", "winner", "response"]
    pd.DataFrame(rows, columns=columns).to_csv(directory / "results.csv", index=False)

    PairwiseEvaluation(str(tmp_path), QUARTILES, DATASET, prior=0.1).run()
    row = pd.read_csv(tmp_path / "pairwise" / "evaluation.csv").iloc[0]
    assert (row["pairs"], row["unparsed"]) == (len(rows), 1)
    assert row["n"] == members["typ_en"].notna().sum()
    assert row["spearman_r"] > 0.95
    answered = pd.DataFrame(rows[1:], columns=columns)
    assert row["share_a_wins"] == pytest.approx(
        (answered["winner"] == answered["item_a"]).mean()
    )
    human = members["typ_en"]
    a_typical = human[answered["row_a"]].values > human[answered["row_b"]].values
    assert row["share_a_more_typical"] == pytest.approx(a_typical.mean())


def write_game(directory, rounds, finished=True):
    """Write a Scattergories game with one round per ``(letter, answers)``.

    ``answers`` maps an agent to its category, normalized answer, validity,
    percentile and points.
    """
    for index, (letter, answers) in enumerate(rounds, start=1):
        round_dir = directory / f"round_{index}"
        round_dir.mkdir(parents=True)
        (round_dir / "round_info.txt").write_text(f"Round #{index} - Letter {letter}")
        columns = ["category", "answer_norm", "is_valid", "typicality_percentile"]
        typicality = pd.DataFrame(
            [(agent, *values[:4]) for agent, values in answers.items()],
            columns=["agent", *columns],
        )
        typicality.to_csv(round_dir / "typicality_scores.csv", index=False)
        scores = pd.DataFrame(
            [(agent, *values[4:]) for agent, values in answers.items()],
            columns=["agent", "total", "total_valid"],
        )
        scores.to_csv(round_dir / "scores.csv", index=False)
    if finished:
        (directory / "game_info.txt").write_text("done")


def test_scattergories_compares_the_produced_candidates_and_averages_the_seeds(
    tmp_path, monkeypatch
):
    """A game compares the typicality of the produced candidates with the others,
    gives one row for all agents and one per agent with strategies, and the
    evaluation averages the finished games over seeds."""
    candidates = pd.DataFrame(
        {
            "category": ["fruit"] * 4,
            "member": ["apple", "apricot", "avocado", "banana"],
            "typicality": [0.9, 0.5, 0.2, 0.8],
        }
    )
    candidates["spellings"] = candidates["member"].map(lambda member: (member,))
    monkeypatch.setattr(
        "components.evaluation.load_gold", lambda path, language: candidates
    )
    game = tmp_path / "scattergories" / "llama" / "english" / "strategies" / "w"
    for seed, points, finished in ((1, 10, True), (2, 30, True), (3, 99, False)):
        write_game(
            game / f"seed_{seed}",
            [
                (
                    "A",
                    {
                        "a": ("fruit", "apple", True, 1.0, points, 5),
                        "b": ("fruit", "axe", False, math.nan, 0, 0),
                    },
                )
            ],
            finished,
        )

    ScattergoriesEvaluation(str(tmp_path), DATASET).run()
    by_seed = pd.read_csv(tmp_path / "scattergories" / "evaluation_by_seed.csv")
    assert len(by_seed) == 2 * 3
    table = pd.read_csv(tmp_path / "scattergories" / "evaluation.csv")
    table = table.set_index("agent")
    assert table.loc["all", "rank_biserial_mean"] == 1
    assert table.loc["all", "validity_rate_mean"] == 0.5
    assert table.loc["all", "points_mean"] == (10 + 30) / 2 / 2
    assert table.loc["a", "points_mean"] == 20
    assert table.loc["a", "points_std"] == pytest.approx(14.14, abs=0.01)
    assert table.loc["a", "valid_points_mean"] == 5
    assert table.loc["b", "validity_rate_mean"] == 0
    assert (table["seeds"] == 2).all()


def test_scattergories_without_strategies_gives_one_row_per_game(tmp_path):
    """A game without strategies gives only the row of all its agents, on the real
    candidates of the dataset."""
    game = tmp_path / "scattergories" / "random" / "english" / "no_strategies"
    answers = {
        "a": ("bird", "rooster", True, 1.0, 3, 3),
        "b": ("bird", "", False, math.nan, 0, 0),
    }
    write_game(game / "without_history" / "seed_1", [("R", answers)])
    ScattergoriesEvaluation(str(tmp_path), DATASET).run()
    table = pd.read_csv(tmp_path / "scattergories" / "evaluation.csv")
    assert table["agent"].tolist() == ["all"]
    assert table.loc[0, "produced_mean"] == 1
    assert table.loc[0, "points_mean"] == 1.5
