"""Tests of the evaluation of experiments 1 and 3."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from components.evaluation import Evaluation

QUARTILES = ["low", "mid_low", "mid_high", "high"]


def agreement(df, setting, score=None):
    """Return the agreement of the first score, or of ``score``, of ``setting``."""
    scores = Evaluation.scores(df, setting)
    score, unit = scores[score or next(iter(scores))]
    evaluation = Evaluation("unused", "rating", QUARTILES)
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
    assert list(Evaluation.scores(df, "generic")) == ["logprob", "mean_logprob"]


def test_evaluation_writes_one_row_per_setting_score_model_and_language(tmp_path):
    """The evaluation writes one row per results directory and score, and fails
    without any."""
    for setting in ("likert_7", "yes_no"):
        for model in ("gemma", "llama"):
            directory = tmp_path / "rating" / setting / model / "english"
            directory.mkdir(parents=True)
            results(seed=len(model)).to_csv(directory / "results.csv")
    Evaluation(str(tmp_path), "rating", QUARTILES).run()
    table = pd.read_csv(tmp_path / "rating" / "evaluation.csv")
    assert table[["setting", "score", "model"]].values.tolist() == [
        ["likert_7", "rating", "gemma"],
        ["likert_7", "rating", "llama"],
        ["yes_no", "log_odds", "gemma"],
        ["yes_no", "log_odds", "llama"],
    ]
    with pytest.raises(FileNotFoundError):
        Evaluation(str(tmp_path), "fill_gap", QUARTILES).run()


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
