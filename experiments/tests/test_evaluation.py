"""Tests of the evaluation of the rating and logprob experiments."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from components.evaluation import Evaluation, agreement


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
        }
    ).rename_axis("row")


def test_rating_agreement_matches_scipy():
    df = results()
    df.loc[3, "rating"] = math.nan
    row = agreement(df, "rating", "english")
    kept = df.dropna()
    assert row["n"] == 39
    assert row["pearson_r"] == pytest.approx(pearsonr(kept.rating, kept.typ_en)[0])
    assert row["spearman_r"] == pytest.approx(spearmanr(kept.rating, kept.typ_en)[0])
    unit = (kept.rating - 1) / 6
    assert row["model_mean"] == pytest.approx(unit.mean())
    assert row["mean_difference"] == pytest.approx((unit - kept.typ_en).mean())


def test_logprob_correlates_the_log_odds():
    df = results()
    row = agreement(df, "logprob", "english")
    logodds = df.logp_yes - df.logp_no
    assert row["pearson_r"] == pytest.approx(pearsonr(logodds, df.typ_en)[0])
    ratio = df.p_yes / (df.p_yes + df.p_no)
    assert row["model_above_0.9"] == pytest.approx((ratio > 0.9).mean())
    quartiles = [row[f"difference_{q}"] for q in ("low", "mid_low", "mid_high", "high")]
    assert all(map(math.isfinite, quartiles))


def test_evaluation_writes_one_row_per_model_and_language(tmp_path):
    for model in ("gemma", "llama"):
        directory = tmp_path / "rating" / model / "english"
        directory.mkdir(parents=True)
        results(seed=len(model)).to_csv(directory / "results.csv")
    Evaluation(results_dir=str(tmp_path), experiment="rating").run()
    table = pd.read_csv(tmp_path / "rating" / "evaluation.csv")
    assert table[["model", "language"]].values.tolist() == [
        ["gemma", "english"],
        ["llama", "english"],
    ]
    with pytest.raises(FileNotFoundError):
        Evaluation(results_dir=str(tmp_path), experiment="logprob").run()


def test_too_few_scores_report_only_their_number():
    df = results(n=10)
    df.loc[3:, "rating"] = math.nan
    assert agreement(df, "rating", "english") == {"n": 3}


def test_quartiles_keep_equal_norms_together_as_qcut_does():
    from utility.dataset import load_members

    members = load_members("../data/typicalities_dataset.csv", "spanish")
    rng = np.random.default_rng(1)
    df = members.assign(
        typ_en=members["typ_es"], rating=rng.integers(1, 8, len(members))
    )
    row = agreement(df, "rating", "english")
    kept = df.dropna(subset=["typ_en"])
    quartile = pd.qcut(kept.typ_en, 4, labels=["low", "mid_low", "mid_high", "high"])
    expected = ((kept.rating - 1) / 6 - kept.typ_en).groupby(quartile, observed=False)
    for name, value in expected.mean().items():
        assert row[f"difference_{name}"] == pytest.approx(value)


def test_a_tie_on_a_quartile_edge_leaves_that_quartile_empty():
    df = results(n=8)
    df["typ_en"] = [0.1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.9]
    row = agreement(df, "rating", "english")
    assert math.isnan(row["difference_mid_low"]) or math.isnan(
        row["difference_mid_high"]
    )
    assert math.isfinite(row["difference_low"]) and math.isfinite(
        row["difference_high"]
    )
