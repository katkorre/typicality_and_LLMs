"""Tests of the evaluation of the four experiments."""

import math

import numpy as np
import pandas as pd
import pytest
from cinnamon.registry import Registry
from scipy.stats import pearsonr, spearmanr

from components.evaluation import (
    FillGapEvaluation,
    PairwiseEvaluation,
    RatingEvaluation,
    ScattergoriesEvaluation,
    bradley_terry,
    mixed_effects,
    rank_biserial,
    spearman_change,
)
from configurations.base import (
    CATEGORY_EVALUATION,
    MIXED_EFFECTS_EVALUATION,
    PROMPT_LANGUAGE_EVALUATION,
)
from utility.dataset import load_members, typicality_column

QUARTILES = ["low", "mid_low", "mid_high", "high"]
DATASET = "../data/typicalities_dataset.csv"
RATING = ("likert_7", "continuous", "likert_5", "yes_no")


def agreement(df, setting, score=None):
    """Return the agreement of the first score, or of ``score``, of ``setting``."""
    evaluation = (
        RatingEvaluation("unused", QUARTILES, [], {})
        if setting in RATING
        else FillGapEvaluation("unused", QUARTILES)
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
    rating = np.clip(np.round(1 + 6 * human + rng.normal(0, 0.5, n)), 1, 7)
    return pd.DataFrame(
        {
            "concept": "bird",
            "typ_en": human,
            "rating": rating,
            "response": [f"{r:.0f}" for r in rating],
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


def test_yes_no_replaces_a_missing_answer_by_the_rest_of_the_probability():
    """A missing yes or no takes the probability that the other leaves, a certain
    answer stays finite and extreme, and a member without both has no score."""
    df = results()
    odds, ratio = RatingEvaluation.scores(df, "yes_no")["log_odds"]
    partial = df.copy()
    partial.loc[df.p_yes > 0.9, ["p_no", "logp_no"]] = np.nan
    partial.loc[df.p_yes < 0.1, ["p_yes", "logp_yes"]] = np.nan
    assert partial.logp_no.isna().any() and partial.logp_yes.isna().any()
    got, unit = RatingEvaluation.scores(partial, "yes_no")["log_odds"]
    np.testing.assert_allclose(got, odds)
    np.testing.assert_allclose(unit, ratio)
    names = ["p_yes", "p_no", "logp_yes", "logp_no"]
    partial.loc[0, names] = [1.0, np.nan, 0.0, np.nan]
    partial.loc[1, names] = np.nan
    got, _ = RatingEvaluation.scores(partial, "yes_no")["log_odds"]
    assert math.isfinite(got[0]) and got.idxmax() == 0 and math.isnan(got[1])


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
    RatingEvaluation(str(tmp_path), QUARTILES, [], {}).run()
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


def test_only_first_line_models_keep_answers_followed_by_an_explanation(tmp_path):
    """The evaluation parses the raw answers again: every model keeps its exact
    answers, a first-line model also keeps an answer followed by an explanation,
    a model with frames keeps an answer inside a frame, and the row counts the
    answers of each parse status."""
    df = results()
    df["rating"] = math.nan
    df.loc[:9, "response"] = df.loc[:9, "response"] + "\n\nThis rating is based on"
    df.loc[10, "response"] = "No puedo responder a esa pregunta."
    df.loc[11, "response"] = "**Respuesta: " + df.loc[11, "response"] + "**"
    for model in ("gemma", "llama"):
        directory = tmp_path / "rating" / "likert_7" / model / "english"
        directory.mkdir(parents=True)
        df.to_csv(directory / "results.csv")
    frames = {"llama": [r"\**Respuesta:\**\s*(\S+)"]}
    RatingEvaluation(str(tmp_path), QUARTILES, ["llama"], frames).run()
    table = pd.read_csv(tmp_path / "rating" / "evaluation.csv").set_index("model")
    counts = ["exact", "first_line", "framed", "invalid"]
    assert table.loc["gemma", counts].tolist() == [28, 10, 0, 2]
    assert table.loc["llama", counts].tolist() == [28, 10, 1, 1]
    assert (table.loc["gemma", "n"], table.loc["llama", "n"]) == (28, 39)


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
    strength, advantage = bradley_terry(a, b, a_wins, prior=1.0)
    assert strength[0] > strength[1] > strength[2]
    assert np.isfinite(strength).all()
    assert strength.sum() == pytest.approx(0)
    assert advantage == 1.0


def test_bradley_terry_with_position_recovers_the_advantage_of_option_a():
    """When option A wins more often than its strength explains, the position fit
    recovers that advantage, and its strengths follow the true ones more closely
    than those of the plain fit."""
    rng = np.random.default_rng(0)
    true = rng.normal(0, 1, 30)
    pairs = np.array([(i, j) for i in range(30) for j in range(30) if i != j])
    a, b = pairs[rng.permutation(len(pairs))[:400]].T
    theta = 3.0
    odds = theta * np.exp(true[a] - true[b])
    a_wins = rng.random(len(a)) < odds / (1 + odds)
    plain, one = bradley_terry(a, b, a_wins, prior=0.1)
    fitted, advantage = bradley_terry(a, b, a_wins, prior=0.1, position=True)
    assert one == 1.0
    assert advantage == pytest.approx(theta, rel=0.3)
    assert np.corrcoef(fitted, true)[0, 1] >= np.corrcoef(plain, true)[0, 1]


def test_rank_biserial_is_one_when_every_produced_member_is_more_typical():
    """The rank-biserial correlation is 1 when the produced members are the most
    typical, -1 when they are the least, and NaN without both groups."""
    assert rank_biserial([0.8, 0.9], [0.1, 0.2, 0.3])["rank_biserial"] == 1
    assert rank_biserial([0.1], [0.5, 0.9])["rank_biserial"] == -1
    assert math.isnan(rank_biserial([], [0.5])["rank_biserial"])


def test_pairwise_correlates_the_strengths_and_counts_the_pairs(tmp_path):
    """Pairwise correlates the Bradley-Terry strength with the norms, ignores pairs
    without a winner, keeps a choice inside a frame of its model, and reports the
    share of pairs that A wins."""
    from utility.dataset import load_members

    members = load_members(DATASET, "english", limit=2)
    rows = []
    for category, group in members.groupby("concept", sort=False):
        ranked = list(group["english"].items())
        for i, (row_a, a) in enumerate(ranked):
            for row_b, b in ranked[i + 1 :]:
                human = members["typ_en"]
                winner = a if human[row_a] >= human[row_b] else b
                response = "A" if winner == a else "B\n\nBecause"
                rows.append((row_a, row_b, category, a, b, winner, response))
    rows[0] = rows[0][:5] + (None, "?")
    rows[1] = rows[1][:6] + (f"Answer: {rows[1][6][0]}",)
    directory = tmp_path / "pairwise" / "llama" / "english"
    directory.mkdir(parents=True)
    columns = ["row_a", "row_b", "category", "item_a", "item_b", "winner", "response"]
    pd.DataFrame(rows, columns=columns).to_csv(directory / "results.csv", index=False)

    frames = {"llama": [r"Answer: (\S+)"]}
    PairwiseEvaluation(str(tmp_path), QUARTILES, DATASET, 1.0, ["llama"], frames).run()
    table = pd.read_csv(tmp_path / "pairwise" / "evaluation.csv")
    assert table["score"].tolist() == ["bradley_terry", "bradley_terry_position"]
    row = table.iloc[0]
    first_line = sum(response.startswith("B\n") for *_, response in rows)
    assert row["pairs"] == len(rows)
    assert (row["first_line"], row["framed"], row["invalid"]) == (first_line, 1, 1)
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


def mixed_data(slopes: dict, n=300, seed=0, spread=0.5) -> pd.DataFrame:
    """Members of 10 concepts per language, whose norms follow the score with the
    slope of their language, plus an intercept per concept with SD ``spread``."""
    rng = np.random.default_rng(seed)
    parts = []
    for language, slope in slopes.items():
        score = rng.normal(size=n)
        concept = rng.integers(0, 10, n)
        human = slope * score + rng.normal(0, spread, 10)[concept] + rng.normal(size=n)
        parts.append(
            pd.DataFrame({"score": score, "human": human, "concept": concept}).assign(
                language=language
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_mixed_effects_recovers_the_slopes_and_tests_their_difference():
    """Standardized slopes follow the order of the true slopes, and the
    likelihood-ratio test separates different slopes from equal ones."""
    row = mixed_effects(
        mixed_data({"english": 2.0, "german": 1.0, "spanish": 0.2}), True
    )
    assert row["n"] == 900 and row["converged"]
    assert row["slope_english"] > row["slope_german"] > row["slope_spanish"] > 0
    assert row["lr_p"] < 0.001
    equal = mixed_effects(
        mixed_data({"english": 1.0, "german": 1.0, "spanish": 1.0}), True
    )
    assert equal["lr_p"] > 0.01


def test_mixed_effects_evaluation_fits_every_member_and_the_shared_ones(tmp_path):
    """The evaluation fits the selected score of every model with all three
    languages, on every member and on the members rated in every language, and
    skips a model that lacks a language."""
    rng = np.random.default_rng(0)
    for model, languages in (
        ("llama", ["english", "german", "spanish"]),
        ("gemma", ["english"]),
    ):
        for language in languages:
            df = load_members(DATASET, language)
            human = df[typicality_column(language)].fillna(0.5)
            rating = np.clip(np.round(1 + 6 * human + rng.normal(0, 1, len(df))), 1, 7)
            df = df.assign(rating=rating, response=[f"{r:.0f}" for r in rating])
            directory = tmp_path / "rating" / "likert_7" / model / language
            directory.mkdir(parents=True)
            df.to_csv(directory / "results.csv")
    Registry.from_key(MIXED_EFFECTS_EVALUATION, results_dir=str(tmp_path)).run()
    table = pd.read_csv(tmp_path / "mixed_effects" / "evaluation.csv")
    assert table[["experiment", "model", "subset"]].values.tolist() == [
        ["rating", "llama", "all"],
        ["rating", "llama", "shared"],
    ]
    all_members, shared = table["n"]
    assert shared < all_members
    assert table["category_intercepts"].tolist() == ["random", "fixed"]
    assert (table[["slope_english", "slope_german", "slope_spanish"]] > 0).all().all()


def test_category_evaluation_correlates_within_every_category(tmp_path):
    """The evaluation correlates the selected score with the norms within every
    category with enough members, and a category with a single rating counts
    among the categories but has no correlation."""
    df = load_members(DATASET, "english")
    human = df["typ_en"]
    rating = np.clip(np.round(1 + 6 * human), 1, 7)
    first = df["concept"].iloc[0]
    rating[df["concept"] == first] = 4
    df = df.assign(rating=rating, response=[f"{r:.0f}" for r in rating])
    directory = tmp_path / "rating" / "likert_7" / "llama" / "english"
    directory.mkdir(parents=True)
    df.to_csv(directory / "results.csv")
    Registry.from_key(CATEGORY_EVALUATION, results_dir=str(tmp_path)).run()
    by_category = pd.read_csv(
        tmp_path / "per_category" / "evaluation_by_category.csv"
    ).set_index("category")
    sizes = df.groupby("concept").size()
    assert set(by_category.index) == set(sizes[sizes >= 5].index)
    assert math.isnan(by_category.loc[first, "spearman_r"])
    second = by_category.drop(first).index[0]
    members = df[df["concept"] == second]
    expected = spearmanr(members["rating"], members["typ_en"]).statistic
    assert by_category.loc[second, "spearman_r"] == pytest.approx(expected)
    row = pd.read_csv(tmp_path / "per_category" / "evaluation.csv").iloc[0]
    correlations = by_category["spearman_r"]
    assert row["categories"] == len(by_category)
    assert row["median"] == pytest.approx(correlations.median())
    assert row["significant"] == pytest.approx(
        (by_category["spearman_p"] < 0.05).sum() / len(by_category)
    )


def test_a_group_variance_on_the_boundary_does_not_converge():
    """Without any concept intercept, the group variance lies on zero, and the fit
    reports no convergence although statsmodels marks it converged."""
    data = mixed_data({"english": 1.0, "german": 1.0, "spanish": 1.0}, spread=0)
    assert not mixed_effects(data, True)["converged"]


def test_spearman_change_matches_scipy_and_covers_no_change():
    """The correlations equal those of scipy, equal scores give no change, and a noisy
    score gives an interval below zero."""
    rng = np.random.default_rng(0)
    human = pd.Series(rng.normal(size=300))
    good = human + rng.normal(0, 0.3, 300)
    bad = human + rng.normal(0, 3, 300)
    same = spearman_change(good, good, human)
    assert (same["change"], same["change_low"], same["change_high"]) == (0, 0, 0)
    row = spearman_change(good.round(), bad.round(), human)
    before = spearmanr(good.round(), human).statistic
    after = spearmanr(bad.round(), human).statistic
    assert row["spearman_native"] == pytest.approx(before)
    assert row["change"] == pytest.approx(after - before)
    assert row["change_low"] < row["change"] < row["change_high"] < 0


def test_prompt_language_evaluation_pairs_both_prompts(tmp_path, caplog):
    """The evaluation compares the members scored under both prompts, counts the equal
    answers and winners, skips a run without its native run, and leaves the native
    evaluation alone."""
    members = load_members(DATASET, "spanish", limit=1)
    ratings = 1 + (members["typ_es"].rank(pct=True) * 6).round()
    rating = members.assign(rating=ratings, response=ratings.map("{:.0f}".format))
    english = rating.copy()
    english.iloc[0, english.columns.get_loc("response")] = "I cannot answer."
    flip = english.index[1]
    english.loc[flip, "response"] = "1" if rating.loc[flip, "response"] != "1" else "2"

    group = members.iloc[:6]
    rows = [(a, b) for i, a in enumerate(group.index) for b in group.index[i + 1 :]]
    pairs = pd.DataFrame(rows, columns=["row_a", "row_b"]).assign(category="animal")
    for side in "ab":
        pairs[f"item_{side}"] = pairs[f"row_{side}"].map(group["spanish"])
    a_wins = pairs["row_a"].map(group["typ_es"]) > pairs["row_b"].map(group["typ_es"])
    pairs["response"] = np.where(a_wins, "A", "B")
    changed = pairs.copy()
    changed.loc[0, "response"] = "B" if pairs.loc[0, "response"] == "A" else "A"

    for path, table in (
        ("rating/likert_7/gemma/spanish", rating),
        ("rating/english_prompt/likert_7/gemma/spanish", english),
        ("rating/english_prompt/likert_7/gpt/spanish", english),
        ("pairwise/gemma/spanish", pairs),
        ("pairwise/english_prompt/gemma/spanish", changed),
    ):
        (tmp_path / path).mkdir(parents=True)
        table.to_csv(tmp_path / path / "results.csv", index=table is not pairs)
    Registry.from_key(PROMPT_LANGUAGE_EVALUATION, results_dir=str(tmp_path)).run()
    table = pd.read_csv(tmp_path / "prompt_language" / "evaluation.csv")
    assert table["experiment"].tolist() == ["rating", "pairwise", "pairwise"]
    assert "gpt" in caplog.text and set(table["model"]) == {"gemma"}
    first = table.iloc[0]
    assert first["n"] == len(members) - 1
    assert first["same_answer"] == pytest.approx(1 - 1 / (len(members) - 1))
    assert (first["invalid_native"], first["invalid_english"]) == (0, 1)
    assert table.iloc[1]["n"] == 6
    assert table.iloc[1]["same_answer"] == pytest.approx(14 / 15)
    evaluation = RatingEvaluation(str(tmp_path), QUARTILES, [], {})
    assert [entry["model"] for entry in evaluation.members()] == ["gemma"]
