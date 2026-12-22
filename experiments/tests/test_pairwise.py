"""Tests of experiment 2, pairwise."""

import pandas as pd
import pytest

from conftest import FakeModel
from utility.dataset import load_members


@pytest.fixture
def pair_dataset(tmp_path):
    """Two Spanish members in each of three categories."""
    path = tmp_path / "pairs.csv"
    pd.DataFrame(
        {
            "concept": ["clothing", "furniture", "body part"] * 2,
            "spanish": ["Poncho", "Silla", "Mano", "Gorro", "Mesa", "Pie"],
            "typ_es": [0.5] * 6,
        }
    ).to_csv(path)
    return path


def test_pairs_are_formed_within_each_category(dataset, build):
    """Pairs are formed within each category, once per pair of members."""
    pairwise = build("pairwise", dataset, language="english")
    members = load_members(str(dataset), "english")
    ((row_a, row_b, category, a, b),) = pairwise.pairs(members)
    assert {row_a, row_b} == {9, 11} and category == "clothing"
    assert {a, b} == {"poncho", "trousers"}


def test_the_seed_draws_the_order_of_every_pair(build):
    """The seed and the dataset rows draw option A, so the same seed gives the same
    order and about half the pairs put the later dataset member first."""
    members = load_members("../data/typicalities_dataset.csv", "english", limit=3)
    first = build("pairwise", "../data/typicalities_dataset.csv", language="english")
    again = build("pairwise", "../data/typicalities_dataset.csv", language="english")
    other = build(
        "pairwise", "../data/typicalities_dataset.csv", language="english", seed=7
    )
    pairs = first.pairs(members)
    assert pairs == again.pairs(members)
    assert pairs != other.pairs(members)
    swapped = sum(row_a > row_b for row_a, row_b, *_ in pairs) / len(pairs)
    assert 0.45 < swapped < 0.55


def test_pairwise_asks_every_pair_once_and_resumes(pair_dataset, backend, build):
    """Every pair is asked once, its winner stored, and a finished run asks nothing
    again."""
    backend.model = FakeModel(reply=lambda p: "B" if "Silla" in p else "maybe")
    pairwise = build("pairwise", pair_dataset, batch_size=2)
    pairwise.run()
    results = pd.read_csv(pairwise.directory / "results.csv", keep_default_na=False)
    pairs = [{a, b} for a, b in results[["row_a", "row_b"]].values.tolist()]
    assert pairs == [{0, 3}, {1, 4}, {2, 5}]
    assert results["winner"].tolist() == ["", results.loc[1, "item_b"], ""]
    assert "«ropa»" in backend.model.prompts[0]
    assert backend.model.decodings[0]["temperature"] == 0.0

    build("pairwise", pair_dataset, batch_size=2).run()
    assert backend.loads == 1
    build("pairwise", pair_dataset, batch_size=2, overwrite=True).run()
    assert len(pd.read_csv(pairwise.directory / "results.csv")) == 3


def test_an_english_prompt_asks_the_same_pairs_in_the_same_order(
    pair_dataset, backend, build
):
    """An English prompt names the category in English, keeps the Spanish members, and
    shows every pair in the order of the native prompt."""
    backend.model = FakeModel(reply=lambda p: "A")
    native = build("pairwise", pair_dataset)
    english = build("pairwise", pair_dataset, prompt_language="english")
    native.run()
    english.run()
    first, second = (
        pd.read_csv(run.directory / "results.csv") for run in (native, english)
    )
    pd.testing.assert_frame_equal(first, second)
    assert english.directory.parts[-3:] == ("english_prompt", "llama", "spanish")
    a, b = first.loc[1, ["item_a", "item_b"]]
    assert backend.model.prompts[4] == (
        "You are participating in a psychology experiment.\n\n"
        'Which is a more typical example of the category "furniture": '
        f'"{a}" or "{b}"?\n'
        f'Respond with ONLY one letter: A or B.\nA = "{a}"\nB = "{b}"'
    )
