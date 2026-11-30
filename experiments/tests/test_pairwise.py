"""Tests of experiment 2, pairwise."""

import pandas as pd
import pytest

from components.pairwise import Pairwise, pairs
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


def test_pairs_follow_the_dataset_order(dataset):
    members = load_members(str(dataset), "english")
    assert pairs(members, "english") == [(9, 11, "clothing", "poncho", "trousers")]


def test_pairwise_asks_every_pair_once_and_resumes(pair_dataset, backend, build):
    backend.model = FakeModel(reply=lambda p: "B" if "Silla" in p else "maybe")
    pairwise = build(Pairwise, pair_dataset, batch_size=2)
    pairwise.run()
    results = pd.read_csv(pairwise.directory / "results.csv", keep_default_na=False)
    assert results[["row_a", "row_b", "item_a", "item_b"]].values.tolist() == [
        [0, 3, "Poncho", "Gorro"],
        [1, 4, "Silla", "Mesa"],
        [2, 5, "Mano", "Pie"],
    ]
    assert results["winner"].tolist() == ["", "Mesa", ""]
    assert "«ropa»" in backend.model.prompts[0]

    build(Pairwise, pair_dataset, batch_size=2).run()
    assert backend.loads == 1
    build(Pairwise, pair_dataset, batch_size=2, overwrite=True).run()
    assert len(pd.read_csv(pairwise.directory / "results.csv")) == 3
