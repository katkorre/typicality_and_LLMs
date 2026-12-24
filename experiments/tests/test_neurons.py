"""Tests of the neuron analysis."""

import contextlib
import json

import numpy as np
import pandas as pd
import pytest
from cinnamon.registry import Registry
from scipy.stats import spearmanr

import run
from components import models
from components.evaluation import NeuronEvaluation, expected_overlap, range_drop
from components.neurons import (
    correlations,
    random_sets,
    residualize,
    split_categories,
)
from conftest import FakeModel


def test_residuals_hold_no_group_mean_and_no_covariate():
    """The residuals are orthogonal to every group and to the covariate."""
    rng = np.random.default_rng(0)
    groups = np.repeat(["a", "b", "c"], 10)
    covariate = rng.normal(size=30)
    values = rng.normal(size=(30, 4)) + 3 * covariate[:, None]
    result = residualize(values, groups, covariate)
    for group in "abc":
        assert np.allclose(result[groups == group].mean(axis=0), 0)
    assert np.allclose(covariate @ result, 0)


def test_correlations_find_typicality_but_not_frequency():
    """A neuron that follows the part of typicality beyond frequency correlates,
    while a neuron that follows frequency alone does not, although frequency
    drives the norms."""
    rng = np.random.default_rng(1)
    n = 400
    concepts = np.repeat(["a", "b", "c", "d"], n // 4)
    frequency = rng.normal(size=n)
    beyond = rng.normal(size=n)
    human = 0.5 * pd.factorize(concepts)[0] + 2 * frequency + beyond
    activations = np.column_stack(
        [
            beyond + 0.1 * rng.normal(size=n),
            frequency + 0.01 * rng.normal(size=n),
            np.ones(n),
        ]
    ).astype(np.float16)
    members = pd.DataFrame(
        {"concept": concepts, "human": human, "frequency": frequency}
    )
    r = correlations(activations, np.arange(n), members)
    assert r[0] > 0.9
    assert abs(r[1]) < 0.15
    assert r[2] == 0


def test_controls_separate_the_rating_from_the_norms():
    """A neuron that follows only the rating of the model correlates with the
    norms through the rating alone, so that correlation vanishes once the
    rating is controlled, while its correlation with the rating stays."""
    rng = np.random.default_rng(2)
    n = 400
    human = rng.normal(size=n)
    rating = human + rng.normal(size=n)
    activations = (rating + 0.05 * rng.normal(size=n))[:, None]
    members = pd.DataFrame(
        {
            "concept": np.repeat(["a", "b"], n // 2),
            "human": human,
            "rating": rating,
            "frequency": rng.normal(size=n),
        }
    )
    rows = np.arange(n)
    assert correlations(activations, rows, members)[0] > 0.6
    assert abs(correlations(activations, rows, members, controls=("rating",))[0]) < 0.1
    options = dict(target="rating", controls=("human",))
    assert correlations(activations, rows, members, **options)[0] > 0.9


def test_categories_split_in_two_halves_by_seed():
    """The halves are disjoint, cover every category, follow the seed, and the
    selection half takes the extra category."""
    concepts = ["a", "b", "c", "d", "e", "a"]
    selection, held_out = split_categories(concepts, 42)
    assert len(selection) == 3 and len(held_out) == 2
    assert sorted(selection + held_out) == list("abcde")
    assert split_categories(concepts, 42) == (selection, held_out)
    splits = {tuple(split_categories(concepts, seed)[0]) for seed in range(20)}
    assert len(splits) > 1


def test_random_sets_match_the_layers_of_the_selection():
    """A random set has as many neurons per layer as the selected set, and none
    of the selected neurons."""
    selected = np.array([0, 1, 9, 10, 11, 30])
    sets = random_sets(
        selected, width=10, layers=4, count=3, rng=np.random.default_rng(0)
    )
    assert sets.shape == (3, 6)
    for neurons in sets:
        assert np.bincount(neurons // 10, minlength=4).tolist() == [3, 2, 0, 1]
        assert not np.isin(neurons, selected).any()


def test_matched_sets_skip_the_neurons_above_the_selection():
    """A matched set draws no neuron larger than the largest selected neuron of
    its layer."""
    selected = np.array([0, 1, 9, 10, 15, 35])
    magnitude = np.arange(40.0) % 10
    sets = random_sets(selected, 10, 4, 20, np.random.default_rng(0), magnitude)
    for neurons in sets:
        assert np.bincount(neurons // 10, minlength=4).tolist() == [3, 2, 0, 1]
        assert not np.isin(neurons, selected).any()
    assert set(sets[:, 3:5].flat) <= {11, 12, 13, 14}
    assert set(sets[:, 5]) <= {30, 31, 32, 33, 34}


def test_expected_overlap_matches_random_draws():
    """The mean and the standard deviation of the overlap of random sets with
    the layers of two given sets match a simulation."""
    width, a, b = 20, np.array([0, 1, 2, 3, 25, 26]), np.array([4, 5, 21, 22, 23, 24])
    mean, sd = expected_overlap([a, b], width)
    rng = np.random.default_rng(0)

    def draw(neurons):
        counts = np.bincount(neurons // width, minlength=2)
        layers = [np.arange(layer * width, (layer + 1) * width) for layer in range(2)]
        return np.concatenate(
            [rng.choice(pool, n, replace=False) for pool, n in zip(layers, counts)]
        )

    shared = [len(np.intersect1d(draw(a), draw(b))) for _ in range(20000)]
    assert mean == pytest.approx(np.mean(shared), abs=0.03)
    assert sd == pytest.approx(np.std(shared), abs=0.03)


def test_range_drop_separates_the_distribution_from_the_order():
    human = pd.Series(np.arange(40.0))
    coarse = pd.Series(np.repeat([3.0, 4.0], 20))
    expected = 1 - spearmanr(coarse, human).statistic
    assert range_drop(human, coarse, human) == pytest.approx(expected)
    # The order of the ablated ratings does not count, only their distribution.
    assert range_drop(human, coarse[::-1].reset_index(drop=True), human) == (
        pytest.approx(expected)
    )
    assert range_drop(human, human[::-1].reset_index(drop=True), human) == (
        pytest.approx(0)
    )
    assert np.isnan(range_drop(human, pd.Series(np.full(40, 4.0)), human))


class NeuronModel(FakeModel):
    """Two layers of four neurons. A neuron of a prompt is a fixed function of
    its text, and an ablation lowers every rating and raises the
    log-likelihood loss."""

    ffn_layers = [None, None]

    def __init__(self):
        super().__init__(reply=lambda prompt: "2" if self.ablated else "5\nwhy")
        self.ablated = None
        self.ablations = []

    def ffn_activations(self, prompts):
        rng = np.random.default_rng([len(p) for p in prompts])
        return rng.normal(size=(len(prompts), 8)).astype(np.float16), MEANS

    @contextlib.contextmanager
    def ablate(self, neurons, values, first=0):
        self.ablated = (neurons.tolist(), values.tolist(), first)
        self.ablations.append(self.ablated)
        yield
        self.ablated = None

    def text_nll(self, texts, tokens):
        return [(tokens * (2.0 if self.ablated else 1.0), tokens) for _ in texts]

    def token_nll(self, texts, tokens):
        loss = 1.0 + (1 - self.ablated[2] if self.ablated else 0.0)
        rows = len(texts)
        return np.ones((rows, tokens + 1), int), np.full((rows, tokens), loss)


#: The means of the fake neurons, all of one magnitude, so that a matched set
#: may draw any neuron of the layer.
MEANS = np.array([1.0, -1.0] * 4)


# The fake ratings are constant, so their correlations are undefined.
@pytest.mark.filterwarnings("ignore::scipy.stats.ConstantInputWarning")
def test_neurons_record_select_ablate_and_evaluate(dataset, backend, tmp_path):
    """A run records every language, selects one set per seed and language with
    its random sets, and rates and scores every condition in every language.
    A second run does nothing, and the evaluation writes its five tables."""
    wikipedia = tmp_path / "wikipedia"
    wikipedia.mkdir()
    for language in ("english", "spanish"):
        lines = [json.dumps({"text": f"{language} {n}"}) for n in range(3)]
        (wikipedia / f"{language}.jsonl").write_text("\n".join(lines) + "\n")
    backend.model = NeuronModel()
    (key,) = run.select_keys("neurons", ["llama"], {})
    results = tmp_path / "results"
    options = dict(
        dataset_path=str(dataset),
        results_dir=str(results / "neurons"),
        languages=["english", "spanish"],
        seeds=[7],
        random_sets=2,
        matched_sets=2,
        wikipedia_dir=str(wikipedia),
        perplexity_tokens=16,
    )
    Registry.from_key(key, **options).run()

    model_dir = results / "neurons" / "llama"
    members = pd.read_csv(model_dir / "spanish" / "results.csv", index_col="row")
    assert members.index.tolist() == [9, 13, 18]
    assert np.load(model_dir / "english" / "means.npy").shape == (2, 4)
    found = np.load(model_dir / "selection" / "seed_7" / "english.npz")
    assert found["selected"].shape == (1,) and found["random"].shape == (2, 1)
    matched = np.load(model_dir / "selection" / "seed_7" / "matched" / "english.npz")
    assert matched["matched"].shape == (2, 1)
    conditions = sorted(model_dir.glob("ablation/**/perplexity.csv"))
    assert len(conditions) == (1 + 2 * 5) * 2
    # The means of the target language hold the ablated neurons.
    neurons, values, _ = backend.model.ablations[0]
    assert values == MEANS[neurons].tolist()
    ablated = pd.read_csv(
        model_dir / "ablation" / "seed_7" / "english" / "spanish" / "results.csv",
        dtype={"response": str},
    )
    assert ablated["response"].eq("2").all()
    assert backend.loads == 1

    Registry.from_key(key, **options).run()
    assert backend.loads == 1, "finished results build no model"

    evaluation = NeuronEvaluation(
        str(results), first_line_models=["llama"], answer_frames={}
    )
    evaluation.run()
    tables = {
        name: pd.read_csv(results / "neurons" / f"{name}.csv")
        for name in ("selection", "overlap", "transfer", "confound", "evaluation")
    }
    assert len(tables["selection"]) == 2
    assert tables["overlap"]["languages"].tolist() == ["english+spanish"]
    assert len(tables["transfer"]) == 2 * 2
    confound = tables["confound"]
    assert confound["language"].tolist() == ["english", "spanish"]
    assert (confound["n_held_out"] > 0).all()
    assert {"human_without_rating", "random_rating_without_human"} <= set(confound)
    table = tables["evaluation"]
    assert len(table) == len(conditions)
    reference = table[table["set"] == "none"]
    assert reference["first_line"].tolist() == [5, 3]
    selected = table[table["set"] == "selected"]
    assert selected["perplexity_ratio"].tolist() == pytest.approx([np.e] * 4)
    assert selected["nll_change_low"].tolist() == pytest.approx([1.0] * 4)
    assert table["set"].str.startswith("matched").sum() == 2 * 2 * 2
    assert {"drop_z", "drop_matched_z", "range_drop"} <= set(table)

    # The repository leaves the activations out, so a clone lacks them.
    (model_dir / "spanish" / "activations.npy").unlink()
    assert evaluation.tables() == {}

    (check,) = run.select_keys("neuron_perplexity", ["llama"], {})
    Registry.from_key(
        check,
        results_dir=str(results / "neurons"),
        languages=["english", "spanish"],
        seeds=[7],
        wikipedia_dir=str(wikipedia),
        perplexity_tokens=20,
    ).run()
    losses = np.load(model_dir / "perplexity_check" / "seed_7" / "spanish.npz")
    assert sorted(losses) == sorted(
        ["tokens", "none", "english", "english_spare_first", "spanish"]
        + ["spanish_spare_first"]
    )
    assert losses["tokens"].shape == (3, 21) and losses["none"].shape == (3, 20)
    assert (losses["english"] == 2).all() and (losses["english_spare_first"] == 1).all()


def tiny_model(architecture: str):
    """Return an HFModel around a tiny random network of one of the
    architectures of the open models, whose prompts are given as token ids.

    Llama stands for Salamandra and EuroLLM as well, which share its
    architecture. The networks of Gemma 3, Qwen3.5 and Ministral 3 hold a
    vision encoder, as the released checkpoints do.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    text = dict(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=100,
    )
    vision = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
    )
    if architecture == "llama":
        network = transformers.LlamaForCausalLM(transformers.LlamaConfig(**text))
    elif architecture == "gemma3":
        config = transformers.Gemma3Config(
            text_config=dict(text, sliding_window=4), vision_config=vision
        )
        network = transformers.Gemma3ForConditionalGeneration(config)
    elif architecture == "qwen3_5":
        # Qwen3.5 alternates linear attention with full attention.
        layer_types = ["linear_attention", "linear_attention", "full_attention"]
        config = transformers.Qwen3_5Config(
            text_config=dict(text, layer_types=layer_types),
            vision_config=dict(
                depth=1, hidden_size=32, intermediate_size=64, num_heads=2
            ),
        )
        network = transformers.Qwen3_5ForConditionalGeneration(config)
    else:
        config = transformers.Mistral3Config(
            text_config=dict(text, model_type="ministral3"),
            vision_config=dict(vision, head_dim=16),
        )
        network = transformers.Mistral3ForConditionalGeneration(config)
    network.eval()
    model = models.HFModel.__new__(models.HFModel)
    model.model, model.batch_size = network, 2

    def encode(prompts):
        ids = [list(map(int, prompt.split())) for prompt in prompts]
        length = max(map(len, ids))
        return {
            "input_ids": torch.tensor([[0] * (length - len(i)) + i for i in ids]),
            "attention_mask": torch.tensor(
                [[0] * (length - len(i)) + [1] * len(i) for i in ids]
            ),
        }

    model.encode = encode
    return model, torch


def mlp_inputs(model, torch, prompts):
    """Return the neurons of every layer at every position, computed from the
    input of each feed-forward block, without the hooks under test."""
    blocks = [layer.mlp for layer in model.model.get_decoder().layers]
    found = {}
    handles = [
        block.register_forward_hook(
            lambda module, args, output, i=i: found.__setitem__(
                i, module.act_fn(module.gate_proj(args[0])) * module.up_proj(args[0])
            )
        )
        for i, block in enumerate(blocks)
    ]
    encoded = model.encode(prompts)
    with torch.inference_mode():
        model.model.get_decoder()(**encoded)
    for handle in handles:
        handle.remove()
    return [found[i] for i in range(len(blocks))], encoded["attention_mask"]


ARCHITECTURES = ["llama", "gemma3", "qwen3_5", "ministral3"]


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_activations_and_ablation_hold_the_neurons(architecture):
    """The recorded neurons equal those of the feed-forward blocks at the last
    token, the means skip the first token and the padding, and an ablation
    holds the chosen neurons inside its block only."""
    model, torch = tiny_model(architecture)
    assert len(model.ffn_layers) == 3
    prompts = ["5 6 7 8 9", "11 12 13", "20 21 22 23", "30 31"]
    last, means = model.ffn_activations(prompts)
    assert last.shape == (4, 3 * 48) and last.dtype == np.float16

    inputs, mask = mlp_inputs(model, torch, prompts)
    want = torch.cat([x[:, -1] for x in inputs], dim=1).float().numpy()
    assert np.allclose(last, want, atol=1e-2)
    counted = mask.bool() & (mask.cumsum(dim=1) > 1)
    want_means = torch.cat([x[counted].double().mean(0) for x in inputs]).numpy()
    assert np.allclose(means, want_means, atol=1e-4)

    neurons, values = np.array([3, 48 + 7, 2 * 48]), np.array([0.5, -1.0, 2.0])
    with model.ablate(neurons, values):
        held, _ = model.ffn_activations(prompts)
    flat = held.astype(np.float32)
    assert np.allclose(flat[:, neurons], values)
    # The later layers read the held neurons of the first layer.
    later = np.setdiff1d(np.arange(48, 3 * 48), neurons)
    assert not np.allclose(flat[:, later], last[:, later], atol=1e-3)
    after, _ = model.ffn_activations(prompts)
    assert np.array_equal(after, last), "the hooks leave with the block"


def test_ablation_can_spare_the_first_position():
    """From ``first`` on, the ablation holds the neurons, and before it they
    keep their values."""
    model, torch = tiny_model("llama")
    seen = []
    with model.ablate(np.array([3]), np.array([0.5]), first=1):
        handle = model.ffn_layers[0].register_forward_pre_hook(
            lambda module, args: seen.append(args[0][0, :, 3].clone())
        )
        with torch.inference_mode():
            model.model.get_decoder()(torch.tensor([[1, 5, 6, 7]]))
        handle.remove()
    assert seen[0][0] != 0.5
    assert torch.allclose(seen[0][1:], torch.tensor(0.5))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_text_nll_matches_the_model(architecture):
    """The loss of the first tokens of a text, after the BOS token, equals that of
    a full forward pass, and a short text is refused."""
    model, torch = tiny_model(architecture)

    class Tokenizer:
        bos_token_id = 1

        def encode(self, text, add_special_tokens):
            return list(map(int, text.split()))

    model.tokenizer = Tokenizer()
    texts = ["5 6 7 8 9 10", "40 41 42 43 44", "70 71 72 73"]
    got = model.text_nll(texts, 4)
    for text, (nll, tokens) in zip(texts, got):
        ids = torch.tensor([[1] + list(map(int, text.split()))[:4]])
        with torch.inference_mode():
            logprobs = model.model(ids).logits[0].float().log_softmax(-1)
        want = -sum(logprobs[k, ids[0, k + 1]].item() for k in range(4))
        assert nll == pytest.approx(want, abs=1e-3) and tokens == 4
    with pytest.raises(ValueError, match="holds 4 tokens"):
        model.text_nll(texts, 5)
