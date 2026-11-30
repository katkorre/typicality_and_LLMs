"""Tests of the chat model backends shared by every experiment."""

import math
from types import SimpleNamespace

import pytest

from components import models
from components.agent import Agent

DATASET = "../data/typicalities_dataset.csv"


def test_random_model_answers_with_the_letter_of_the_prompt():
    model = models.RandomModel(DATASET)
    prompts = [
        Agent("a", None, ["animal"], language, None).build_prompt(letter, "animal")
        for language in ("english", "german", "spanish")
        for letter in "cbx"
    ]
    model.reseed(1)
    first = model.generate(prompts)
    model.reseed(1)
    assert model.generate(prompts) == first
    assert all(not word or word[0] == "cbx"[i % 3] for i, word in enumerate(first))
    assert all(word in model.words for word in first if word)


class TemplateTokenizer:
    """Writes ``prefix`` before every chat prompt."""

    def __init__(self, bos_token, prefix):
        self.bos_token = bos_token
        self.prefix = prefix

    def apply_chat_template(self, messages, **kwargs):
        return self.prefix + messages[0]["content"]


def test_bos_is_added_only_when_the_template_lacks_it():
    assert not models.needs_bos(TemplateTokenizer("<bos>", "<bos><user>"))
    assert models.needs_bos(TemplateTokenizer("<bos>", "<user>"))
    assert not models.needs_bos(TemplateTokenizer(None, "<user>"))


def test_unexpected_stops_are_reported(caplog):
    from collections import Counter

    models.report_stops(Counter({"end_turn": 5}), expected="end_turn")
    assert not caplog.records
    models.report_stops(Counter({"end_turn": 3, "max_tokens": 2}), expected="end_turn")
    assert "{'max_tokens': 2}" in caplog.text


def fake_sdk(monkeypatch, module, client_class, create):
    """Install a fake SDK ``module`` whose client records its kwargs."""
    import sys
    import types
    from types import SimpleNamespace

    created = {}

    def make_client(**kwargs):
        created.update(kwargs)
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            messages=SimpleNamespace(create=create),
        )

    monkeypatch.setitem(
        sys.modules, module, types.SimpleNamespace(**{client_class: make_client})
    )
    return created


def test_openai_model_sends_the_sampling_and_reports_stops(monkeypatch, caplog):
    from types import SimpleNamespace

    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        reason = "length" if len(requests) == 2 else "stop"
        message = SimpleNamespace(content=None if reason == "length" else "Cat")
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=reason, message=message)]
        )

    created = fake_sdk(monkeypatch, "openai", "OpenAI", create)
    model = models.OpenAIModel(
        model_name="gpt",
        temperature=0.9,
        base_url=None,
        reasoning_effort="none",
        max_retries=8,
    )
    assert created["max_retries"] == 8
    assert model.generate(["a", "b"]) == ["Cat", ""]
    assert requests[0]["temperature"] == 0.9
    assert requests[0]["reasoning_effort"] == "none"
    assert "{'length': 1}" in caplog.text

    requests.clear()
    models.OpenAIModel(
        model_name="gpt",
        temperature=None,
        base_url=None,
        reasoning_effort=None,
        max_retries=8,
    ).generate(["a"])
    assert "temperature" not in requests[0] and "reasoning_effort" not in requests[0]


def test_openai_scores_answers_from_the_first_token_alternatives(monkeypatch):
    requests = []
    alternatives = [("Sí", -0.1), ("Si", -2.5), (" No", -3.0), ("Ne", -4.0)]

    def create(**kwargs):
        requests.append(kwargs)
        top = [SimpleNamespace(token=t, logprob=lp) for t, lp in alternatives]
        content = [SimpleNamespace(top_logprobs=top)]
        logprobs = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=logprobs)])

    fake_sdk(monkeypatch, "openai", "OpenAI", create)
    model = models.OpenAIModel(
        model_name="gpt",
        temperature=0.0,
        base_url=None,
        reasoning_effort="none",
        max_retries=8,
        top_logprobs=20,
    )
    yes, no, nein = model.answer_logprobs("q", [["Sí", "Si"], ["No"], ["Nein"]])
    assert yes == pytest.approx(math.log(math.exp(-0.1) + math.exp(-2.5)))
    assert no == pytest.approx(-3.0)
    assert math.isnan(nein)
    assert requests[0]["top_logprobs"] == 20
    assert requests[0]["temperature"] == 0.0 and requests[0]["logprobs"] is True


@pytest.mark.parametrize("architecture", ["llama", "gemma3"])
def test_hf_log_probabilities_match_the_model(architecture):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    torch.manual_seed(0)
    text = dict(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=40000,
    )
    if architecture == "llama":
        network = transformers.LlamaForCausalLM(transformers.LlamaConfig(**text))
    else:
        vision = dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=28,
            patch_size=14,
        )
        config = transformers.Gemma3Config(
            text_config=dict(text, sliding_window=4), vision_config=vision
        )
        network = transformers.Gemma3ForConditionalGeneration(config)
    network.eval()
    prompt_ids = torch.randint(0, 40000, (1, 9))
    spellings = {"yes": [5], "no": [7, 11, 13]}

    model = models.HFModel.__new__(models.HFModel)
    model.model = network
    model.tokenizer = SimpleNamespace(encode=lambda s, **kwargs: spellings[s])
    model.encode = lambda prompts: {"input_ids": prompt_ids}
    got = model.answer_logprobs("q", [["yes"], ["no"], ["yes", "no"]])

    def brute(ids):
        sequence = torch.cat([prompt_ids, torch.tensor([ids])], dim=1)
        logprobs = network(sequence).logits[0].float().log_softmax(-1)
        start = prompt_ids.shape[1] - 1
        return sum(logprobs[start + k, t].item() for k, t in enumerate(ids))

    want = [brute([5]), brute([7, 11, 13])]
    want.append(math.log(math.exp(want[0]) + math.exp(want[1])))
    assert got == pytest.approx(want, abs=1e-4)
