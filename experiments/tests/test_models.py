"""Tests of the chat model backends shared by every experiment."""

import math
from types import SimpleNamespace

import pytest

from components import models
from components.agent import Agent

DATASET = "../data/typicalities_dataset.csv"


def test_random_model_answers_with_the_letter_of_the_prompt():
    """The random model answers with a dataset word of the prompt letter, repeatably
    for a seed."""
    model = models.RandomModel(DATASET, seeded=True)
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
    """The BOS token is added only when the chat template does not write it."""
    needs_bos = models.HFModel.needs_bos
    assert not needs_bos(TemplateTokenizer("<bos>", "<bos><user>"))
    assert needs_bos(TemplateTokenizer("<bos>", "<user>"))
    assert not needs_bos(TemplateTokenizer(None, "<user>"))


def test_a_pinned_date_replaces_the_current_date():
    """A fixed date replaces the current date of a chat template, and a template
    without one is refused instead of left unchanged."""
    template = 'The current date is {{ strftime_now("%Y-%m-%d") }}.'
    pinned = models.HFModel.pin_date(template, "2025-12-01")
    assert pinned == 'The current date is {{ "2025-12-01" }}.'
    with pytest.raises(ValueError, match="does not write"):
        models.HFModel.pin_date("No date.", "2025-12-01")


def test_answer_tokens_follow_the_prompt():
    """An answer is tokenized after the chat text, without the space marker that a
    SentencePiece tokenizer puts before a text of its own."""

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            return f"<user>{messages[0]['content']}<bot>\n"

        def encode(self, text, add_special_tokens):
            return [ord(c) for c in ("_" + text if text[0] != "<" else text)]

    model = models.HFModel.__new__(models.HFModel)
    model.tokenizer, model.chat_template_options = Tokenizer(), {}
    assert model.answer_ids("q", "Yes") == [ord(c) for c in "Yes"]


def test_unexpected_stops_are_reported(caplog):
    """Answers that end for another reason than the expected one are logged."""
    from collections import Counter

    report_stops = models.OpenAIModel.report_stops
    report_stops(Counter({"end_turn": 5}), expected="end_turn")
    assert not caplog.records
    report_stops(Counter({"end_turn": 3, "max_tokens": 2}), expected="end_turn")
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
    """GPT receives the temperature and the reasoning effort, but no top-p or token
    budget."""
    from types import SimpleNamespace

    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        reason = "length" if kwargs["messages"][0]["content"] == "b" else "stop"
        message = SimpleNamespace(content=None if reason == "length" else "Cat")
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=reason, message=message)]
        )

    created = fake_sdk(monkeypatch, "openai", "OpenAI", create)
    model = models.OpenAIModel(
        model_name="gpt",
        base_url=None,
        reasoning_effort="none",
        max_retries=8,
        top_logprobs=20,
        concurrency=4,
        seeded=False,
    )
    assert created["max_retries"] == 8
    decoding = {"max_new_tokens": 30, "temperature": 0.8, "top_p": 0.9}
    assert model.generate(["a", "b"], **decoding) == ["Cat", ""]
    assert requests[0]["temperature"] == 0.8
    assert requests[0]["reasoning_effort"] == "none"
    assert "top_p" not in requests[0] and "max_tokens" not in requests[0]
    assert "{'length': 1}" in caplog.text

    requests.clear()
    models.OpenAIModel(
        model_name="gpt",
        base_url=None,
        reasoning_effort=None,
        max_retries=8,
        top_logprobs=20,
        concurrency=4,
        seeded=False,
    ).generate(["a"], **decoding)
    assert "reasoning_effort" not in requests[0]


def test_openai_requests_overlap_and_answers_keep_the_prompt_order(monkeypatch):
    """GPT sends up to ``concurrency`` requests at a time, and returns the answers
    in the order of the prompts even when later requests finish first."""
    import threading
    import time

    lock, active, peak = threading.Lock(), [0], [0]

    def create(**kwargs):
        prompt = kwargs["messages"][0]["content"]
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05 / (1 + int(prompt)))
        with lock:
            active[0] -= 1
        message = SimpleNamespace(content=f"answer {prompt}")
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=message)]
        )

    fake_sdk(monkeypatch, "openai", "OpenAI", create)
    model = models.OpenAIModel(
        model_name="gpt",
        base_url=None,
        reasoning_effort="none",
        max_retries=8,
        top_logprobs=20,
        concurrency=3,
        seeded=False,
    )
    prompts = [str(i) for i in range(9)]
    decoding = {"max_new_tokens": 30, "temperature": 0.0, "top_p": 1.0}
    assert model.generate(prompts, **decoding) == [f"answer {p}" for p in prompts]
    assert peak[0] == 3


def test_openai_scores_answers_from_the_first_token_alternatives(monkeypatch):
    """GPT scores an answer from its first-token alternatives, and NaN when it is
    missing."""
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
        base_url=None,
        reasoning_effort="none",
        max_retries=8,
        top_logprobs=20,
        concurrency=4,
        seeded=False,
    )
    yes, no, nein = model.answer_logprobs("q", [["Sí", "Si"], ["No"], ["Nein"]])
    assert yes == pytest.approx(math.log(math.exp(-0.1) + math.exp(-2.5)))
    assert no == pytest.approx(-3.0)
    assert math.isnan(nein)
    assert requests[0]["top_logprobs"] == 20
    assert requests[0]["temperature"] == 0.0 and requests[0]["logprobs"] is True


@pytest.mark.parametrize("architecture", ["llama", "gemma3"])
def test_hf_log_probabilities_match_the_model(architecture):
    """The float32 answer and completion log-probabilities equal those of a full
    forward pass of tiny Llama and Gemma 3 models."""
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
    model.answer_ids = lambda prompt, answer: spellings[answer]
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
    for completion, ids in spellings.items():
        total, tokens = model.completion_logprob("q", completion)
        assert total == pytest.approx(brute(ids), abs=1e-4) and tokens == len(ids)


def test_hf_decoding_is_greedy_at_temperature_zero(monkeypatch):
    """Temperature 0 decodes greedily, and a positive temperature samples with top-p."""
    torch = pytest.importorskip("torch")

    calls = []

    class Network:
        device = "cpu"

        def generate(self, input_ids, **kwargs):
            calls.append(kwargs)
            return torch.cat([input_ids, torch.ones_like(input_ids[:, :1])], dim=1)

    class Tokenizer:
        pad_token_id = 0

        def batch_decode(self, ids, **kwargs):
            return ["x"] * len(ids)

    model = models.HFModel.__new__(models.HFModel)
    model.model, model.tokenizer, model.batch_size = Network(), Tokenizer(), 8
    model.encode = lambda prompts: {"input_ids": torch.zeros(len(prompts), 3).long()}
    model.generate(["a"], max_new_tokens=5, temperature=0.0, top_p=0.9)
    model.generate(["a"], max_new_tokens=5, temperature=0.8, top_p=0.9)
    assert calls[0]["do_sample"] is False and "temperature" not in calls[0]
    assert calls[1]["do_sample"] is True
    assert calls[1]["temperature"] == 0.8 and calls[1]["top_p"] == 0.9
