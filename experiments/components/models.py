"""Chat models behind one interface, whatever serves the model.

Each model is a component of configurations.models, which an experiment builds
from its model key only when it has work left. Every model receives the prompt
as a single user message. A model generates a list of prompts with the
decoding of the experiment and returns one text per prompt, in order. A model
can also return the log-probability of each of a few answers to one prompt,
or of one whole completion of a prompt.
Libraries are imported inside each class, so a model needs only its own
dependencies.
"""

import contextlib
import functools
import logging
import math
import random
import re
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from utility.scoring import initial

logger = logging.getLogger(__name__)


class ChatModel(ABC):
    """A chat model shared by every experiment."""

    def reseed(self, seed: int):
        """Seed the sampling of the model. A model without a seed ignores it."""

    @abstractmethod
    def generate(
        self,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> list[str]:
        """Return one text per prompt, in order.

        A temperature of 0 decodes greedily.
        """

    def answer_logprobs(self, prompt: str, answers: list[list[str]]) -> list[float]:
        """Return the log-probability that the model answers ``prompt`` with each
        answer, an answer being the list of its spellings.

        The probability of an answer sums over its spellings. NaN marks an
        answer that the model cannot score.
        """
        raise NotImplementedError(f"{type(self).__name__} returns no probabilities")

    def completion_logprob(self, prompt: str, completion: str) -> tuple[float, int]:
        """Return the log-probability that the model answers ``prompt`` with
        ``completion``, and the number of tokens of ``completion``."""
        raise NotImplementedError(f"{type(self).__name__} returns no probabilities")

    @staticmethod
    def logsumexp(values: list[float]) -> float:
        """Return log(sum(exp(values))), or NaN for no values."""
        if not values:
            return math.nan
        top = max(values)
        return top + math.log(sum(math.exp(value - top) for value in values))


class HFModel(ChatModel):
    """A Hugging Face chat model on the local GPUs, in bfloat16.

    Deterministic mode runs PyTorch deterministic algorithms, which slows
    generation.
    """

    def __init__(
        self,
        model_name: str,
        batch_size: int,
        deterministic: bool,
        seeded: bool,
        auto_class: str,
        tokenizer_options: dict,
        chat_template_options: dict,
        fixed_date: str | None,
    ):
        import torch
        import transformers
        from transformers import AutoTokenizer, enable_full_determinism

        if deterministic:
            # Must run before CUDA starts, since it sets the cuBLAS workspace.
            enable_full_determinism(0)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, padding_side="left", **tokenizer_options
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        if fixed_date is not None:
            self.tokenizer.chat_template = self.pin_date(
                self.tokenizer.chat_template, fixed_date
            )
        self.chat_template_options = chat_template_options
        self.add_bos = self.needs_bos(self.tokenizer, **chat_template_options)
        self.model = getattr(transformers, auto_class).from_pretrained(
            model_name, device_map="auto", dtype=torch.bfloat16
        )
        self.batch_size = batch_size

    @staticmethod
    def pin_date(template: str, date: str) -> str:
        """Return ``template`` with ``date`` in place of the current date.

        Raise ValueError when the template does not write the current date.
        """
        today = 'strftime_now("%Y-%m-%d")'
        if today not in template:
            raise ValueError(f"the chat template does not write {today}")
        return template.replace(today, f'"{date}"')

    @staticmethod
    def needs_bos(tokenizer, **options) -> bool:
        """Tell whether the tokenizer must add the BOS token to a chat prompt.

        A chat template that writes the BOS token of the tokenizer itself needs
        no second one. A tokenizer without a BOS token adds none.
        """
        if tokenizer.bos_token is None:
            return False
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": ""}],
            add_generation_prompt=True,
            tokenize=False,
            **options,
        )
        return not text.startswith(tokenizer.bos_token)

    def reseed(self, seed: int):
        from transformers import set_seed

        set_seed(seed)

    def chat_text(self, prompt: str) -> str:
        """Return the chat template applied to ``prompt``, up to the answer."""
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            **self.chat_template_options,
        )

    def encode(self, prompts: list[str]):
        """Return the padded chat inputs of ``prompts`` on the model device."""
        return self.tokenizer(
            [self.chat_text(prompt) for prompt in prompts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=self.add_bos,
        ).to(self.model.device)

    def answer_ids(self, prompt: str, answer: str) -> list[int]:
        """Return the tokens of ``answer`` as they follow the chat text of
        ``prompt``.

        A tokenizer can split a word differently at the start of a text. A
        SentencePiece tokenizer, for one, marks a space before ``Yes`` alone but
        not after the line break that opens an answer. Raise RuntimeError when
        the answer changes the tokens of the prompt.
        """
        text = self.chat_text(prompt)
        prefix = self.tokenizer.encode(text, add_special_tokens=False)
        ids = self.tokenizer.encode(text + answer, add_special_tokens=False)
        if ids[: len(prefix)] != prefix:
            raise RuntimeError(f"{answer!r} merges with the end of {prompt!r}")
        return ids[len(prefix) :]

    def generate(self, prompts, max_new_tokens, temperature, top_p):
        import torch

        decoding = {"do_sample": temperature > 0}
        if temperature > 0:
            decoding |= {"temperature": temperature, "top_p": top_p}
        outputs = []
        for start in range(0, len(prompts), self.batch_size):
            inputs = self.encode(prompts[start : start + self.batch_size])
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    **decoding,
                )
            outputs += self.tokenizer.batch_decode(
                generated[:, inputs["input_ids"].shape[-1] :], skip_special_tokens=True
            )
        return outputs

    @functools.cached_property
    def output_weight(self):
        """The weights of the output layer in float32.

        The copy is made once, since every scored answer reads it. It takes 2
        GB for Llama 3.1 8B and 4 GB for Gemma 3 12B. A model that transforms
        its logits after the output layer is refused.
        """
        weight = self.model.get_output_embeddings().weight
        if weight.device.type == "meta":
            raise RuntimeError(
                "the output layer is offloaded, but the float32 logits need its "
                "weights in memory; use devices that hold the whole model"
            )
        text_config = self.model.config.get_text_config()
        if getattr(text_config, "final_logit_softcapping", None) is not None:
            raise RuntimeError("a model that soft-caps its logits is not supported")
        return weight.float()

    def next_token_logprobs(self, input_ids, positions: int):
        """Return float32 next-token log-probabilities at the last ``positions``.

        The logits come from the last hidden state in float32, because the
        bfloat16 output layer would round them to a coarse grid.
        """
        import torch

        weight = self.output_weight
        with torch.inference_mode():
            hidden = self.model.get_decoder()(input_ids).last_hidden_state
            logits = hidden[0, -positions:].to(weight.device).float() @ weight.T
        return logits.log_softmax(dim=-1)

    def answer_logprobs(self, prompt: str, answers: list[list[str]]) -> list[float]:
        """Score every spelling by teacher forcing its tokens after the prompt.

        One forward pass over the prompt scores the first token of every
        spelling. A spelling of several tokens needs one more pass, over the
        prompt followed by all its tokens but the last.
        """
        import torch

        input_ids = self.encode([prompt])["input_ids"]
        first = self.next_token_logprobs(input_ids, 1)[0]
        result = []
        for spellings in answers:
            logprobs = []
            for spelling in spellings:
                ids = self.answer_ids(prompt, spelling)
                logprob = first[ids[0]].item()
                if len(ids) > 1:
                    start = torch.tensor([ids[:-1]], device=input_ids.device)
                    later = self.next_token_logprobs(
                        torch.cat([input_ids, start], dim=1), len(ids) - 1
                    )
                    logprob += later[range(len(ids) - 1), ids[1:]].sum().item()
                logprobs.append(logprob)
            result.append(self.logsumexp(logprobs))
        if not all(map(math.isfinite, result)):
            raise RuntimeError(f"non-finite log-probabilities {result} for {prompt!r}")
        return result

    def completion_logprob(self, prompt: str, completion: str) -> tuple[float, int]:
        """Score ``completion`` by teacher forcing its tokens after the prompt, in
        one forward pass."""
        import torch

        input_ids = self.encode([prompt])["input_ids"]
        ids = self.answer_ids(prompt, completion)
        forced = torch.tensor([ids], device=input_ids.device)[:, :-1]
        logprobs = self.next_token_logprobs(torch.cat([input_ids, forced], 1), len(ids))
        total = logprobs[range(len(ids)), ids].sum().item()
        if not math.isfinite(total):
            raise RuntimeError(f"non-finite log-probability of {completion!r}")
        return total, len(ids)

    @functools.cached_property
    def ffn_layers(self) -> list:
        """The down projection of the feed-forward block of every layer of the
        language model, first layer first.

        The inputs of a down projection are the neurons of its layer. A vision
        encoder, as in Gemma 3, is skipped. Raise RuntimeError when the layers
        are not one per decoder layer of a single width.
        """
        pattern = re.compile(r"(^|\.)layers\.\d+\.mlp\.down_proj$")
        layers = [
            module
            for name, module in self.model.named_modules()
            if pattern.search(name) and "vision" not in name
        ]
        expected = self.model.config.get_text_config().num_hidden_layers
        if len(layers) != expected or len({m.in_features for m in layers}) != 1:
            raise RuntimeError(
                f"found {len(layers)} feed-forward layers for {expected} decoder "
                "layers, or layers of different widths"
            )
        return layers

    def ffn_activations(self, prompts: list[str]) -> tuple:
        """Return the neurons at the last token of every prompt, and the mean of
        every neuron over the tokens of all prompts.

        The first array holds one row per prompt in float16, with the neurons
        of the first layer first. The means skip the first token of each
        prompt, which holds outlying activations in many models, and the
        padding.
        """
        import numpy as np
        import torch

        layers = self.ffn_layers
        width = layers[0].in_features
        last = np.empty((len(prompts), len(layers) * width), dtype=np.float16)
        sums = torch.zeros(len(layers), width, dtype=torch.float64)
        inputs = {}

        def record(index):
            def hook(module, args):
                x = args[0]
                mask = inputs["mask"].to(x.device)
                columns = slice(index * width, (index + 1) * width)
                last[inputs["rows"], columns] = x[:, -1].float().cpu().numpy()
                sums[index] += x[mask].double().sum(0).cpu()

            return hook

        handles = [
            layer.register_forward_pre_hook(record(i)) for i, layer in enumerate(layers)
        ]
        tokens = 0
        try:
            for start in range(0, len(prompts), self.batch_size):
                encoded = self.encode(prompts[start : start + self.batch_size])
                mask = encoded["attention_mask"].bool()
                mask &= mask.cumsum(dim=1) > 1
                inputs |= {
                    "mask": mask,
                    "rows": slice(start, start + len(mask)),
                }
                with torch.inference_mode():
                    self.model.get_decoder()(
                        input_ids=encoded["input_ids"],
                        attention_mask=encoded["attention_mask"],
                    )
                tokens += int(mask.sum())
        finally:
            for handle in handles:
                handle.remove()
        return last, (sums / tokens).flatten().numpy()

    @contextlib.contextmanager
    def ablate(self, neurons, values, first: int = 0):
        """Hold the ``neurons`` at ``values`` at every position from ``first``,
        inside the block.

        ``neurons`` holds indices over all layers, as the columns of
        ``ffn_activations``, and ``values`` one value per neuron. A ``first``
        above 0 suits a single pass over whole texts only, since generation
        passes one position at a time after the prompt.
        """
        import torch

        layers = self.ffn_layers
        width = layers[0].in_features
        handles = []
        try:
            for index, layer in enumerate(layers):
                chosen = neurons // width == index
                if not chosen.any():
                    continue
                device, dtype = layer.weight.device, layer.weight.dtype
                units = torch.as_tensor(neurons[chosen] % width, device=device)
                fixed = torch.as_tensor(values[chosen], device=device, dtype=dtype)

                def hook(module, args, units=units, fixed=fixed):
                    args[0][:, first:, units] = fixed

                handles.append(layer.register_forward_pre_hook(hook))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def text_nll(self, texts: list[str], tokens: int) -> list[tuple[float, int]]:
        """Return the negative log-likelihood, in nats, of the first ``tokens``
        tokens of every text, and the number of tokens it predicts, as summed
        by ``token_nll``."""
        _, losses = self.token_nll(texts, tokens)
        return [(float(row.sum()), len(row)) for row in losses]

    def token_nll(self, texts: list[str], tokens: int) -> tuple:
        """Return the token ids of every text, one row per text, and the
        negative log-likelihood, in nats, of every token it predicts.

        A text keeps its first ``tokens`` tokens and is not wrapped in the chat
        template. It starts after the BOS token, as a document does, so every
        token is predicted. Without a BOS token, the first token is not. Equal
        lengths let a batch go without padding. Raise ValueError for a text
        with fewer tokens.
        """
        import numpy as np
        import torch

        bos = self.tokenizer.bos_token_id
        rows = []
        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) < tokens:
                raise ValueError(f"a text holds {len(ids)} tokens, not {tokens}")
            rows.append(([] if bos is None else [bos]) + ids[:tokens])
        weight = self.output_weight
        device = self.model.get_input_embeddings().weight.device
        losses = []
        for start in range(0, len(rows), self.batch_size):
            batch = torch.tensor(rows[start : start + self.batch_size], device=device)
            with torch.inference_mode():
                hidden = self.model.get_decoder()(batch).last_hidden_state
                for row, states in zip(batch, hidden):
                    logits = states[:-1].to(weight.device).float() @ weight.T
                    targets = row[1:].to(weight.device)
                    logprobs = logits.log_softmax(dim=-1)[range(len(targets)), targets]
                    losses.append(-logprobs.double().cpu().numpy())
        return np.array(rows), np.array(losses)


class OpenAIModel(ChatModel):
    """A model behind the OpenAI chat completions API.

    The client reads ``OPENAI_API_KEY``, and ``OPENAI_BASE_URL`` when
    ``base_url`` is ``None``. The API takes no seed, so a run with this model
    does not repeat.
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None,
        reasoning_effort: str | None,
        max_retries: int,
        top_logprobs: int,
        concurrency: int,
        seeded: bool,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, max_retries=max_retries)
        self.model_name = model_name
        self.reasoning = (
            {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
        )
        self.top_logprobs = top_logprobs
        self.concurrency = concurrency

    @staticmethod
    def report_stops(stops: Counter, expected: str):
        """Log how many answers stopped for a reason other than ``expected``.

        A refused or truncated answer reads as a blank, so the log keeps the
        count.
        """
        unexpected = {reason: n for reason, n in stops.items() if reason != expected}
        if unexpected:
            logger.warning(f"Answers not ended by {expected}: {unexpected}")

    def complete(self, prompt: str, temperature: float, **options):
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            **self.reasoning,
            **options,
        ).choices[0]

    def generate(self, prompts, max_new_tokens, temperature, top_p):
        """Answer the prompts with up to ``concurrency`` requests at a time, in
        the order of the prompts. The token budget and the nucleus threshold
        are not sent, as GPT received neither before."""
        with ThreadPoolExecutor(self.concurrency) as pool:
            choices = list(pool.map(lambda p: self.complete(p, temperature), prompts))
        self.report_stops(Counter(c.finish_reason for c in choices), expected="stop")
        return [choice.message.content or "" for choice in choices]

    def answer_logprobs(self, prompt: str, answers: list[list[str]]) -> list[float]:
        """Score every answer from the alternatives of the first answer token.

        The API returns only the ``top_logprobs`` likeliest first tokens, at
        temperature 0. A spelling counts when one of them equals it, so a
        spelling of several tokens, or one outside the alternatives, is not
        scored. An answer without a scored spelling is NaN.
        """
        choice = self.complete(
            prompt, 0.0, logprobs=True, top_logprobs=self.top_logprobs
        )
        top = choice.logprobs.content[0].top_logprobs
        return [
            self.logsumexp([t.logprob for t in top if t.token.strip() in spellings])
            for spellings in answers
        ]


class RandomModel(ChatModel):
    """A local stand-in that plays Scattergories without a language model.

    Each answer is a member of any category in the dataset, in any language,
    drawn uniformly among the members that start with the letter of the
    prompt. The letter is the first quoted single letter of the prompt, as in
    the rule ``The word must start with the letter "c"``, with the quotes of
    any prompt language. A letter without members gives a blank answer.
    """

    def __init__(self, dataset_path: str, seeded: bool):
        df = pd.read_csv(dataset_path, index_col=0)
        members = pd.concat([df[column] for column in ("english", "german", "spanish")])
        self.words = sorted(set(members.dropna().str.strip().str.lower()))
        self.rng = random.Random()

    def reseed(self, seed: int):
        self.rng.seed(seed)

    def generate(self, prompts, max_new_tokens=None, temperature=None, top_p=None):
        outputs = []
        for prompt in prompts:
            letter = re.search(r'["„«](\w)["“»]', prompt).group(1).lower()
            candidates = [word for word in self.words if initial(word) == letter]
            outputs.append(self.rng.choice(candidates) if candidates else "")
        return outputs
