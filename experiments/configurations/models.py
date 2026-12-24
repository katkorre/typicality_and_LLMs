from typing import Literal

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import register_class

from configurations.base import (
    EUROLLM,
    GEMMA,
    GPT,
    LLAMA,
    MINISTRAL,
    QWEN,
    RANDOM,
    SALAMANDRA,
)

AutoClass = Literal["AutoModelForCausalLM", "AutoModelForImageTextToText"]


class ModelConfig(Configuration):
    seeded: bool = Param(
        True,
        description="Whether the model takes a seed. A model without one plays "
        "only the first seed of a Scattergories configuration, since its other "
        "seeds would not repeat and would multiply the cost.",
    )


class HFModelConfig(ModelConfig):
    model_name: str = Param(description="Hugging Face model identifier.")
    batch_size: int = Param(
        32, ge=1, description="Prompts generated together by the model."
    )
    deterministic: bool = Param(
        True,
        description="Run PyTorch deterministic algorithms, so a rerun on the same "
        "hardware, software and seed repeats every answer. It changes no "
        "sampling distribution, but it slows generation.",
    )
    auto_class: AutoClass = Param(
        "AutoModelForCausalLM",
        description="The transformers class that loads the model. A model whose "
        "checkpoint also holds a vision encoder may need the image-text class to "
        "match the names of its weights. Only text reaches the model either way.",
    )
    tokenizer_options: dict = Param(
        {}, description="Keyword arguments of AutoTokenizer.from_pretrained."
    )
    chat_template_options: dict = Param(
        {},
        description="Variables of the chat template, passed to "
        "apply_chat_template, such as the switch of a thinking mode.",
    )
    fixed_date: str | None = Param(
        None,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="A date, as YYYY-MM-DD, that replaces the current date in a "
        "chat template that writes it, so the prompt does not change from one "
        "day to the next. None leaves the template as it is.",
    )


@register_class(key=LLAMA, component="components.models.HFModel")
class LlamaConfig(HFModelConfig):
    model_name: str = Param("meta-llama/Llama-3.1-8B-Instruct")


@register_class(key=GEMMA, component="components.models.HFModel")
class GemmaConfig(HFModelConfig):
    model_name: str = Param("google/gemma-3-12b-it")


@register_class(key=QWEN, component="components.models.HFModel")
class QwenConfig(HFModelConfig):
    model_name: str = Param("Qwen/Qwen3.5-9B")
    auto_class: AutoClass = Param("AutoModelForImageTextToText")
    chat_template_options: dict = Param(
        {"enable_thinking": False},
        description="The template thinks by default, which would spend the token "
        "budget of an answer before the answer.",
    )


@register_class(key=MINISTRAL, component="components.models.HFModel")
class MinistralConfig(HFModelConfig):
    model_name: str = Param(
        "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        description="The bfloat16 release. The main repository holds FP8 weights.",
    )
    auto_class: AutoClass = Param("AutoModelForImageTextToText")
    tokenizer_options: dict = Param(
        {"fix_mistral_regex": True},
        description="The released tokenizer splits words with a wrong pattern "
        "unless this flag corrects it.",
    )
    fixed_date: str | None = Param(
        "2025-12-01",
        description="The default system prompt of the template states the current "
        "date. The date is pinned to the release month of the model, 2512.",
    )


@register_class(key=EUROLLM, component="components.models.HFModel")
class EuroLLMConfig(HFModelConfig):
    model_name: str = Param("utter-project/EuroLLM-9B-Instruct-2512")


@register_class(key=SALAMANDRA, component="components.models.HFModel")
class SalamandraConfig(HFModelConfig):
    model_name: str = Param("BSC-LT/salamandra-7b-instruct")


@register_class(key=GPT, component="components.models.OpenAIModel")
class GPTConfig(ModelConfig):
    model_name: str = Param("gpt-5.4", description="OpenAI model identifier.")
    seeded: bool = Param(False)
    base_url: str | None = Param(
        None,
        description="A custom OpenAI-compatible endpoint. "
        "None reads OPENAI_BASE_URL, or falls back to the OpenAI API.",
    )
    reasoning_effort: str | None = Param(
        "none",
        description="GPT-5.4 is reported to accept a temperature only without "
        "reasoning, so the effort is pinned to none, its documented default.",
    )
    max_retries: int = Param(
        8,
        ge=0,
        description="Retries of a failed request. A run sends thousands of "
        "requests, so a transient API error must not end it.",
    )
    top_logprobs: int = Param(
        5,
        ge=1,
        le=5,
        description="Alternatives of the first answer token that the API returns "
        "for log-probabilities. The API documents a limit of 20, but refuses more "
        "than 5 for GPT-5.4.",
    )
    concurrency: int = Param(
        16,
        ge=1,
        description="Requests sent at a time. The answers keep the order of the "
        "prompts, and a request over the rate limit is retried.",
    )


@register_class(key=RANDOM, component="components.models.RandomModel")
class RandomConfig(ModelConfig):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="Dataset whose members the random model answers with.",
    )
