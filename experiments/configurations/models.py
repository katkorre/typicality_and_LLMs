from cinnamon.configuration import Configuration, Param
from cinnamon.registry import register_class

from configurations.base import GEMMA, GPT, LLAMA, RANDOM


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


@register_class(key=LLAMA, component="components.models.HFModel")
class LlamaConfig(HFModelConfig):
    model_name: str = Param("meta-llama/Llama-3.1-8B-Instruct")


@register_class(key=GEMMA, component="components.models.HFModel")
class GemmaConfig(HFModelConfig):
    model_name: str = Param("google/gemma-3-12b-it")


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
        20,
        ge=1,
        le=20,
        description="Alternatives of the first answer token that the API returns "
        "for log-probabilities. 20 is the largest number it allows.",
    )


@register_class(key=RANDOM, component="components.models.RandomModel")
class RandomConfig(ModelConfig):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="Dataset whose members the random model answers with.",
    )
