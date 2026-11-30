from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, ExperimentConfig

RATING = "components.rating.Rating"


class RatingConfig(ExperimentConfig):
    results_dir: str = Param(
        "../results/rating",
        description="A model and language write into "
        "results_dir/<model tag>/<language>.",
    )
    seed: int = Param(
        0,
        description="Each member samples with seed plus its dataset row. "
        "API models take no seed.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and rate again.",
    )


@register_class(name="rating", namespace=NAMESPACE, tags={"llama"}, component=RATING)
class LlamaRatingConfig(RatingConfig):
    backend: str = Param("hf")
    model_tag: str = Param("llama")
    model_name: str = Param("meta-llama/Llama-3.1-8B-Instruct")


@register_class(name="rating", namespace=NAMESPACE, tags={"gemma"}, component=RATING)
class GemmaRatingConfig(RatingConfig):
    backend: str = Param("hf")
    model_tag: str = Param("gemma")
    model_name: str = Param("google/gemma-3-12b-it")


@register_class(name="rating", namespace=NAMESPACE, tags={"gpt"}, component=RATING)
class GPTRatingConfig(RatingConfig):
    backend: str = Param("openai")
    model_tag: str = Param("gpt")
    model_name: str = Param("gpt-5.4")
    temperature: float | None = Param(0.0, ge=0)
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
