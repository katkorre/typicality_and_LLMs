from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, ExperimentConfig

LOGPROB = "components.logprob.Logprob"


class LogprobConfig(ExperimentConfig):
    results_dir: str = Param(
        "../results/logprob",
        description="A model and language write into "
        "results_dir/<model tag>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and score again.",
    )
    top_logprobs: int = Param(
        20,
        ge=1,
        le=20,
        description="Alternatives of the first answer token that an OpenAI model "
        "returns. 20 is the largest number the API allows.",
    )


@register_class(name="logprob", namespace=NAMESPACE, tags={"llama"}, component=LOGPROB)
class LlamaLogprobConfig(LogprobConfig):
    backend: str = Param("hf")
    model_tag: str = Param("llama")
    model_name: str = Param("meta-llama/Llama-3.1-8B-Instruct")


@register_class(name="logprob", namespace=NAMESPACE, tags={"gemma"}, component=LOGPROB)
class GemmaLogprobConfig(LogprobConfig):
    backend: str = Param("hf")
    model_tag: str = Param("gemma")
    model_name: str = Param("google/gemma-3-12b-it")


@register_class(name="logprob", namespace=NAMESPACE, tags={"gpt"}, component=LOGPROB)
class GPTLogprobConfig(LogprobConfig):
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
