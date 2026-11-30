from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, ExperimentConfig

PAIRWISE = "components.pairwise.Pairwise"


class PairwiseConfig(ExperimentConfig):
    results_dir: str = Param(
        "../results/pairwise",
        description="A model and language write into "
        "results_dir/<model tag>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and ask again.",
    )
    do_sample: bool = Param(False)
    batch_size: int = Param(32, ge=1)


@register_class(
    name="pairwise", namespace=NAMESPACE, tags={"llama"}, component=PAIRWISE
)
class LlamaPairwiseConfig(PairwiseConfig):
    backend: str = Param("hf")
    model_tag: str = Param("llama")
    model_name: str = Param("meta-llama/Llama-3.1-8B-Instruct")


@register_class(
    name="pairwise", namespace=NAMESPACE, tags={"gemma"}, component=PAIRWISE
)
class GemmaPairwiseConfig(PairwiseConfig):
    backend: str = Param("hf")
    model_tag: str = Param("gemma")
    model_name: str = Param("google/gemma-3-12b-it")


@register_class(name="pairwise", namespace=NAMESPACE, tags={"gpt"}, component=PAIRWISE)
class GPTPairwiseConfig(PairwiseConfig):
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
