from typing import Literal

from cinnamon.configuration import Param
from cinnamon.registry import RegistrationKey, register_class

from configurations.base import LLAMA, NAMESPACE, OPEN_MODELS, ExperimentConfig

FILL_GAP = "components.fill_gap.FillGap"


@register_class(name="fill_gap", namespace=NAMESPACE, component=FILL_GAP)
class FillGapConfig(ExperimentConfig):
    results_dir: str = Param(
        "../results/fill_gap",
        description="A template, model and language write into "
        "results_dir/<template>/<model>/<language>.",
    )
    model: RegistrationKey = Param(
        LLAMA,
        variants=OPEN_MODELS[1:],
        description="The model, built only when the experiment has work left. "
        "GPT is excluded, since its API scores only the first token of an answer.",
    )
    template: Literal["generic", "indefinite_prod"] = Param(
        "generic",
        variants=["indefinite_prod"],
        description="The sentence with a gap: a statement that one example of "
        "the category is the gap, or a request to name an example of it.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the template, model and language, and "
        "score again.",
    )
    columns: list[str] = Param(
        ["logprob", "tokens", "mean_logprob"],
        description="Columns of results.csv for the total log-probability of the "
        "member, its number of tokens and their ratio. The evaluation reads the "
        "first and the last by these names.",
    )
