from typing import Literal

from cinnamon.configuration import Param
from cinnamon.registry import RegistrationKey, register_class

from configurations.base import FILL_GAP, LLAMA, OPEN_MODELS, ExperimentConfig


@register_class(key=FILL_GAP, component="components.fill_gap.FillGap")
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
