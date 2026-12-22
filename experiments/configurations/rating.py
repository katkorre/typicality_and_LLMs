from typing import Literal

from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import RATING, PromptLanguageConfig

Setting = Literal["likert_7", "continuous", "likert_5", "yes_no"]


@register_class(key=RATING, component="components.rating.Rating")
class RatingConfig(PromptLanguageConfig):
    results_dir: str = Param(
        "../results/rating",
        description="A setting, model and language write into "
        "results_dir/<setting>/<model>/<language>.",
    )
    setting: Setting = Param(
        "likert_7",
        variants=["continuous", "likert_5", "yes_no"],
        description="The question of the prompt and the form of its answer: an "
        "integer from 1 to 7, a number between 0 and 1, an integer from 1 to 5, "
        "or the probabilities of yes and no to whether the member is "
        "prototypical. The yes_no setting does not generate, so it ignores the "
        "decoding.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the setting, model and language, and "
        "rate again.",
    )
