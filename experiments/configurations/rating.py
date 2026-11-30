from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, GenerationConfig

RATING = "components.rating.Rating"


@register_class(name="rating", namespace=NAMESPACE, component=RATING)
class RatingConfig(GenerationConfig):
    results_dir: str = Param(
        "../results/rating",
        description="A model and language write into results_dir/<model>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and rate again.",
    )
    choices: str = Param(
        "1234567",
        description="The answers that parse as a rating, one character each.",
    )
