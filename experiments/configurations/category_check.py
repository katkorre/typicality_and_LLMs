from typing import Literal

from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, GenerationConfig

CATEGORY_CHECK = "components.category_check.CategoryCheck"


@register_class(name="category_check", namespace=NAMESPACE, component=CATEGORY_CHECK)
class CategoryCheckConfig(GenerationConfig):
    results_dir: str = Param(
        "../results/category_check",
        description="A model and language write into results_dir/<model>/<language>.",
    )
    language: Literal["german", "spanish"] = Param(
        "german",
        variants=["spanish"],
        description="Language of the prompts. English names its categories in "
        "English either way, so it has nothing to check.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and check again.",
    )
    choices: str = Param(
        "1234567",
        description="The answers that parse as a rating, one character each.",
    )
    columns: list[str] = Param(
        [
            "rating_translated",
            "response_translated",
            "rating_english",
            "response_english",
            "logp_yes_translated",
            "logp_no_translated",
            "logp_yes_english",
            "logp_no_english",
        ],
        description="Columns of results.csv: the rating and raw answer with each "
        "name, then the yes and no log-probabilities with each name.",
    )
