from typing import Literal

from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE
from configurations.rating import RatingConfig

CATEGORY_CHECK = "components.category_check.CategoryCheck"


@register_class(name="category_check", namespace=NAMESPACE, component=CATEGORY_CHECK)
class CategoryCheckConfig(RatingConfig):
    results_dir: str = Param(
        "../results/category_check",
        description="A setting, model and language write into "
        "results_dir/<setting>/<model>/<language>.",
    )
    language: Literal["german", "spanish"] = Param(
        "german",
        variants=["spanish"],
        description="Language of the prompts. English names its categories in "
        "English either way, so it has nothing to check.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the setting, model and language, and "
        "check again.",
    )
