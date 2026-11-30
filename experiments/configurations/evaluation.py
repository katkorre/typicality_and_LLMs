from typing import Literal

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE

EVALUATION = "components.evaluation.Evaluation"


@register_class(name="evaluation", namespace=NAMESPACE, component=EVALUATION)
class EvaluationConfig(Configuration):
    results_dir: str = Param(
        "../results",
        description="Directory that holds one directory of results per experiment.",
    )
    experiment: Literal["rating", "fill_gap"] = Param(
        "rating",
        variants=["fill_gap"],
        description="Experiment whose results are compared with the human norms, "
        "for each of its settings or templates.",
    )
    quartiles: list[str] = Param(
        ["low", "mid_low", "mid_high", "high"],
        description="Names of the four quartiles of human typicality, lowest first.",
    )
