from typing import Literal

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE

ANALYSIS = "components.analysis.Analysis"


@register_class(name="analysis", namespace=NAMESPACE, component=ANALYSIS)
class AnalysisConfig(Configuration):
    results_dir: str = Param(
        "../results/scattergories",
        description="Directory that holds the Scattergories games.",
    )
    points: Literal["game", "valid"] = Param(
        "game",
        variants=["valid"],
        description="Points to report: those of the game, or the valid points of "
        "the answers that are members of their own category.",
    )
    columns: dict[str, str] = Param(
        {"game": "total", "valid": "total_valid"},
        description="The column of scores.csv that holds each kind of points.",
    )
