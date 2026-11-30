from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, GenerationConfig

PAIRWISE = "components.pairwise.Pairwise"


@register_class(name="pairwise", namespace=NAMESPACE, component=PAIRWISE)
class PairwiseConfig(GenerationConfig):
    results_dir: str = Param(
        "../results/pairwise",
        description="A model and language write into results_dir/<model>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and ask again.",
    )
    choices: str = Param(
        "AB",
        description="The answers that name the first and the second member.",
    )
    columns: list[str] = Param(
        ["row_a", "row_b", "category", "item_a", "item_b", "winner", "response"],
        description="Columns of results.csv. The first two identify a pair.",
    )
    batch_size: int = Param(
        64,
        ge=1,
        description="Pairs written to results.csv at a time. The model splits "
        "them further into its own batches.",
    )
