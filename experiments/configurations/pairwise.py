from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import PAIRWISE, PromptLanguageConfig


@register_class(key=PAIRWISE, component="components.pairwise.Pairwise")
class PairwiseConfig(PromptLanguageConfig):
    results_dir: str = Param(
        "../results/pairwise",
        description="A model and language write into results_dir/<model>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and ask again.",
    )
    seed: int = Param(
        42,
        description="Seed of the order of every pair. With the dataset rows of "
        "its two members, it draws which member is option A.",
    )
    batch_size: int = Param(
        64,
        ge=1,
        description="Pairs written to results.csv at a time. The model splits "
        "them further into its own batches.",
    )
