from cinnamon.configuration import Param
from cinnamon.registry import register_class

from configurations.base import NAMESPACE, ExperimentConfig

LOGPROB = "components.logprob.Logprob"


@register_class(name="logprob", namespace=NAMESPACE, component=LOGPROB)
class LogprobConfig(ExperimentConfig):
    results_dir: str = Param(
        "../results/logprob",
        description="A model and language write into results_dir/<model>/<language>.",
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and language, and score again.",
    )
    columns: list[str] = Param(
        ["p_yes", "p_no", "logp_yes", "logp_no"],
        description="Columns of results.csv for the probability of yes and of no, "
        "then their log-probabilities.",
    )
