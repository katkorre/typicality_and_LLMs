from cinnamon.configuration import Configuration, Param
from cinnamon.registry import register_class, register_method

from configurations.base import (
    FILL_GAP_EVALUATION,
    PAIRWISE_EVALUATION,
    RATING_EVALUATION,
    SCATTERGORIES_EVALUATION,
)


class EvaluationConfig(Configuration):
    results_dir: str = Param(
        "../results",
        description="Directory that holds one directory of results per experiment.",
    )


class CorrelationConfig(EvaluationConfig):
    quartiles: list[str] = Param(
        ["low", "mid_low", "mid_high", "high"],
        description="Names of the four quartiles of human typicality, lowest first.",
    )

    @classmethod
    @register_method(
        key=RATING_EVALUATION, component="components.evaluation.RatingEvaluation"
    )
    def rating(cls) -> "CorrelationConfig":
        return cls.default()

    @classmethod
    @register_method(
        key=FILL_GAP_EVALUATION, component="components.evaluation.FillGapEvaluation"
    )
    def fill_gap(cls) -> "CorrelationConfig":
        return cls.default()


@register_class(
    key=PAIRWISE_EVALUATION, component="components.evaluation.PairwiseEvaluation"
)
class PairwiseEvaluationConfig(CorrelationConfig):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="CSV file with the category members and their human typicality.",
    )
    prior: float = Param(
        1.0,
        gt=0,
        description="Games that every member wins and loses against a virtual "
        "member of strength 1, so that a member that wins or loses every pair "
        "keeps a finite strength.",
    )


@register_class(
    key=SCATTERGORIES_EVALUATION,
    component="components.evaluation.ScattergoriesEvaluation",
)
class ScattergoriesEvaluationConfig(EvaluationConfig):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="CSV file with the category members and their human typicality.",
    )
