from cinnamon.configuration import Configuration, Param
from cinnamon.registry import RegistrationKey, register_class, register_method

from configurations.base import (
    CATEGORY_EVALUATION,
    FILL_GAP_EVALUATION,
    MIXED_EFFECTS_EVALUATION,
    NEURONS_EVALUATION,
    PAIRWISE_EVALUATION,
    PROMPT_LANGUAGE_EVALUATION,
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
        key=FILL_GAP_EVALUATION, component="components.evaluation.FillGapEvaluation"
    )
    def fill_gap(cls) -> "CorrelationConfig":
        return cls.default()


@register_class(
    key=RATING_EVALUATION, component="components.evaluation.RatingEvaluation"
)
class ParsedCorrelationConfig(CorrelationConfig):
    first_line_models: list[str] = Param(
        ["llama", "eurollm"],
        description="Models whose answers also count when only their first line "
        "parses, since these models follow a valid answer with an explanation. "
        "The answers of the other models count only when they parse whole.",
    )
    answer_frames: dict[str, list[str]] = Param(
        {"eurollm": [r"\**Respuesta:\**\s*(\S+)"]},
        description="Regular expressions, per model, that match the start of the "
        "first line of an answer, with the value in their first group. EuroLLM "
        "often answers in Spanish '**Respuesta: 5**' or '**Respuesta:** 0.8'.",
    )


@register_class(
    key=PAIRWISE_EVALUATION, component="components.evaluation.PairwiseEvaluation"
)
class PairwiseEvaluationConfig(ParsedCorrelationConfig):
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
    answer_frames: dict[str, list[str]] = Param(
        {
            "salamandra": [
                r"La respuesta correcta es (\S+)",
                r"Answer: (\S+)",
                r"(\S+) = ",
            ]
        },
        description="Regular expressions, per model, that match the start of the "
        "first line of an answer, with the choice in their first group. "
        "Salamandra answers in Spanish 'La respuesta correcta es \"B\".', in "
        "German 'B = <member>', and in English sometimes 'Answer: B'.",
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


@register_class(
    key=PROMPT_LANGUAGE_EVALUATION,
    component="components.evaluation.PromptLanguageEvaluation",
)
class PromptLanguageEvaluationConfig(EvaluationConfig):
    evaluations: dict[str, RegistrationKey] = Param(
        {"rating": RATING_EVALUATION, "pairwise": PAIRWISE_EVALUATION},
        description="The evaluation of each experiment that also asks its German "
        "and Spanish members in English prompts.",
    )


class SelectedScoresConfig(EvaluationConfig):
    evaluations: dict[str, RegistrationKey] = Param(
        {
            "rating": RATING_EVALUATION,
            "pairwise": PAIRWISE_EVALUATION,
            "fill_gap": FILL_GAP_EVALUATION,
        },
        description="The evaluation of each experiment, which supplies the "
        "scores of its members.",
    )
    scores: dict[str, list[str]] = Param(
        {
            "rating": ["likert_7", "rating"],
            "pairwise": ["pairwise", "bradley_terry_position"],
            "fill_gap": ["generic", "logprob"],
        },
        description="The setting and the score of each experiment that the "
        "evaluation compares with the norms, as named in its evaluation.csv.",
    )


@register_class(
    key=MIXED_EFFECTS_EVALUATION,
    component="components.evaluation.MixedEffectsEvaluation",
)
class MixedEffectsConfig(SelectedScoresConfig):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="CSV file with the category members and their human typicality.",
    )


@register_class(
    key=CATEGORY_EVALUATION,
    component="components.evaluation.CategoryEvaluation",
)
class CategoryEvaluationConfig(SelectedScoresConfig):
    min_members: int = Param(
        5,
        ge=3,
        description="Fewest members with a score and a norm for a category to "
        "have a correlation.",
    )


@register_class(
    key=NEURONS_EVALUATION, component="components.evaluation.NeuronEvaluation"
)
class NeuronEvaluationConfig(EvaluationConfig):
    first_line_models: list[str] = Param(
        ["llama", "eurollm"],
        description="Models whose ratings also count when only the first line of "
        "the answer parses, as in the evaluation of the rating experiment.",
    )
    answer_frames: dict[str, list[str]] = Param(
        {"eurollm": [r"\**Respuesta:\**\s*(\S+)"]},
        description="Regular expressions, per model, that match the start of the "
        "first line of a rating, as in the evaluation of the rating experiment.",
    )
