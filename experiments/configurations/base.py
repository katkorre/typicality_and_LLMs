from typing import Literal

from cinnamon.configuration import Configuration, Param
from cinnamon.registry import Namespace, RegistrationKey

#: The namespace of every registered configuration.
NAMESPACE = Namespace("typicality")

#: The key of every model, registered in configurations.models. An experiment
#: selects one through its model field.
LLAMA = NAMESPACE.key("model", "llama")
GEMMA = NAMESPACE.key("model", "gemma")
QWEN = NAMESPACE.key("model", "qwen")
MINISTRAL = NAMESPACE.key("model", "ministral")
EUROLLM = NAMESPACE.key("model", "eurollm")
SALAMANDRA = NAMESPACE.key("model", "salamandra")
GPT = NAMESPACE.key("model", "gpt")
RANDOM = NAMESPACE.key("model", "random")

#: The open models, which run on local GPUs. Llama is the default of every
#: experiment, so the variants of the model field list the others.
OPEN_MODELS = [LLAMA, GEMMA, QWEN, MINISTRAL, EUROLLM, SALAMANDRA]

#: The key of every experiment, registered in the module named after it. The
#: evaluation registers one key per experiment, tagged with the experiment, and
#: one each for the mixed models, the per-category correlations and the language
#: of the prompts across the experiments. The neuron analysis is not
#: one of the four experiments, but it registers its keys the same way.
RATING = NAMESPACE.key("rating")
PAIRWISE = NAMESPACE.key("pairwise")
FILL_GAP = NAMESPACE.key("fill_gap")
SCATTERGORIES = NAMESPACE.key("scattergories")
NEURONS = NAMESPACE.key("neurons")
NEURON_PERPLEXITY = NAMESPACE.key("neuron_perplexity")
RATING_EVALUATION = NAMESPACE.key("evaluation", "rating")
PAIRWISE_EVALUATION = NAMESPACE.key("evaluation", "pairwise")
FILL_GAP_EVALUATION = NAMESPACE.key("evaluation", "fill_gap")
SCATTERGORIES_EVALUATION = NAMESPACE.key("evaluation", "scattergories")
PROMPT_LANGUAGE_EVALUATION = NAMESPACE.key("evaluation", "prompt_language")
MIXED_EFFECTS_EVALUATION = NAMESPACE.key("evaluation", "mixed_effects")
CATEGORY_EVALUATION = NAMESPACE.key("evaluation", "per_category")
NEURONS_EVALUATION = NAMESPACE.key("evaluation", "neurons")

Language = Literal["english", "german", "spanish"]
PromptLanguage = Literal["native", "english"]


class ExperimentConfig(Configuration):
    """Dataset, language and model of every experiment.

    Paths are relative to the experiments directory, where run.py runs.
    """

    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="CSV file with the category members and their human typicality.",
    )
    results_dir: str = Param(description="Directory of the experiment results.")
    language: Language = Param(
        "english",
        variants=["german", "spanish"],
        description="Language of the prompts and of the category members.",
    )
    limit: int | None = Param(
        None,
        ge=1,
        description="Use only the first limit categories, for a sanity check. "
        "None uses every category.",
    )
    model: RegistrationKey = Param(
        LLAMA,
        variants=[*OPEN_MODELS[1:], GPT],
        description="The model, built only when the experiment has work left.",
    )


class GenerationConfig(ExperimentConfig):
    """Decoding of the experiments whose model generates answers."""

    temperature: float = Param(
        0.0,
        ge=0,
        description="Sampling temperature. 0 decodes a Hugging Face model "
        "greedily and sends temperature 0 to GPT.",
    )
    top_p: float = Param(
        0.9,
        gt=0,
        le=1,
        description="Nucleus sampling threshold of a Hugging Face model when it "
        "samples. GPT receives no threshold.",
    )
    max_new_tokens: int = Param(10, ge=1, description="Token budget of each answer.")


class PromptLanguageConfig(GenerationConfig):
    """Language of the instructions, apart from the language of the members."""

    prompt_language: PromptLanguage = Param(
        "native",
        variants=["english"],
        description="Language of the prompt and of the category name. native uses "
        "the language of the category members. english keeps the German or Spanish "
        "members in an English prompt with an English category name, and writes "
        "under an english_prompt directory of results_dir.",
    )

    @classmethod
    def default(cls) -> "PromptLanguageConfig":
        config = super().default()
        config.add_condition(
            name="english_prompt_only_with_other_members",
            condition=lambda config: (
                config.language != "english" or config.prompt_language == "native"
            ),
            description="An English prompt with English members is the native one",
        )
        return config
