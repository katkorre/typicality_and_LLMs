from typing import Literal

from cinnamon.configuration import Configuration, Param

#: The namespace of every registered configuration.
NAMESPACE = "typicality"

Language = Literal["english", "german", "spanish"]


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

    backend: str = Param(description="One of components.models.BACKENDS.")
    model_tag: str = Param(description="Names the results of the model.")
    model_name: str = Param(description="Model identifier passed to the backend.")
    do_sample: bool = Param(
        True,
        description="Sample the answers of a Hugging Face model. "
        "False decodes greedily.",
    )
    temperature: float | None = Param(
        None,
        ge=0,
        description="Sampling temperature. None keeps the default of a Hugging "
        "Face model and sends no temperature to an API model.",
    )
    top_p: float | None = Param(
        None,
        gt=0,
        le=1,
        description="Nucleus sampling threshold of a Hugging Face model. "
        "None keeps the default of the model.",
    )
    max_new_tokens: int = Param(10, ge=1, description="Token budget of each answer.")
    batch_size: int = Param(
        1,
        ge=1,
        description="Prompts generated together by a Hugging Face model.",
    )
    deterministic: bool = Param(
        True,
        description="Run a Hugging Face model with PyTorch deterministic "
        "algorithms, so a rerun on the same hardware and software repeats "
        "every answer.",
    )
    base_url: str | None = Param(
        None,
        description="A custom OpenAI-compatible endpoint. "
        "None reads OPENAI_BASE_URL, or falls back to the OpenAI API.",
    )
    reasoning_effort: str | None = Param(
        None,
        description="Reasoning effort of an OpenAI model. None sends no effort.",
    )
