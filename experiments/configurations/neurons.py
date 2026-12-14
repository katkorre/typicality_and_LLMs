from cinnamon.configuration import Configuration, Param
from cinnamon.registry import RegistrationKey, register_class

from configurations.base import NEURON_PERPLEXITY, NEURONS, OPEN_MODELS, Language


@register_class(key=NEURONS, component="components.neurons.Neurons")
class NeuronsConfig(Configuration):
    dataset_path: str = Param(
        "../data/typicalities_dataset.csv",
        description="CSV file with the category members and their human typicality.",
    )
    results_dir: str = Param(
        "../results/neurons",
        description="A model writes into results_dir/<model>.",
    )
    limit: int | None = Param(
        None,
        ge=1,
        description="Use only the first limit categories and the first limit "
        "articles, for a sanity check. None uses all of them.",
    )
    model: RegistrationKey = Param(
        OPEN_MODELS[0],
        variants=OPEN_MODELS[1:],
        description="The model, built only when the analysis has work left. The "
        "analysis reads the neurons of an open model.",
    )
    languages: list[Language] = Param(
        ["english", "german", "spanish"],
        description="The languages whose neurons are selected, and in which every "
        "set of neurons is ablated.",
    )
    seeds: list[int] = Param(
        [42, 2026, 1337],
        description="One split of the categories into a selection half and a "
        "held-out half per seed.",
    )
    top_share: float = Param(
        0.01,
        gt=0,
        lt=1,
        description="Share of all neurons that the selection keeps, those of the "
        "largest absolute correlation with the human norms.",
    )
    random_sets: int = Param(
        5,
        ge=1,
        description="Random sets of neurons per selected set, each with as many "
        "neurons per layer, ablated as controls.",
    )
    matched_sets: int = Param(
        5,
        ge=0,
        description="Matched sets of neurons per selected set, random sets drawn "
        "only from the neurons whose means are no larger than the largest "
        "selected neuron of their layer, ablated as controls.",
    )
    wikipedia_dir: str = Param(
        "../data/wikipedia",
        description="Directory of the Wikipedia articles of utility.wikipedia, "
        "whose perplexity measures the harm of an ablation to the model.",
    )
    perplexity_tokens: int = Param(
        512,
        ge=2,
        description="Tokens of every article that the perplexity scores, its first.",
    )
    max_new_tokens: int = Param(
        10, ge=1, description="Token budget of each rating, decoded greedily."
    )
    overwrite: bool = Param(
        False,
        description="Discard the results of the model and compute every file again.",
    )


@register_class(key=NEURON_PERPLEXITY, component="components.neurons.PerplexityCheck")
class PerplexityCheckConfig(Configuration):
    results_dir: str = Param(
        "../results/neurons",
        description="The results of the neuron analysis. The check writes into "
        "results_dir/<model>/perplexity_check.",
    )
    model: RegistrationKey = Param(
        OPEN_MODELS[0],
        variants=OPEN_MODELS[1:],
        description="The model, built only when the check has work left.",
    )
    languages: list[Language] = Param(
        ["english", "german", "spanish"],
        description="The languages whose selected sets are ablated, and whose "
        "articles are scored.",
    )
    seeds: list[int] = Param(
        [42], description="The seeds of the neuron analysis whose sets are ablated."
    )
    wikipedia_dir: str = Param(
        "../data/wikipedia",
        description="Directory of the Wikipedia articles of utility.wikipedia.",
    )
    perplexity_tokens: int = Param(
        512,
        ge=2,
        description="Tokens of every article that the check scores, its first, as "
        "in the neuron analysis.",
    )
