"""Run the configurations of one experiment that match every given filter.

    python run.py rating                                # every setting and model
    python run.py rating --model gpt --language german --setting likert_5
    python run.py rating --setting yes_no --model gemma --sanity-check
    python run.py pairwise --model llama --language spanish --overwrite
    python run.py pairwise --prompt-language english    # the prompt ablation
    python run.py fill_gap --model llama --template generic
    python run.py scattergories --model llama --rounds with_history \\
        --use-strategies true
    python run.py scattergories --model gemma --rounds with_history_sampling \\
        --num-rounds 52 --seeds 42
    python run.py scattergories --model llama --list    # list the matches
    python run.py neurons --model gemma                 # the neuron analysis
    python run.py neuron_perplexity --model gemma       # where perplexity moves
    python run.py evaluation                            # every experiment

The experiments are rating (1), pairwise (2), fill_gap (3) and scattergories
(4), and neurons runs the neuron analysis of an open model, whose
perplexity neuron_perplexity checks. Rating has four
settings: likert_7, continuous, likert_5 and yes_no, the probabilities of yes
and no. Rating and pairwise ask the German and Spanish members in their own
language, native, and in an English prompt, english. Fill_gap has the templates
generic and indefinite_prod. The evaluation compares the results of every
experiment with the human norms. A filter that is not given matches every value,
and a filter that an experiment lacks is an error. Rating, pairwise, fill_gap
and neurons resume their results, unless --overwrite discards them. The option
--seeds replaces the seeds of the Scattergories games, and a seed names
its game directory. A model without a seed, such as GPT, plays only the first.
A sanity check uses the first 3 categories and writes under
../results/sanity_check. Run from the experiments directory, since the
registry scans it.
"""

import argparse
import logging
from pathlib import Path

from cinnamon.registry import Registry, setup

from configurations.base import NAMESPACE
from utility.records import model_tag

logger = logging.getLogger("run")

FILTERS = {
    "language": ["english", "german", "spanish"],
    "prompt_language": ["native", "english"],
    "setting": ["likert_7", "continuous", "likert_5", "yes_no"],
    "template": ["generic", "indefinite_prod"],
    "rounds": ["without_history", "with_history", "with_history_sampling"],
    "use_strategies": ["true", "false"],
    "num_rounds": ["26", "52"],
}
#: The experiments that write results tables, which resume or overwrite.
TABLES = ("rating", "pairwise", "fill_gap", "neurons")


def model_of(key) -> str | None:
    """Return the name of the model that ``key`` runs, or None without one."""
    model = Registry.retrieve_variant_values(key).get("model")
    return model_tag(model) if model is not None else None


def model_repository(model: str) -> str:
    """Return the Hugging Face repository of the open model named ``model``."""
    key = NAMESPACE.key("model", model)
    return Registry.retrieve_configuration(registration_key=key).model_name


def models_of(experiment: str) -> set[str]:
    """Return the names of the models that ``experiment`` can run."""
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    return {model_of(key) for key in keys} - {None}


def select_keys(
    experiment: str, models: list[str] | None, filters: dict[str, list[str] | None]
) -> list:
    """Return the keys of ``experiment`` and ``models`` that match ``filters``.

    ``None`` selects every model or value. A filter value is the lowercase
    text of a variant value, such as ``"true"`` for ``True``. The registry
    searches the values of every variant parameter, defaults included, without
    building a configuration.
    """
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    if models is not None:
        keys = [
            key
            for model in models
            for key in Registry.retrieve_keys(
                keys=keys, variants={"model": NAMESPACE.key("model", model)}
            )
        ]
    for name, values in filters.items():
        if values is None:
            continue
        known = {
            str(value).lower(): value
            for value in (Registry.retrieve_variant_values(key)[name] for key in keys)
        }
        keys = [
            key
            for text in values
            if text in known
            for key in Registry.retrieve_keys(keys=keys, variants={name: known[text]})
        ]
    return sorted(keys, key=str)


def configure_logging():
    """Log at the INFO level.

    The registry logs the timing of every build step at the INFO level, so its
    own logger stays at WARNING.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        force=True,
    )
    logging.getLogger("cinnamon").setLevel(logging.WARNING)


def build_registry(directory: Path):
    """Configure the logging and build the registry over ``directory``, for a
    notebook. The command line builds it through ``setup``."""
    configure_logging()
    Registry.build(directory=directory)


def experiments() -> list[str]:
    """Return the name of every registered experiment."""
    keys = Registry.retrieve_keys(namespaces=NAMESPACE)
    return sorted({key.name for key in keys} - {"model"})


def as_values(value) -> list[str] | None:
    """Return a filter value as lowercase strings, a single value as a list."""
    if value is None:
        return None
    values = value if isinstance(value, list | tuple | set) else [value]
    return [str(item).lower() for item in values]


def prepare(
    experiment: str,
    models: list[str] | None = None,
    *,
    seeds: list[int] | None = None,
    overwrite: bool = False,
    sanity_check: bool = False,
    **filters,
) -> tuple[list, dict]:
    """Return the keys that match the options, and the overrides to build them.

    ``filters`` names the variant parameters of ``FILTERS``. A filter takes one
    value or a list of values, and None matches every value. Raise ValueError
    for an option that does not apply to the experiment.
    """
    if experiment not in experiments():
        raise ValueError(f"no experiment {experiment}")
    unknown = set(models or ()) - models_of(experiment)
    if unknown:
        raise ValueError(f"{experiment} has no model {', '.join(sorted(unknown))}")
    filters = {
        name: as_values(value) for name, value in filters.items() if value is not None
    }
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    variants = Registry.retrieve_variant_values(next(iter(keys)))
    lacking = sorted(
        name for name in filters if name not in FILTERS or name not in variants
    )
    if lacking:
        raise ValueError(f"{experiment} has no filter {', '.join(lacking)}")
    games = experiment == "scattergories"
    tables = experiment in TABLES
    if not games and seeds:
        raise ValueError("seeds apply to scattergories only")
    if not tables and overwrite:
        raise ValueError(f"overwrite does not apply to {experiment}")
    if not games and not tables and sanity_check:
        raise ValueError(f"{experiment} takes no sanity check")

    overrides = {}
    if seeds:
        overrides["seeds"] = list(seeds)
    if overwrite:
        overrides["overwrite"] = True
    if sanity_check:
        results_dir = f"../results/sanity_check/{experiment}"
        overrides |= {"limit": 3, "results_dir": results_dir}
    return select_keys(experiment, models, filters), overrides


def run_experiment(
    experiment: str,
    models: list[str] | None = None,
    overrides: dict | None = None,
    **options,
):
    """Run every configuration that matches the options of ``prepare``, and
    return their components.

    ``overrides`` replaces further parameters of every configuration, such as
    the results directory of the evaluation.
    """
    keys, prepared = prepare(experiment, models, **options)
    overrides = prepared | (overrides or {})
    logger.info(f"{len(keys)} matching configurations")
    components = []
    for key in keys:
        logger.info(f"Running {key}")
        component = Registry.from_key(key, **overrides)
        component.run()
        components.append(component)
    return components


@setup(logging_level=None)
def main():
    """Parse the command line and run, or list, the matching configurations.

    ``setup`` builds the registry over the working directory before every
    call, and calls this function when run.py is the script being run.
    """
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", choices=experiments())
    parser.add_argument("--model", nargs="+", help="every model when omitted")
    for name, choices in FILTERS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", nargs="+", choices=choices)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    args = parser.parse_args()

    options = {name: getattr(args, name) for name in FILTERS}
    options |= {
        "seeds": args.seeds,
        "overwrite": args.overwrite,
        "sanity_check": args.sanity_check,
    }
    try:
        if args.list:
            keys, _ = prepare(args.experiment, args.model, **options)
            print("\n".join(map(str, keys)))
        else:
            run_experiment(args.experiment, args.model, **options)
    except ValueError as error:
        parser.error(str(error))
