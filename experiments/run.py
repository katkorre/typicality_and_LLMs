"""Run the configurations of one experiment that match every given filter.

    python run.py rating                                # every model and language
    python run.py rating --model gpt --language german
    python run.py pairwise --model llama --language spanish --overwrite
    python run.py logprob --model gemma --sanity-check  # 3 categories
    python run.py scattergories --model llama --rounds with_history \\
        --use-strategies true
    python run.py scattergories --model gemma --rounds with_history_sampling \\
        --num-rounds 52 --seeds 42
    python run.py scattergories --model llama --list    # list the matches
    python run.py evaluation                            # rating and logprob
    python run.py analysis                              # Scattergories points
    python run.py category_check --model llama gemma    # translated vs English

The experiments are rating (1), pairwise (2), logprob (3) and scattergories
(4). The evaluation compares the rating and logprob results with the human
norms, and category_check compares their answers to translated and English
category names. The analysis summarizes the points of the Scattergories
games. A filter that is not given matches every value. Rating, pairwise,
logprob and category_check resume their results, unless --overwrite discards
them. The option --seeds replaces the seeds of the Scattergories games, and a
seed names its game directory. A model without a seed, such as GPT, plays
only the first. A sanity check uses the first 3 categories and writes under
../results/sanity_check. Run from the experiments directory, since the
registry scans it.
"""

import argparse
import logging
from pathlib import Path

from cinnamon.registry import Registry

from configurations.base import NAMESPACE
from utility.records import model_tag

logger = logging.getLogger("run")

FILTERS = {
    "language": ["english", "german", "spanish"],
    "rounds": ["without_history", "with_history", "with_history_sampling"],
    "use_strategies": ["true", "false"],
    "num_rounds": ["26", "52"],
}
#: The filters of the Scattergories games only.
GAME_FILTERS = ("rounds", "use_strategies", "num_rounds")


def model_of(key) -> str | None:
    """Return the name of the model that ``key`` runs, or None without one."""
    model = Registry.retrieve_variant_values(key).get("model")
    return model_tag(model) if model is not None else None


def models_of(experiment: str) -> set[str]:
    """Return the names of the models that ``experiment`` can run."""
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    return {model_of(key) for key in keys} - {None}


def select_keys(
    experiment: str, models: list[str] | None, filters: dict[str, list[str] | None]
) -> list:
    """Return the keys of ``experiment`` and ``models`` that match ``filters``.

    ``None`` selects every model. The registry records the value of every
    variant parameter of a key, its default included, so the model and the
    filters compare those values without building a configuration.
    """
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    return [
        key
        for key in sorted(keys, key=str)
        if (models is None or model_of(key) in models)
        and all(
            values is None
            or str(Registry.retrieve_variant_values(key)[name]).lower() in values
            for name, values in filters.items()
        )
    ]


def setup(directory: Path):
    """Log at the INFO level and build the registry over ``directory``.

    The registry logs the timing of every build step at the INFO level, so its
    own logger stays at WARNING. Invalid keys are the variant combinations that
    a condition excludes.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        force=True,
    )
    logging.getLogger("cinnamon").setLevel(logging.WARNING)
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
    language=None,
    rounds=None,
    use_strategies=None,
    num_rounds=None,
    seeds: list[int] | None = None,
    overwrite: bool = False,
    sanity_check: bool = False,
) -> tuple[list, dict]:
    """Return the keys that match the options, and the overrides to build them.

    A filter takes one value or a list of values, and None matches every value.
    Raise ValueError for an option that does not apply to the experiment.
    """
    if experiment not in experiments():
        raise ValueError(f"no experiment {experiment}")
    unknown = set(models or ()) - models_of(experiment)
    if unknown:
        raise ValueError(f"{experiment} has no model {', '.join(sorted(unknown))}")
    filters = {
        "language": as_values(language),
        "rounds": as_values(rounds),
        "use_strategies": as_values(use_strategies),
        "num_rounds": as_values(num_rounds),
    }
    games = experiment == "scattergories"
    tables = experiment in ("rating", "pairwise", "logprob", "category_check")
    if not games and (seeds or any(filters[name] for name in GAME_FILTERS)):
        raise ValueError("seeds and the round filters apply to scattergories only")
    if not tables and overwrite:
        raise ValueError(f"overwrite does not apply to {experiment}")
    if not games and not tables and (language or sanity_check):
        raise ValueError(f"{experiment} takes no language and no sanity check")
    if not games:
        filters = {"language": filters["language"]} if tables else {}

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
    the results directory of the analysis.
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


def main():
    setup(Path.cwd())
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


if __name__ == "__main__":
    main()
