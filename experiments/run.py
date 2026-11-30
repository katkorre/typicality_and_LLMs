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

The experiments are rating (1), pairwise (2), logprob (3) and scattergories
(4), and evaluation compares the rating and logprob results with the human
norms. A filter that is not given matches every value. Rating, pairwise and
logprob resume their results, unless --overwrite discards them. The option
--seeds replaces the seeds of the Scattergories games, and a seed names its
game directory. A sanity check uses the first 3 categories and writes under
../results/sanity_check. Run from the experiments directory, since the
registry scans it.
"""

import argparse
import logging
from pathlib import Path

from cinnamon.registry import Registry

from configurations.base import NAMESPACE

logger = logging.getLogger("run")

FILTERS = {
    "language": ["english", "german", "spanish"],
    "rounds": ["without_history", "with_history", "with_history_sampling"],
    "use_strategies": ["true", "false"],
    "num_rounds": ["26", "52"],
}
#: The filters of the Scattergories games only.
GAME_FILTERS = ("rounds", "use_strategies", "num_rounds")


def models_of(experiment: str) -> set[str]:
    """Return the model tags registered for ``experiment``."""
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    return set().union(*map(Registry.retrieve_user_tags, keys))


def select_keys(
    experiment: str, models: list[str] | None, filters: dict[str, list[str] | None]
) -> list:
    """Return the keys of ``experiment`` and ``models`` that match ``filters``.

    ``None`` selects every model. The registry records the value of every
    variant parameter of a key, its default included, so a filter compares
    those values without building a configuration.
    """
    keys = Registry.retrieve_keys(names=experiment, namespaces=NAMESPACE)
    return [
        key
        for key in sorted(keys, key=str)
        if (models is None or Registry.retrieve_user_tags(key) & set(models))
        and all(
            values is None
            or str(Registry.retrieve_variant_values(key)[name]).lower() in values
            for name, values in filters.items()
        )
    ]


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    # The registry logs the timing of every build step at the INFO level.
    logging.getLogger("cinnamon").setLevel(logging.WARNING)
    # Invalid keys are the variant combinations that a condition excludes.
    Registry.build(directory=Path.cwd())
    experiments = sorted(
        {key.name for key in Registry.retrieve_keys(namespaces=NAMESPACE)}
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", choices=experiments)
    parser.add_argument("--model", nargs="+", help="every model when omitted")
    for name, choices in FILTERS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", nargs="+", choices=choices)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--sanity-check", action="store_true")
    args = parser.parse_args()

    unknown = set(args.model or ()) - models_of(args.experiment)
    if unknown:
        parser.error(f"{args.experiment} has no model {', '.join(sorted(unknown))}")
    games = args.experiment == "scattergories"
    tables = args.experiment in ("rating", "pairwise", "logprob")
    if not games and (args.seeds or any(getattr(args, f) for f in GAME_FILTERS)):
        parser.error("--seeds and the round filters apply to scattergories only")
    if not tables and args.overwrite:
        parser.error("--overwrite applies to rating, pairwise and logprob only")
    if args.experiment == "evaluation" and (args.language or args.sanity_check):
        parser.error("evaluation takes no language and no sanity check")

    filters = {name: getattr(args, name) for name in FILTERS}
    if not games:
        filters = {"language": args.language} if tables else {}
    keys = select_keys(args.experiment, args.model, filters)
    overrides = {}
    if args.seeds:
        overrides["seeds"] = args.seeds
    if args.overwrite:
        overrides["overwrite"] = True
    if args.sanity_check:
        results_dir = f"../results/sanity_check/{args.experiment}"
        overrides |= {"limit": 3, "results_dir": results_dir}
    if args.list:
        print("\n".join(map(str, keys)))
        return
    logger.info("%d matching configurations", len(keys))
    for key in keys:
        logger.info("Running %s", key)
        Registry.from_key(key, **overrides).run()


if __name__ == "__main__":
    main()
