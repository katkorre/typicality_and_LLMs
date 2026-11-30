from typing import Annotated, List, Literal, Set

from cinnamon.configuration import Param
from cinnamon.registry import RegistrationKey, register_class
from pydantic import Field

from configurations.base import (
    GPT,
    LLAMA,
    NAMESPACE,
    OPEN_MODELS,
    RANDOM,
    GenerationConfig,
)

Letter = Annotated[str, Field(pattern=r"^[a-z]$")]
Rounds = Literal["without_history", "with_history", "with_history_sampling"]

SCATTERGORIES = "components.game.Scattergories"


@register_class(name="scattergories", namespace=NAMESPACE, component=SCATTERGORIES)
class ScattergoriesConfig(GenerationConfig):
    results_dir: str = Param(
        "../results/scattergories",
        description="A game writes under "
        "results_dir/<model>/<language>/<strategies or no_strategies>/"
        "<rounds>/seed_<seed>. A with_history_sampling game appends its number of "
        "rounds to <rounds>.",
    )
    use_strategies: bool = Param(
        False,
        description="Give each agent its own strategy, one agent per strategy.",
        variants=[True],
    )
    rounds: Rounds = Param(
        "without_history",
        variants=["with_history", "with_history_sampling"],
        description="Round setting. without_history plays independent rounds, one "
        "per letter in alphabetical order. with_history also gives each agent "
        "the cumulative points of every agent, one round per letter in a seeded "
        "order. with_history_sampling draws the letter of each round at random, "
        "and a word already used with the same letter and category scores 0.",
    )
    num_rounds: int = Param(
        26,
        ge=1,
        variants=[52],
        description="Rounds of a with_history_sampling game. "
        "The other settings play one round per letter.",
    )
    num_agents: int = Param(
        4,
        ge=2,
        description="Agents in a game without strategies. "
        "A game with strategies has one agent per strategy.",
    )
    letters: Set[Letter] = Param(
        set("abcdefghijklmnopqrstuvwxyz"),
        min_length=1,
        description="Lowercase letters to play. "
        "A game without sampling plays one round per letter.",
    )
    seeds: List[int] = Param(
        [42, 2026, 1337],
        min_length=1,
        description="Seeds to play, one game per seed and language. A seed sets the "
        "letter order and the sampling of Hugging Face models. A model without a "
        "seed, such as GPT, plays only the first.",
    )
    model: RegistrationKey = Param(
        LLAMA,
        variants=[*OPEN_MODELS[1:], GPT, RANDOM],
        description="The model of every agent. The random model plays without a "
        "language model, to debug a game.",
    )
    temperature: float = Param(
        0.8,
        ge=0,
        description="Sampling temperature of every model. Sampling is what "
        "distinguishes the agents of a game without strategies.",
    )
    max_new_tokens: int = Param(30, ge=1)

    def model_post_init(self, context) -> None:
        super().model_post_init(context)
        self.add_condition(
            name="num_rounds_only_with_sampling",
            condition=lambda config: (
                config.rounds == "with_history_sampling" or config.num_rounds == 26
            ),
            description="Only a with_history_sampling game has a free number of "
            "rounds; the other settings play one round per letter",
        )
