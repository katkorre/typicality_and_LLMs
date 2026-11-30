from dataclasses import dataclass

from components.models import ChatModel
from utility.parsing import parse_word
from utility.prompts import (
    SCATTERGORIES_PROMPTS,
    SCATTERGORIES_SCORES,
    SCATTERGORIES_STRATEGIES,
    SCATTERGORIES_STRATEGY_HEADER,
    SCATTERGORIES_USED_WORDS,
    category_name,
)


@dataclass
class AgentAnswer:
    """The answers of one agent in one round, by category."""

    agent_name: str
    answers: dict[str, str]
    strategy: str = ""


class Agent:
    def __init__(
        self,
        name: str,
        llm: ChatModel,
        categories: list[str],
        language: str,
        strategy: str | None = None,
        decoding: dict | None = None,
    ):
        """``decoding`` holds the keyword arguments of ``generate``."""
        self.name = name
        self.llm = llm
        self.categories = categories
        self.language = language
        self.strategy = strategy
        self.decoding = decoding or {}

    def build_prompt(
        self,
        letter: str,
        category: str,
        scores: tuple[int, list[int]] | None = None,
        used_words: tuple[str, ...] = (),
    ) -> str:
        """Fill the prompt of one category.

        ``scores`` holds the points of this agent and of the other agents after
        the previous rounds. ``used_words`` lists the words that previous rounds
        with this letter used for this category.
        """
        language = self.language.capitalize()
        name = category_name(category, language)
        blocks = []
        if self.strategy is not None:
            blocks.append(
                f"{SCATTERGORIES_STRATEGY_HEADER[language]}\n"
                f"{SCATTERGORIES_STRATEGIES[self.strategy][language]}"
            )
        if scores is not None:
            own, others = scores
            blocks.append(
                SCATTERGORIES_SCORES[language].format(
                    own=own, others=", ".join(map(str, others))
                )
            )
        if used_words:
            blocks.append(
                SCATTERGORIES_USED_WORDS[language].format(
                    category=name, letter=letter, words=", ".join(used_words)
                )
            )
        return (
            SCATTERGORIES_PROMPTS[language]
            .format(category=name, letter=letter, instructions="\n\n".join(blocks))
            .strip()
        )

    def play(
        self,
        letter: str,
        scores: tuple[int, list[int]] | None = None,
        used_words: dict[str, tuple[str, ...]] | None = None,
    ) -> tuple[AgentAnswer, list[str]]:
        """Answer every category, and return the raw outputs alongside."""
        used_words = used_words or {}
        outputs = self.llm.generate(
            [
                self.build_prompt(
                    letter, category, scores, used_words.get(category, ())
                )
                for category in self.categories
            ],
            **self.decoding,
        )
        answer = AgentAnswer(
            agent_name=self.name,
            answers={
                category: parse_word(out)
                for category, out in zip(self.categories, outputs)
            },
            strategy=self.strategy or "",
        )
        return answer, outputs
