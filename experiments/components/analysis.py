"""Report the points of every Scattergories agent, per language, over the
finished games.

A game scores the sum of its rounds. A cell holds the mean and the sample
standard deviation over the seeds of that game, followed by the number of
seeds. One seed has no standard deviation, shown as ``-``. Totals of different
languages are not comparable, since each language plays a different number of
categories. The table goes to ``results_dir/summary_<points>.csv``.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class Analysis:
    def __init__(self, results_dir: str, points: str, columns: dict[str, str]):
        self.results_dir = Path(results_dir)
        self.points = points
        self.column = columns[points]

    def summarize(self) -> pd.DataFrame:
        """Return one row per model, strategy setting, round setting and agent.

        A game lives under
        ``<model>/<language>/<strategy setting>/<round setting>/seed_<seed>``,
        and only games with ``game_info.txt`` count. The columns pair a
        statistic, ``mean``, ``std`` or ``count`` over seeds, with a language.
        """
        games = []
        for info in sorted(self.results_dir.glob("*/*/*/*/seed_*/game_info.txt")):
            game = info.parent
            parts = game.relative_to(self.results_dir).parts
            model, language, strategies, rounds, seed = parts
            totals = (
                pd.concat(
                    pd.read_csv(path, usecols=["agent", self.column])
                    for path in game.glob("round_*/scores.csv")
                )
                .groupby("agent", as_index=False)[self.column]
                .sum()
            )
            games.append(
                totals.assign(
                    model=model,
                    language=language,
                    strategies=strategies,
                    rounds=rounds,
                    seed=seed,
                )
            )
        if not games:
            raise FileNotFoundError(f"no finished game under {self.results_dir}")
        return (
            pd.concat(games)
            .groupby(["model", "strategies", "rounds", "agent", "language"])[
                self.column
            ]
            .agg(["mean", "std", "count"])
            .unstack("language")
        )

    @staticmethod
    def format_cells(summary: pd.DataFrame) -> pd.DataFrame:
        """Write each language as ``mean ± std (seeds)``."""
        return pd.DataFrame(
            {
                language: [
                    f"{mean:.1f} ± {'-' if pd.isna(std) else f'{std:.1f}'} "
                    f"({count:.0f})"
                    for mean, std, count in zip(
                        summary["mean", language],
                        summary["std", language],
                        summary["count", language],
                    )
                ]
                for language in summary["mean"].columns
            },
            index=summary.index,
        )

    def run(self):
        cells = self.format_cells(self.summarize())
        path = self.results_dir / f"summary_{self.points}.csv"
        cells.to_csv(path)
        logger.info(f"{path}\n{cells.to_string()}")
