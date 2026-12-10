"""Neuron-level analysis: which feed-forward neurons track typicality, whether
the languages share them, and whether the model needs them to rate.

The analysis adapts the neuron-level view of Tang et al. (2024) from a language
to a graded property, in three steps per model.

1. Record. The model reads the 1 to 7 rating prompt of every member, and the
   inputs of every down projection, the neurons, are kept at the last token
   of the prompt. The prompt names the member before the category, so only a
   later token can combine the two. The mean of every neuron over the prompt
   tokens of the language is kept as well.
2. Select. Per seed and language, a seed splits the categories in two halves.
   Every neuron is correlated with the human norms on the selection half, by
   ``correlations``, and the ``top_share`` neurons of the largest absolute
   correlation are selected. ``random_sets`` random sets hold as many neurons
   per layer, drawn from the neurons not selected. ``matched_sets`` matched
   sets do the same from the neurons that, in every language, hold means no
   larger than the largest selected neuron of their layer. A few neurons
   hold extreme means, and a random set with one of them breaks the model.
3. Ablate. Every set of every seed and language is held at the means of the
   target language, while the model rates the members of each language again
   and scores the Wikipedia articles of ``utility.wikipedia``. A run without
   ablation gives the reference. The ratings come in batches, unlike those
   of the rating experiment, so the reference runs here, with the same
   batches.

Under ``results_dir/<model>``, ``<language>/`` holds ``results.csv``, the
members in the order of the rows of ``activations.npy``, and ``means.npy``.
``selection/seed_<seed>/<language>.npz`` holds the selected and the random
sets with the correlation of every neuron on the selection half, and
``selection/seed_<seed>/matched/<language>.npz`` the matched sets.
``ablation/<condition>/<language>/`` holds ``results.csv``, the ratings with
their raw answers, and ``perplexity.csv``, one row per article. A condition is
``none``, ``seed_<seed>/<source>``, ``seed_<seed>/<source>_random_<n>`` or
``seed_<seed>/<source>_matched_<n>``. Every file is final, so a run resumes
the files that are missing.

``PerplexityCheck`` asks where the ablation changes the perplexity. It keeps
the loss of every token of the articles, without ablation and with every
selected set, held at every position or at every position but the first.
``perplexity_check/seed_<seed>/<language>.npz`` holds the tokens and the
losses of the articles of a language.
"""

import logging
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
from cinnamon.registry import RegistrationKey, Registry
from scipy.stats import rankdata
from wordfreq import zipf_frequency

from components.rating import parse_rating
from utility.dataset import LANGUAGE_CODES, SPELLINGS, load_members, typicality_column
from utility.prompts import CATEGORY_NAMES, RATING_PROMPTS, category_name
from utility.records import (
    check_settings,
    library_versions,
    model_settings,
    model_tag,
    record_run,
)
from utility.wikipedia import load_articles

logger = logging.getLogger(__name__)

#: Columns of activations that ``correlations`` holds in memory at once.
CHUNK = 16384


def frequency(members: pd.Series, language: str) -> pd.Series:
    """Return the Zipf frequency of every member in ``language``, from
    wordfreq. A member that wordfreq does not know has frequency 0."""
    code = LANGUAGE_CODES[language]
    return members.map(
        lambda member: zipf_frequency(SPELLINGS.get(member, [member])[0], code)
    )


def residualize(values: np.ndarray, groups: np.ndarray, covariates: np.ndarray):
    """Return the columns of ``values`` without the mean of each group and
    without the linear effect of ``covariates`` within the groups.

    ``covariates`` holds one covariate, or one per column. This equals the
    residuals of a regression on one intercept per group and on the
    covariates.
    """
    codes, count = pd.factorize(groups)[0], len(set(groups))
    onehot = np.zeros((len(codes), count))
    onehot[np.arange(len(codes)), codes] = 1

    def center(x):
        means = (onehot.T @ x) / onehot.sum(axis=0)[:, None]
        return x - means[codes]

    x = center(values)
    c = center(np.asarray(covariates, dtype=np.float64).reshape(len(codes), -1))
    c = c[:, (c * c).sum(axis=0) > 0]
    if not c.shape[1]:
        return x
    return x - c @ np.linalg.lstsq(c, x, rcond=None)[0]


def correlations(
    activations: np.ndarray,
    rows: np.ndarray,
    members: pd.DataFrame,
    target: str = "human",
    controls: tuple[str, ...] = (),
) -> np.ndarray:
    """Return the Spearman correlation of every neuron with the column
    ``target`` of ``members``, the human norms by default, on the members at
    ``rows``.

    ``members`` holds the ``concept``, the ``frequency`` and the ``target`` of
    every row of ``activations``. Both the activations and the target lose
    the mean of each category and the linear effect of the frequency, and of
    the columns ``controls``, within the categories first. A neuron that does
    not vary has correlation 0.
    """
    part = members.iloc[rows]
    groups = part["concept"].to_numpy()
    covariates = part[["frequency", *controls]].to_numpy(float)
    values = residualize(part[[target]].to_numpy(float), groups, covariates)[:, 0]
    ranks = rankdata(values)
    ranks -= ranks.mean()
    result = np.zeros(activations.shape[1])
    if not ranks.any():
        return result
    ranks /= np.linalg.norm(ranks)
    for start in range(0, activations.shape[1], CHUNK):
        x = np.asarray(activations[rows, start : start + CHUNK], dtype=np.float64)
        x = rankdata(residualize(x, groups, covariates), axis=0)
        x -= x.mean(axis=0)
        norms = np.linalg.norm(x, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[start : start + CHUNK] = np.nan_to_num((ranks @ x) / norms)
    return result


def split_categories(concepts, seed: int) -> tuple[list, list]:
    """Return the selection half and the held-out half of the categories. The
    selection half takes the extra category of an odd number."""
    categories = sorted(set(concepts))
    np.random.default_rng(seed).shuffle(categories)
    half = len(categories) - len(categories) // 2
    return sorted(categories[:half]), sorted(categories[half:])


def random_sets(
    selected: np.ndarray, width: int, layers: int, count: int, rng, magnitude=None
) -> np.ndarray:
    """Return ``count`` sets of neurons, each with as many neurons per layer as
    ``selected`` and none of them, one set per row.

    With ``magnitude``, one value per neuron, a layer draws only the neurons
    of magnitude at most that of its largest selected neuron.
    """
    per_layer = np.bincount(selected // width, minlength=layers)
    pools = [np.arange(layer * width, (layer + 1) * width) for layer in range(layers)]
    pools = [pool[~np.isin(pool, selected)] for pool in pools]
    if magnitude is not None:
        caps = np.zeros(layers)
        np.maximum.at(caps, selected // width, magnitude[selected])
        pools = [pool[magnitude[pool] <= cap] for pool, cap in zip(pools, caps)]
    return np.array(
        [
            np.sort(
                np.concatenate(
                    [
                        rng.choice(pool, size=size, replace=False)
                        for pool, size in zip(pools, per_layer)
                    ]
                )
            )
            for _ in range(count)
        ]
    )


def load_recording(directory: Path, language: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the members of a recorded language with their ``concept``,
    ``human`` norm and ``frequency``, and their activations, mapped from disk."""
    df = pd.read_csv(directory / language / "results.csv", index_col="row")
    members = pd.DataFrame(
        {
            "concept": df["concept"],
            "human": df[typicality_column(language)],
            "frequency": frequency(df[language], language),
        }
    )
    activations = np.load(directory / language / "activations.npy", mmap_mode="r")
    return members, activations


class Neurons:
    def __init__(
        self,
        dataset_path: str,
        results_dir: str,
        limit: int | None,
        model: RegistrationKey,
        languages: list[str],
        seeds: list[int],
        top_share: float,
        random_sets: int,
        matched_sets: int,
        wikipedia_dir: str,
        perplexity_tokens: int,
        max_new_tokens: int,
        overwrite: bool,
    ):
        self.dataset_path = dataset_path
        self.directory = Path(results_dir) / model_tag(model)
        self.limit = limit
        self.model = model
        self.languages = languages
        self.seeds = seeds
        self.top_share = top_share
        self.random_sets = random_sets
        self.matched_sets = matched_sets
        self.wikipedia_dir = wikipedia_dir
        self.perplexity_tokens = perplexity_tokens
        self.max_new_tokens = max_new_tokens
        self.overwrite = overwrite
        self.prompts = {
            language: RATING_PROMPTS["likert_7"][language.capitalize()]
            for language in languages
        }
        self.settings = {
            "dataset_path": dataset_path,
            "limit": limit,
            "languages": languages,
            "seeds": seeds,
            "top_share": top_share,
            "random_sets": random_sets,
            "matched_sets": matched_sets,
            "wikipedia_dir": wikipedia_dir,
            "perplexity_tokens": perplexity_tokens,
            "max_new_tokens": max_new_tokens,
            **model_settings(model),
            "prompts": self.prompts,
            "category_names": {
                language: CATEGORY_NAMES.get(language.capitalize())
                for language in languages
            },
            **library_versions(),
        }
        self.llm = None

    def pending(self, path: Path) -> bool:
        """Tell whether this run writes ``path``: when it is missing, or always
        when the run overwrites the results."""
        return self.overwrite or not path.exists()

    def language_model(self):
        """Build the model once, when the run first needs it, and record the run."""
        if self.llm is None:
            self.llm = Registry.from_key(self.model)
            record_run(self.directory, self.settings, self.overwrite)
        return self.llm

    def prompt(self, language: str, member: str, concept: str) -> str:
        category = category_name(concept, language)
        return self.prompts[language].format(member=member, category=category)

    def record(self, language: str):
        """Write the activations, the means and the members of ``language``.

        The members go last, so an interrupted run leaves no ``results.csv``.
        """
        directory = self.directory / language
        if not self.pending(directory / "results.csv"):
            return
        df = load_members(self.dataset_path, language, self.limit)
        prompts = [
            self.prompt(language, member, concept)
            for member, concept in zip(df[language], df["concept"])
        ]
        llm = self.language_model()
        last, means = llm.ffn_activations(prompts)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "activations.npy", last)
        np.save(directory / "means.npy", means.reshape(len(llm.ffn_layers), -1))
        columns = ["concept", language, typicality_column(language)]
        df[columns].to_csv(directory / "results.csv")
        logger.info(f"recorded {len(df)} {language} members")

    def select(self, seed: int, language: str):
        """Return the selected and the random sets of ``seed`` and ``language``.

        The members without a frequency take no part in the selection.
        """
        path = self.directory / "selection" / f"seed_{seed}" / f"{language}.npz"
        if self.pending(path):
            members, activations = load_recording(self.directory, language)
            selection, held_out = split_categories(members["concept"], seed)
            rows = np.flatnonzero(
                (members["frequency"] > 0) & members["concept"].isin(selection)
            )
            correlation = correlations(activations, rows, members)
            count = max(1, round(self.top_share * len(correlation)))
            order = np.argsort(-np.abs(correlation), kind="stable")
            selected = np.sort(order[:count])
            layers, width = np.load(self.directory / language / "means.npy").shape
            rng = np.random.default_rng([seed, list(LANGUAGE_CODES).index(language)])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                path,
                selected=selected,
                random=random_sets(selected, width, layers, self.random_sets, rng),
                correlation=correlation.astype(np.float32),
                selection_categories=np.array(selection),
                held_out_categories=np.array(held_out),
            )
        return np.load(path)

    def matched(self, seed: int, language: str, selected: np.ndarray) -> np.ndarray:
        """Return the matched sets of ``seed`` and ``language``, one per row."""
        path = self.directory / "selection" / f"seed_{seed}" / "matched"
        path = path / f"{language}.npz"
        if self.pending(path):
            magnitude = np.max(
                [
                    np.abs(np.load(self.directory / other / "means.npy"))
                    for other in self.languages
                ],
                axis=0,
            )
            layers, width = magnitude.shape
            index = list(LANGUAGE_CODES).index(language)
            rng = np.random.default_rng([seed, index, 1])
            sets = random_sets(
                selected, width, layers, self.matched_sets, rng, magnitude.reshape(-1)
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, matched=sets)
        return np.load(path)["matched"]

    def rate(self, llm, language: str) -> pd.DataFrame:
        """Return the recorded members of ``language`` with the raw answer and
        the rating of the model, rated greedily in batches."""
        df = pd.read_csv(self.directory / language / "results.csv", index_col="row")
        prompts = [
            self.prompt(language, member, concept)
            for member, concept in zip(df[language], df["concept"])
        ]
        responses = llm.generate(
            prompts, max_new_tokens=self.max_new_tokens, temperature=0.0, top_p=1.0
        )
        ratings = [parse_rating(response, "likert_7") for response in responses]
        return df.assign(response=responses, rating=ratings)

    def perplexity(self, llm, language: str) -> pd.DataFrame:
        """Return the negative log-likelihood of every article of ``language``
        and the number of tokens it predicts. A sanity check scores the first
        ``limit`` articles only."""
        texts = load_articles(self.wikipedia_dir, language)[: self.limit]
        scores = llm.text_nll(texts, self.perplexity_tokens)
        return pd.DataFrame(scores, columns=["nll", "tokens"]).rename_axis("article")

    def conditions(self) -> list[tuple[str, np.ndarray | None]]:
        """Return the name and the neurons of every condition, the reference
        without ablation first."""
        result = [("none", None)]
        for seed in self.seeds:
            for source in self.languages:
                sets = self.select(seed, source)
                result.append((f"seed_{seed}/{source}", sets["selected"]))
                result += [
                    (f"seed_{seed}/{source}_random_{n}", neurons)
                    for n, neurons in enumerate(sets["random"])
                ]
                if self.matched_sets:
                    matched = self.matched(seed, source, sets["selected"])
                    result += [
                        (f"seed_{seed}/{source}_matched_{n}", neurons)
                        for n, neurons in enumerate(matched)
                    ]
        return result

    def run(self):
        check_settings(
            self.directory,
            self.settings,
            self.overwrite,
            results=None,
            additions=("matched_sets",),
        )
        for language in self.languages:
            self.record(language)
        for name, neurons in self.conditions():
            for target in self.languages:
                directory = self.directory / "ablation" / name / target
                ratings = directory / "results.csv"
                perplexity = directory / "perplexity.csv"
                if not (self.pending(ratings) or self.pending(perplexity)):
                    continue
                llm = self.language_model()
                means = np.load(self.directory / target / "means.npy").reshape(-1)
                block = (
                    nullcontext()
                    if neurons is None
                    else llm.ablate(neurons, means[neurons])
                )
                directory.mkdir(parents=True, exist_ok=True)
                with block:
                    if self.pending(ratings):
                        self.rate(llm, target).to_csv(ratings)
                    if self.pending(perplexity):
                        self.perplexity(llm, target).to_csv(perplexity)
                logger.info(f"ablation {name} on {target} done")


class PerplexityCheck:
    """Keep the loss of every token of the articles, without ablation and with
    every selected set of ``seeds``, held at every position or at every
    position but the first, as described in the module. A finished language
    is skipped. The neuron analysis of the model must have selected the sets.
    """

    def __init__(
        self,
        results_dir: str,
        model: RegistrationKey,
        languages: list[str],
        seeds: list[int],
        wikipedia_dir: str,
        perplexity_tokens: int,
    ):
        self.directory = Path(results_dir) / model_tag(model)
        self.model = model
        self.languages = languages
        self.seeds = seeds
        self.wikipedia_dir = wikipedia_dir
        self.perplexity_tokens = perplexity_tokens

    def run(self):
        llm = None
        for seed in self.seeds:
            for target in self.languages:
                path = self.directory / "perplexity_check" / f"seed_{seed}"
                path = path / f"{target}.npz"
                if path.exists():
                    continue
                llm = llm or Registry.from_key(self.model)
                texts = load_articles(self.wikipedia_dir, target)
                means = np.load(self.directory / target / "means.npy").reshape(-1)
                ids, base = llm.token_nll(texts, self.perplexity_tokens)
                result = {"tokens": ids, "none": base}
                for source in self.languages:
                    selection = self.directory / "selection" / f"seed_{seed}"
                    neurons = np.load(selection / f"{source}.npz")["selected"]
                    for name, first in ((source, 0), (f"{source}_spare_first", 1)):
                        with llm.ablate(neurons, means[neurons], first=first):
                            _, losses = llm.token_nll(texts, self.perplexity_tokens)
                        result[name] = losses
                        change = (losses - base).mean(axis=0)
                        logger.info(
                            f"seed {seed}, {name} on {target}: loss change per "
                            f"token {change.mean():+.4f}, at the first token "
                            f"{change[0]:+.4f}, at the next 15 "
                            f"{change[1:16].mean():+.4f}, after them "
                            f"{change[16:].mean():+.4f}"
                        )
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **result)
