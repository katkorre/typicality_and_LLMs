"""The category members of one language, with their human typicality.

The dataset names every category in English in its ``concept`` column. The
``english``, ``german`` and ``spanish`` columns hold a member in each language,
and ``typ_en``, ``typ_de`` and ``typ_es`` hold its typicality.
"""

import pandas as pd

LANGUAGE_CODES = {"english": "en", "german": "de", "spanish": "es"}


def typicality_column(language: str) -> str:
    return f"typ_{LANGUAGE_CODES[language]}"


def load_members(
    dataset_path: str, language: str, limit: int | None = None
) -> pd.DataFrame:
    """Return the dataset rows that hold a member in ``language``.

    The rows keep every dataset column and are indexed by their dataset row,
    named ``row``. A missing or blank member is dropped. ``limit`` keeps the
    first ``limit`` categories in dataset order.
    """
    df = pd.read_csv(dataset_path, index_col=0)
    df = df[df[language].fillna("").astype(str).str.strip() != ""]
    categories = df["concept"].unique()[:limit]
    return df[df["concept"].isin(categories)].rename_axis("row")


def load_gold(dataset_path: str, language: str) -> pd.DataFrame:
    """Return the Scattergories gold members of ``language``, with typicality.

    The columns are ``category``, ``member`` and ``typicality``.
    """
    members = load_members(dataset_path, language)
    gold = members[["concept", language, typicality_column(language)]]
    gold.columns = ["category", "member", "typicality"]
    return gold.reset_index(drop=True)
