"""The category members of one language, with their human typicality.

The dataset names every category in English in its ``concept`` column. The
``english``, ``german`` and ``spanish`` columns hold a member in each language,
and ``typ_en``, ``typ_de`` and ``typ_es`` hold its typicality.
"""

import pandas as pd

from utility.scoring import normalize_text

LANGUAGE_CODES = {"english": "en", "german": "de", "spanish": "es"}

#: The members that no answer can write as the dataset spells them: a sense in
#: brackets, or a slash between two endings. Each maps to the spellings that
#: answer it, and the first one names the member.
SPELLINGS = {
    "bracelet (jewelry)": ["bracelet"],
    "bracelet (watch)": ["bracelet"],
    "pepper (seasoning)": ["pepper"],
    "pepper (vegetable)": ["pepper"],
    "rack (display)": ["rack"],
    "rack (frame)": ["rack"],
    "hook (door catch)": ["hook"],
    "hook (hanging)": ["hook"],
    "baton (drums)": ["baton"],
    "baton (running)": ["baton"],
    "mono/s": ["mono", "monos"],
    "muñeca/s": ["muñeca", "muñecas"],
    "Palestina/o": ["palestina", "palestino"],
}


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

    The columns are ``category``, ``member``, ``typicality`` and ``spellings``,
    the normalized answers that name the member. ``SPELLINGS`` replaces the
    dataset spelling of a member that no answer can write. The senses of one
    word in one category then merge into one member, with their mean
    typicality, since an answer cannot tell them apart.
    """
    members = load_members(dataset_path, language)
    spellings = members[language].map(lambda member: SPELLINGS.get(member, [member]))
    gold = pd.DataFrame(
        {
            "category": members["concept"],
            "member": spellings.str[0],
            "typicality": members[typicality_column(language)],
            "spellings": spellings.map(lambda names: tuple(map(normalize_text, names))),
        }
    )
    return gold.groupby(["category", "member"], sort=False, as_index=False).agg(
        typicality=("typicality", "mean"), spellings=("spellings", "first")
    )
