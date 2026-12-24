"""Run directories of the rating, pairwise and fill_gap experiments.

A model and a language write into ``results_dir/<model>/<language>``. The
file ``results.csv`` holds the results, and ``metadata.json`` holds the run
settings with the start of every run. ``prompt_root`` separates the runs whose
prompts are not in the language of the members. A run resumes the rows that
``results.csv`` lacks, so it stops when the recorded settings differ from its
own. A run that overwrites the results skips this check. A Scattergories game
keeps its own ``metadata.json`` in the directory of its seed.
"""

import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path

from cinnamon.registry import RegistrationKey, Registry

# The libraries whose version can change an answer.
LIBRARIES = ("torch", "transformers", "openai", "cinnamon-core")


def model_tag(model: RegistrationKey) -> str:
    """Return the name of a model key, such as ``llama``."""
    return "-".join(sorted(model.tags))


def model_settings(model: RegistrationKey) -> dict:
    """Return the name and the configuration of a model, for the run record."""
    config = Registry.retrieve_configuration(registration_key=model)
    return {"model": model_tag(model), **config.model_dump(mode="json")}


def run_dir(results_dir: str, model: RegistrationKey, language: str) -> Path:
    return Path(results_dir) / model_tag(model) / language


def prompt_root(results_dir: str | Path, prompt_language: str) -> Path:
    """Return the directory of the runs with prompts in ``prompt_language``.

    The runs with ``native`` prompts, in the language of the members, write into
    ``results_dir`` itself. The others write into a directory of their own, one
    level deeper, where the evaluation of the native runs does not look.
    """
    root = Path(results_dir)
    return root if prompt_language == "native" else root / f"{prompt_language}_prompt"


def library_versions() -> dict[str, str]:
    """Return the version of every installed library of ``LIBRARIES``."""
    versions = {}
    for library in LIBRARIES:
        try:
            versions[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def check_settings(
    directory: Path,
    settings: dict,
    overwrite: bool,
    results: str | None = "results.csv",
    additions: tuple[str, ...] = (),
    unused: tuple[str, ...] = (),
):
    """Raise ValueError when ``directory`` holds results of other settings,
    unless this run overwrites them.

    The results are the file ``results`` of the directory. With None, every
    recorded run counts as results, as for a run that writes many files. The
    settings ``additions`` came later, so results recorded without them still
    match. The settings ``unused`` do not affect these results, so they may
    differ.
    """
    metadata = directory / "metadata.json"
    missing = results is not None and not (directory / results).exists()
    if overwrite or missing or not metadata.exists():
        return
    recorded = json.loads(metadata.read_text())["settings"]
    current = json.loads(json.dumps(settings))
    for name in additions:
        if name not in recorded:
            current.pop(name, None)
    for name in unused:
        recorded.pop(name, None)
        current.pop(name, None)
    if recorded != current:
        raise ValueError(
            f"{directory} holds results of other settings, recorded in {metadata}; "
            "overwrite them to replace them"
        )


def record_run(directory: Path, settings: dict, overwrite: bool):
    """Write the settings to ``metadata.json`` and add the start of this run.

    An overwriting run starts a new list of runs.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "metadata.json"
    runs = []
    if path.exists() and not overwrite:
        runs = json.loads(path.read_text())["runs"]
    runs.append(
        {
            "started": datetime.now(UTC).isoformat(timespec="seconds"),
            "overwrite": overwrite,
        }
    )
    metadata = {"settings": settings, "runs": runs}
    path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
