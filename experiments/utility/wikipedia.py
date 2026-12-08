"""Sample Wikipedia articles created after the training data of the models.

The neuron ablation measures the perplexity of every model on these articles,
as Tang et al. (2024) measure it on Wikipedia text the models have not seen.
The training data of Llama 3.1 ends in December 2023 and that of Gemma 3 in
August 2024, so the articles are created from September 2024 on.

The sample draws ``DAYS`` days of the window with a seed. It reads the first
``PER_DAY`` articles created on each of these days from the creation log, and
shuffles them with the same seed. One request reads the articles of a day,
which keeps the requests few. It keeps the first ``count`` articles that are
not redirects or disambiguation pages and hold at least ``min_words`` words.
A text rarely holds fewer tokens than words. A kept article therefore holds
the tokens that the perplexity scores, and ``HFModel.text_nll`` refuses one
that does not.

    python -m utility.wikipedia            # writes ../data/wikipedia

Each language gets ``<language>.jsonl``, with one article per line. A line
holds the page id, the revision id of the text, the title, the creation date,
the URL and the plain text. Wikipedia text is licensed under CC BY-SA 4.0,
and the URL and the revision id attribute every article. The sample needs a
network connection, so it runs once and the files ship with the repository.

The policy of the Wikimedia API asks a client to name a contact in its
user agent. The environment variable ``WIKIPEDIA_CONTACT``, such as an email
address or a web page, adds one, and it stays out of the written files.
"""

import argparse
import json
import logging
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

from utility.dataset import LANGUAGE_CODES

logger = logging.getLogger(__name__)

#: The days of the window that the sample reads from the creation log.
DAYS = 20
#: The articles read from the creation log of each day, at most.
PER_DAY = 500
USER_AGENT = "typicality-sampler/0.1 ({})".format(
    os.environ.get("WIKIPEDIA_CONTACT", "research script")
)
#: Seconds between two requests.
PAUSE = 1.0
#: Pages whose size the API reports in one request.
BATCH = 50


def api(code: str, **params) -> dict:
    """Return the JSON answer of the Wikipedia API of language ``code``.

    A request waits ``PAUSE`` seconds, and a refused one retries after the
    delay the server asks for, or after a doubling delay.
    """
    params |= {"action": "query", "format": "json", "formatversion": "2"}
    url = f"https://{code}.wikipedia.org/w/api.php?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(6):
        time.sleep(PAUSE)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 503) or attempt == 5:
                raise
            delay = int(error.headers.get("Retry-After") or 10 * 2**attempt)
            logger.warning(f"{error.code} from {code}.wikipedia.org, waiting {delay} s")
            time.sleep(delay)


def created(code: str, day: date) -> list[dict]:
    """Return the creation log entries of the first ``PER_DAY`` articles
    created on ``day``."""
    answer = api(
        code,
        list="logevents",
        letype="create",
        lenamespace=0,
        lestart=f"{day}T00:00:00Z",
        leend=f"{day + timedelta(days=1)}T00:00:00Z",
        ledir="newer",
        lelimit=PER_DAY,
        leprop="ids|title|timestamp",
    )
    return answer["query"]["logevents"]


def long_pages(code: str, page_ids: list[int], min_bytes: int) -> set[int]:
    """Return the pages of ``page_ids`` that exist, are no redirect or
    disambiguation page, and hold at least ``min_bytes`` bytes of wikitext."""
    answer = api(
        code,
        prop="info|pageprops",
        ppprop="disambiguation",
        pageids="|".join(map(str, page_ids)),
    )
    return {
        page["pageid"]
        for page in answer["query"]["pages"]
        if not page.get("missing")
        and not page.get("redirect")
        and "pageprops" not in page
        and page.get("length", 0) >= min_bytes
    }


def article(code: str, page_id: int) -> dict:
    """Return the current plain text of a page with its revision id."""
    answer = api(
        code,
        prop="extracts|revisions",
        explaintext=1,
        exsectionformat="plain",
        rvprop="ids",
        pageids=page_id,
    )
    page = answer["query"]["pages"][0]
    return {"revid": page["revisions"][0]["revid"], "text": page.get("extract", "")}


def progress(language: str, done: int, count: int, started: float, new: int) -> str:
    """Return a progress line with a bar and the time left, estimated from the
    ``new`` articles of this run."""
    filled = round(20 * done / count)
    bar = "#" * filled + "-" * (20 - filled)
    left = (time.monotonic() - started) / new * (count - done)
    return f"{language} [{bar}] {done}/{count}, about {left / 60:.0f} min left"


def sample(
    language: str,
    start: date,
    end: date,
    count: int,
    min_words: int,
    seed: int,
    path: Path,
) -> list[dict]:
    """Return ``count`` articles of ``language`` created from ``start`` to
    ``end``, both included, that hold at least ``min_words`` words.

    Every article is appended to ``path`` once read, so a run that stops
    resumes from the articles in it. The draw does not depend on them.
    """
    articles = []
    if path.exists():
        articles = [json.loads(line) for line in path.read_text().splitlines()]
    if len(articles) >= count:
        return articles[:count]
    done = {item["pageid"] for item in articles}
    code = LANGUAGE_CODES[language]
    rng = random.Random(seed)
    window = [start + timedelta(days=n) for n in range((end - start).days + 1)]
    days = sorted(rng.sample(window, DAYS))
    entries = [entry for day in days for entry in created(code, day)]
    entries = [entry for entry in entries if entry.get("pageid")]
    rng.shuffle(entries)
    logger.info(f"{language}: {len(entries)} articles created on {DAYS} days")
    logger.info(f"{language}: {len(articles)} of {count} articles already in {path}")
    page_ids = list(dict.fromkeys(entry["pageid"] for entry in entries))
    timestamps = {entry["pageid"]: entry["timestamp"] for entry in entries}
    titles = {entry["pageid"]: entry["title"] for entry in entries}
    started = time.monotonic()
    with path.open("a") as output:
        for start_index in range(0, len(page_ids), BATCH):
            batch = [
                page_id
                for page_id in page_ids[start_index : start_index + BATCH]
                if page_id not in done
            ]
            if not batch:
                continue
            # ponytail: a word averages more than 4 bytes of wikitext with its
            # space, so the size check skips pages too short to qualify. It may
            # skip a rare page that qualifies, which only changes the draw.
            long = long_pages(code, batch, 4 * min_words)
            for page_id in (page_id for page_id in batch if page_id in long):
                page = article(code, page_id)
                if len(page["text"].split()) < min_words:
                    continue
                item = {
                    "pageid": page_id,
                    "revid": page["revid"],
                    "title": titles[page_id],
                    "created": timestamps[page_id],
                    "url": f"https://{code}.wikipedia.org/w/index.php?"
                    + urllib.parse.urlencode({"oldid": page["revid"]}),
                    "text": page["text"],
                }
                output.write(json.dumps(item, ensure_ascii=False) + "\n")
                output.flush()
                articles.append(item)
                new = len(articles) - len(done)
                logger.info(f"{language}: read {item['title']!r}")
                logger.info(progress(language, len(articles), count, started, new))
                if len(articles) == count:
                    return articles
    raise RuntimeError(
        f"only {len(articles)} {language} articles hold {min_words} words"
    )


def load_articles(directory: str, language: str) -> list[str]:
    """Return the texts of the sampled articles of ``language``."""
    path = Path(directory) / f"{language}.jsonl"
    return [json.loads(line)["text"] for line in path.read_text().splitlines()]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", default="../data/wikipedia")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2024, 9, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2025, 8, 31))
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--min-words", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for language in LANGUAGE_CODES:
        path = output / f"{language}.jsonl"
        sample(
            language, args.start, args.end, args.count, args.min_words, args.seed, path
        )
    settings = vars(args) | {"days": DAYS, "per_day": PER_DAY}
    settings["sampled"] = date.today()
    (output / "metadata.json").write_text(
        json.dumps(settings, default=str, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
