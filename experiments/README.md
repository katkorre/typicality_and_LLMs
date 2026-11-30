# Typicality experiments with LLMs

This project probes whether instruction models judge category typicality like
humans. Four experiments compare the models with human typicality norms in
English, German and Spanish. The models are Llama 3.1 8B Instruct, Gemma 3 12B
Instruct and GPT-5.4.

1. In `rating`, a model rates how typical a member is of its category, from 1
   to 7.
2. In `pairwise`, a model chooses the more typical of two members of a
   category.
3. In `logprob`, a model answers whether a member is a prototypical example of
   its category, and the probabilities of yes and no score the member.
4. In `scattergories`, agents that share one model play Scattergories.

The repository holds three directories. `data` holds the dataset, and
`experiments` holds this project. `results` holds one subdirectory of outputs
per experiment. Every command below runs from the `experiments` directory.

The project holds four packages. The package `configurations` registers one
configuration per experiment and model. The package `components` holds the
classes that the configurations build. The package `utility` holds the dataset
loader, the prompts, the answer parsers, the Scattergories scoring and the run
records. The package `tests` holds one test file per experiment, and further
files for the models, the utilities and `run.py`.

## Data

`../data/typicalities_dataset.csv` lists category members with their
typicality. The `concept` column names the category in English. The
`english`, `german` and `spanish` columns hold a member in each language, and
`typ_en`, `typ_de` and `typ_es` hold its typicality. An experiment uses only
the categories with members in its language: 53 in English, 11 in German and
5 in Spanish. The prompt names the category in its own language, for example
`Möbel` for `furniture`. The English name stays the key of the members and of
the result files.

## Experiments 1 to 3: rating, pairwise and logprob

These experiments write one directory per model and language, at
`../results/<experiment>/<model>/<language>`. The file `results.csv` holds the
results, and `metadata.json` holds the run settings. The rating and logprob
results copy the dataset rows of the language, indexed by their dataset row
in the column `row`, and add the model columns. The pairwise results hold one
row per pair of members.

1. A rating row adds the rating and the raw answer. The answer must be a single
   digit from 1 to 7, possibly with punctuation around it. Any other answer
   keeps an empty rating.
2. A pairwise row holds the dataset rows of the two members, the category,
   the two members, the winner and the raw answer. Every pair of members of a category is asked once, the member that
   comes first in the dataset as option A. The answer must be the single
   letter A or B. A Bradley-Terry model fitted on the winners then scores each
   member, outside this project.
3. A logprob row adds the probability and the log-probability of the yes and
   of the no answer. The log-odds `logp_yes - logp_no` rank the members
   without the saturation of `p_yes / (p_yes + p_no)`. An answer sums the
   probabilities of its spellings, such as `Sí` and `Si`.

The logprob scores of a Hugging Face model use float32 logits, projected from
its last hidden state. Its bfloat16 output layer would round the logits to a
coarse grid. The whole model must fit on the GPUs, because an offloaded output layer
holds no weights to read. GPT returns only the 20 likeliest first answer
tokens, so its probability of an answer can be missing. The run reports how
many are missing.

The settings in `metadata.json` include the parameters, the prompt and the
library versions, and the file lists the start of every run. A run resumes
the rows that `results.csv` lacks. It stops when the recorded settings differ
from its own, unless the option `--overwrite` discards the results. An answer
that cannot be parsed is final. A parser accepts an answer only when it is the
expected choice alone, possibly surrounded by punctuation or markdown, so the
rating and pairwise answers follow the same rule.

The rating experiment samples every answer with the seed plus the dataset row
of the member, so an answer does not depend on the order of the members. The
Hugging Face models of every experiment run PyTorch deterministic algorithms,
so a rerun on the same hardware, software and seed repeats every answer.
Deterministic mode changes no sampling distribution, but it slows
generation. The rating experiment keeps the default sampling of each model, and
the pairwise experiment decodes greedily. GPT answers with temperature 0.

## Evaluation

The command `uv run python run.py evaluation` compares the rating and logprob
results with the human norms. For every model and language, it reports the
Pearson and Spearman correlations with their p-values. A rating correlates
directly, and a logprob member correlates its log-odds.

The evaluation also maps both scores to the interval from 0 to 1. A rating `r` becomes
`(r - 1) / 6`, and logprob uses `p_yes / (p_yes + p_no)`. It reports the mean
and median of the model and of the humans, and their mean difference. It also
reports that difference per quartile of human typicality, and the share of
values above 0.9 and below 0.1.

The table goes to
`../results/<experiment>/evaluation.csv`, one row per model and language.

## Experiment 4: Scattergories

In each round, every agent receives a letter and a list of categories. It
answers each category with one word that starts with the letter. Each
registered configuration is one experimental condition: a model, a language,
the use of strategies, and a round setting. The model is a tag of
the key, and the other three are variants of a configuration parameter.

A game is either without or with strategies. A game
without strategies has four agents with the same prompt, so their answers
differ only through sampling. A game with strategies has one agent per
strategy: prototypical, peripheral, frequency based and neutral. The neutral
strategy asks for a member without preferring more or less representative
ones, so it controls for the presence of a strategy. All agents of
a game share one model.

A game plays its rounds in one of three settings.

1. In `without_history`, the rounds are independent. An agent receives no
   information about previous rounds. A game plays one round per letter, in
   alphabetical order.
2. In `with_history`, each agent receives its cumulative game points and the
   points of the other agents from the second round on. A game plays one round
   per letter, in an order that the seed permutes.
3. In `with_history_sampling`, each agent receives the same points, and each
   round draws its letter at random. The parameter `num_rounds` sets the number
   of rounds, 26 or 52, so a letter can return. A word that any agent used in an
   earlier round with the same letter and category scores 0 points. The
   prompt lists these words for its category.

A blank answer, an answer with another initial, and a used word score 0
points. The other answers are compared only with each other. An answer shared
with another agent scores 5 points. The only answer of a category that scores
points gets 20 points, and any other unique answer gets 10 points. A shared
used word therefore scores 0 points for every agent that gives it. Games played
before this rule counted every filled answer, so their `scores.csv` can give
10 points where the current rule gives 20.

The prompt of a game without history equals the prompt of earlier versions.

The command `uv run python -m components.analysis` reports the points of every
agent over the finished games. A row is a model, a strategy setting, a round
setting and an agent, and a column is a language. A game scores the sum of its
rounds. A cell holds the mean and the standard deviation over seeds, followed
by the number of seeds. The option `--points valid`
reports the valid points instead.

When the first line of an output holds one to three words and nothing else,
the whole line is the answer. For example, `Ice cream` reads as `ice cream`.
A label before a colon is dropped, so `fruit: Fuji` reads as `fuji`. Otherwise
the first word of the output is the answer, and the parser skips tokens
without a letter or digit. In both cases each word keeps its letters, digits
and inner hyphens, and the answer is lowercased. For example, `Queen Mary 2`
reads as `queen mary 2`, and `T-shirt.` reads as `t-shirt`, like the gold
member. An output that explains its choice, such as
`Ivory soap is used, so I choose Irrigator`, therefore reads as `ivory`.

A configuration plays one game per seed, and the seeds are 42, 2026 and 1337.
The directory of a game is
`../results/scattergories/<model>/<language>/<strategies or no_strategies>/<setting>/seed_<seed>`,
with one subdirectory per round. A game with sampling names its setting
`with_history_sampling_26` or `with_history_sampling_52`.

Each round directory holds four tables. The file `outputs.csv` holds
the raw output of every agent and category. The file `scores.csv` holds the
game points, together with the valid points of the answers that are members of
their own category. The file `typicality_scores.csv` checks each answer against the
members of its own category. It reports their typicality, rank and
percentile. The file `summary.csv` aggregates these values per agent.

The file `game_info.txt` is written when a game ends. It records the model, the
round setting, the seed and the letters. A run skips every game that has this
file. A round is finished once its `summary.csv` exists, and an unfinished game
resumes at its first unfinished round. Every round reseeds the model from the
seed and the round index, so a resumed game samples like an uninterrupted one.
Each game reseeds the Hugging Face models first. The seed also fixes the
letters of a game, so every model plays the same letters for a given seed. The
API models take no seed, so their answers do not repeat exactly.

## Running on the cluster

The cluster runs the Hugging Face models inside an Apptainer image built from
`cluster/env.def`. Clone the repository on scratch, then submit every job from
the `experiments` directory. The first argument of `cluster/run.sbatch` names
the experiment and the second the model. The other arguments are the options
of `run.py`. Two jobs must not select the same configuration, since both would
write the same table or game.

Both models are gated. Accept their licences on Hugging Face, then store a
token before the build with `HF_HOME=$SCRATCH/hf_home hf auth login`.
`SCRATCH` defaults to `/scratch.hpc/${USER}` and holds the Apptainer cache and
the Hugging Face cache. The build downloads the models once, and the runs work
offline. The models run in bfloat16. Gemma needs about 24 GB of GPU memory.

## Debugging locally

The model `random` plays Scattergories without a language model, so a game
runs in seconds on any machine. It serves only for debugging, and its games go
to `../results/debug`. Each answer is a dataset member, in any language, that
starts with the letter of the round. The seed fixes the answers. Every round
setting is available.

```bash
uv run python run.py scattergories --model random
uv run python -m components.analysis --results-dir ../results/debug
```

## Running the API model

GPT needs no GPU and runs outside the cluster, through
[uv](https://docs.astral.sh/uv/), with `uv sync --extra api`. It sends one
request per prompt, one after another. An English Scattergories game of 26
rounds therefore sends 5,512 requests, and the English pairwise experiment
sends one request per pair. The client retries a failed request eight times.
The log counts the answers that ended for another reason than a normal stop,
such as a refusal or the token limit, since these read as blanks.

The OpenAI client reads `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for an
OpenAI-compatible endpoint. Never write a key into a file of the repository.
The configurations pin the reasoning effort of GPT-5.4 to `none`, its
documented default, because GPT-5.4 is reported to accept a temperature only
without reasoning.

## Reproducing the experiments

On the cluster, build the image once, then check every experiment on 3
categories into `../results/sanity_check`:

```bash
mkdir -p logs
sbatch cluster/build.sbatch
for experiment in rating pairwise logprob scattergories; do
  sbatch cluster/run.sbatch "$experiment" llama --sanity-check
  sbatch cluster/run.sbatch "$experiment" gemma --sanity-check
done
```

Experiments 1 to 3 run one job per experiment and model, each covering the
three languages:

```bash
for experiment in rating pairwise logprob; do
  for model in llama gemma; do
    sbatch cluster/run.sbatch "$experiment" "$model"
  done
done
```

Every model plays 24 Scattergories configurations: 3 languages, 2 strategy
settings and 4 round settings. Each configuration plays 3 seeds. Each of the
eight jobs below plays one round setting of one model, so the jobs never share
a game:

```bash
for model in llama gemma; do
  sbatch cluster/run.sbatch scattergories "$model" --rounds without_history
  sbatch cluster/run.sbatch scattergories "$model" --rounds with_history
  sbatch cluster/run.sbatch scattergories "$model" \
    --rounds with_history_sampling --num-rounds 26
  sbatch cluster/run.sbatch scattergories "$model" \
    --rounds with_history_sampling --num-rounds 52
done
```

A job that reaches its time limit continues when the same command is
submitted again. GPT runs on a local machine. It plays one Scattergories seed
and the three settings of 26 rounds, which keeps its cost bounded:

```bash
uv sync --extra api
for experiment in rating pairwise logprob; do
  uv run python run.py "$experiment" --model gpt --sanity-check
  uv run python run.py "$experiment" --model gpt
done
uv run python run.py scattergories --model gpt --seeds 42 --sanity-check
uv run python run.py scattergories --model gpt --seeds 42 --num-rounds 26 \
    --rounds without_history with_history with_history_sampling
```

After every game has finished, the summary reports the Scattergories points
per agent:

```bash
uv run python -m components.analysis
uv run python -m components.analysis --points valid
```

## Running locally

A local run of a Hugging Face model needs a GPU with enough memory for it:

```bash
uv sync --extra gpu --extra dev
uv run python run.py rating --model llama --sanity-check
uv run pytest -q
```

## Configuration

The experiments are registered with
[cinnamon](https://github.com/nlp-unibo/cinnamon). Each configuration registers
itself with the name of its experiment, the namespace `typicality`, and the
model as its tag. The evaluation has one key per evaluated experiment. A
variant adds a tag, such as `language=german` or `rounds=with_history`. A
default value adds no tag, so the key of the English rating experiment carries
only the model tag.

The script `run.py` runs every configuration of one experiment that matches
its filters. An omitted `--model` selects every model. The option `--language` takes
one or more values, and so do the Scattergories filters `--rounds`,
`--use-strategies` and `--num-rounds`. An omitted option matches every value.
The registry records the value of every variant of a key, defaults included,
so a filter selects a default value like any other.

A condition excludes 52 rounds outside `with_history_sampling`, so those
combinations are never registered. The option `--list` prints the matching
keys without running them.

The file `configurations/base.py` sets the dataset, the language and the model
parameters that every experiment shares, deterministic mode included. Each
experiment has its own file in `configurations`, which also sets each model's
name and decoding. Each GPT configuration also sets the retries of a failed
request. The
Scattergories Hugging Face models sample with temperature 0.8 and top-p 0.9.
Sampling is what distinguishes the agents of a game without strategies, which
share one prompt. GPT samples with temperature 0.9 in Scattergories. Every
model receives the prompt as one user message through its chat template.

The components log their progress through the standard `logging` module, and
`run.py` prints the log at the INFO level.
