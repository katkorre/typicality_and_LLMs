# Typicality experiments with LLMs

This repository probes whether instruction models judge category typicality
like humans. Four experiments compare Llama 3.1 8B Instruct, Gemma 3 12B
Instruct and GPT-5.4 with human typicality norms in English, German and
Spanish.

1. **Rating.** A model rates how typical a member is of its category, from 1
   to 7.
2. **Pairwise.** A model chooses the more typical of two members of a
   category.
3. **Logprob.** A model answers whether a member is a prototypical example of
   its category, and the probabilities of yes and no score the member.
4. **Scattergories.** Agents that share one model play Scattergories, with or
   without a strategy that favors typical or atypical answers.

A category check measures whether the language of the category name changes
the answers. An evaluation correlates the rating and logprob scores with the
human norms.

## Repository layout

| Directory | Content |
|---|---|
| `data` | The dataset of category members and their human typicality. |
| `experiments` | The [cinnamon](https://github.com/nlp-unibo/cinnamon) project that runs every experiment. |
| `notebooks` | One notebook per experiment, for the category check and for the evaluation. |
| `results` | The outputs, one directory per experiment. |

The `Dockerfile` at the root builds the environment for a GPU server.

The project in `experiments` holds four packages. The package
`configurations` registers one configuration per experiment and one per
model. The package `components` holds the classes that the configurations
build, and `utility` holds the prompts, the dataset loader, the parsers and
the run records. The package `tests` holds one test file per experiment. The
file `experiments/CODEBASE-SCHEMA.md` maps the calls between modules.

## Setup

The project needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer,
which uv installs.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/katkorre/typicality_and_LLMs.git
cd typicality_and_LLMs/experiments
uv sync --extra gpu --extra api
```

The extra `gpu` installs PyTorch and transformers for Llama and Gemma, and
the extra `api` installs the OpenAI client for GPT. A machine without a GPU
needs only `uv sync`, which runs the random Scattergories model and the
evaluation of existing results.

Llama and Gemma need an NVIDIA GPU whose driver supports CUDA 13. They run in
bfloat16, so Llama needs about 16 GB of GPU memory and Gemma about 24 GB.
Both models are gated. Accept their licences on their Hugging Face pages,
then store a token with `uv run hf auth login`. The first run downloads each
model into the Hugging Face cache, which `HF_HOME` can move.

GPT reads its key from the environment variable `OPENAI_API_KEY`, and
`OPENAI_BASE_URL` selects an OpenAI-compatible endpoint. Never write a key
into a file of the repository.

## Running from notebooks

Start Jupyter from the `experiments` directory:

```bash
uv run --with jupyterlab jupyter lab ../notebooks
```

Each notebook sets its parameters in one cell, lists the matching
configurations, runs them and shows the results. A notebook starts with a
sanity check on 3 categories, which writes under `results/sanity_check`. Set
`SANITY_CHECK = False` for the full experiment. The Scattergories notebook
plays the `random` model by default, so it runs on any machine. Open the
notebooks from the `notebooks` folder of the clone, since they locate the
`experiments` folder next to it.

## Running from the command line

The script `run.py` runs, from the `experiments` directory, every
configuration of one experiment that matches its filters:

```bash
uv run python run.py rating --model llama --language german
uv run python run.py logprob --model gemma --sanity-check
uv run python run.py scattergories --model llama --rounds with_history \
    --use-strategies true
uv run python run.py evaluation
uv run python run.py scattergories --model gpt --list
```

The experiments are `rating`, `pairwise`, `logprob`, `scattergories` and
`category_check`. The commands `evaluation` and `analysis` summarize the
results. An omitted `--model` or filter selects every value. The option
`--list` prints the matching configurations without running them. The option
`--sanity-check` uses the first 3 categories and writes under
`results/sanity_check`.

A run that stops resumes where it stopped when started again. A run stops
when its results directory holds results of other settings, unless
`--overwrite` discards them.

## Running with Docker

The `Dockerfile` builds the environment of the experiments, with JupyterLab,
for a machine with an NVIDIA GPU. The image holds no code, since a container
mounts the repository at `/workspace`. The dataset, the code and the results
therefore stay on the host, and an edit needs no rebuild. The host needs the
NVIDIA driver, with CUDA 13 support, and the NVIDIA Container Toolkit. Build
the image from the repository root:

```bash
docker build -t typicality .
```

A container mounts the repository and the Hugging Face cache, which holds the
token of `hf auth login` and the downloaded models. It runs with the user id of
the host, so the results belong to the host user:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
    -v "$PWD":/workspace -v "$HOME/.cache/huggingface":/hf_home \
    -e OPENAI_API_KEY \
    typicality python run.py rating --model llama --sanity-check
```

Any `run.py` command replaces the last line. The option `-e OPENAI_API_KEY`
passes the key of the host shell, and only GPT needs it. Without a stored
token, `-e HF_TOKEN` passes one for the gated models. To run the notebooks,
publish the port of JupyterLab and open the address that it prints:

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" -p 8888:8888 \
    -v "$PWD":/workspace -v "$HOME/.cache/huggingface":/hf_home \
    typicality jupyter lab --ip 0.0.0.0 --no-browser ../notebooks
```

Podman takes the same image and commands with three changes. The option
`--device nvidia.com/gpu=all` replaces `--gpus all`, and `--userns=keep-id`
replaces `--user`. On a host with SELinux, `--security-opt label=disable`
lets the container read the mounted directories.

## Experiments

### Rating, pairwise and logprob

Each model and language writes into `results/<experiment>/<model>/<language>`.
The file `results.csv` holds the results, and `metadata.json` holds the run
settings: the parameters, the prompt, the model configuration and the library
versions.

1. A rating row copies the dataset row of the member and adds the rating and
   the raw answer. The answer must be a single digit from 1 to 7.
2. A pairwise row holds the two members of a pair, their dataset rows, the
   winner and the raw answer. Every pair of a category is asked once, the
   member that comes first in the dataset as option A. The answer must be the
   letter A or B.
3. A logprob row copies the dataset row of the member and adds the
   probability and the log-probability of yes and of no. The log-odds
   `logp_yes - logp_no` rank the members without the saturation of
   `p_yes / (p_yes + p_no)`.

These experiments do not sample. Llama and Gemma decode greedily and GPT
answers with temperature 0. Llama and Gemma also run PyTorch deterministic
algorithms, so a rerun on the same hardware and software repeats every
answer. An answer that cannot be parsed is final and keeps an empty value.

The logprob scores of Llama and Gemma come from float32 logits, since their
bfloat16 output layer would round the logits to a coarse grid. The whole
model must then fit on the GPUs. GPT returns only the 20 likeliest first
answer tokens, so its probability of an answer can be missing.

### Category check

The prompts name each category in their own language, for example `Möbel` for
`furniture`, while the first runs of experiments 1 and 3 named it in English.
The experiment `category_check` asks the rating and logprob prompts with both
names, in German and Spanish. Its `summary.csv` compares the answers over the
members whose name changes.

### Evaluation

The evaluation compares the rating and logprob results with the human norms.
For every model and language, it reports the Pearson and Spearman
correlations with their p-values, on log-odds for logprob. It also reports the
bias of the model on the scale from 0 to 1, per quartile of human typicality.
The table goes to `results/<experiment>/evaluation.csv`.

### Scattergories

In each round, every agent answers each category with one word that starts
with the letter of the round. A blank answer, an answer with another initial
and a word already used score 0 points. Among the other answers, a shared
answer scores 5 points and a unique one 10 points. The only scoring answer of
a category scores 20 points. The valid points count only the answers that are
members of their own category.

A game without strategies has four agents with the same prompt. A game with
strategies has one agent per strategy: prototypical, peripheral, frequency
based and neutral. A game plays one of three round settings.

1. In `without_history`, every round is independent, one per letter.
2. In `with_history`, each agent also sees the points of every agent, and the
   seed orders the letters.
3. In `with_history_sampling`, each round draws its letter, for 26 or 52
   rounds. A word already used with the same letter scores 0.

Every model samples at temperature 0.8, and Llama and Gemma also with top-p
0.9. A configuration plays the seeds 42, 2026 and 1337, and GPT, which takes
no seed, plays only the first. The games go to
`results/scattergories/<model>/<language>/<strategies>/<rounds>/seed_<seed>`,
one directory per round. The command `analysis` reports the points per agent,
averaged over the seeds.

## Reproducing the paper

The cluster runs Llama and Gemma inside an Apptainer image. Clone the
repository on scratch, store a Hugging Face token with
`HF_HOME=$SCRATCH/hf_home hf auth login`, and submit every job from the
`experiments` directory:

```bash
mkdir -p logs
sbatch cluster/build.sbatch
for experiment in rating pairwise logprob category_check; do
  for model in llama gemma; do
    sbatch cluster/run.sbatch "$experiment" "$model"
  done
done
for model in llama gemma; do
  for rounds in without_history with_history; do
    sbatch cluster/run.sbatch scattergories "$model" --rounds "$rounds"
  done
  for num_rounds in 26 52; do
    sbatch cluster/run.sbatch scattergories "$model" \
      --rounds with_history_sampling --num-rounds "$num_rounds"
  done
done
```

The build downloads the models once, and the jobs run offline. Two jobs must
not select the same configuration, since both would write the same results. A
job that reaches its time limit continues when submitted again. GPT runs on a
local machine, with three settings of 26 rounds to bound its cost:

```bash
for experiment in rating pairwise logprob category_check; do
  uv run python run.py "$experiment" --model gpt
done
uv run python run.py scattergories --model gpt --num-rounds 26 \
    --rounds without_history with_history with_history_sampling
uv run python run.py evaluation
uv run python run.py analysis
```

## Configuration

Every experiment is registered with cinnamon in the namespace `typicality`.
The file `configurations/models.py` registers one configuration per model.
It sets the model name, and the batch size, deterministic mode or retries. Each
experiment registers one configuration, whose field `model` holds a model key.
The other models are variants of that field, as are the languages and the
Scattergories settings. A component builds its model only when it has work
left. The file `configurations/base.py` holds the dataset, the language and
the decoding that the experiments share.

## Contributing

Install the development tools and run the checks from `experiments`, as the
continuous integration does:

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

The tests that need PyTorch run only with the extra `gpu`. Every test states
what it checks in its docstring. Keep `experiments/CODEBASE-SCHEMA.md` in line
with the calls between modules. A new experiment needs a component, a
registered configuration, a notebook and a test file. Open a pull request
against `main`, and never commit an API key.

## Citing

TBA.

## License

TBA.
