# Typicality experiments with LLMs

This repository probes whether instruction models judge category typicality
like humans. Four experiments compare six open models and GPT-5.4 with human
typicality norms in English, German and Spanish. Every model supports the
three languages.

1. **Rating.** A model rates how typical a member is of its category, in
   four settings: from 1 to 7, between 0 and 1, from 1 to 5, and the
   probabilities of yes and no to whether the member is a prototypical
   example.
2. **Pairwise.** A model chooses the more typical of two members of a
   category.
3. **Fill in the gap.** A model receives an incomplete sentence about a
   category, and the log-probability of each member as the completion of the
   gap scores the member.
4. **Scattergories.** Agents that share one model play Scattergories, with or
   without a strategy that favors typical or atypical answers.

An evaluation compares the results of every experiment with the
human norms. An ablation of experiments 1 and 2 asks the German and Spanish
members in English prompts.

| Key | Model | Parameters | GPU memory |
|---|---|---|---|
| `llama` | `meta-llama/Llama-3.1-8B-Instruct` | 8.0B | 16 GB |
| `gemma` | `google/gemma-3-12b-it` | 12.2B | 24 GB |
| `qwen` | `Qwen/Qwen3.5-9B` | 9.7B | 19 GB |
| `ministral` | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | 13.9B | 28 GB |
| `eurollm` | `utter-project/EuroLLM-9B-Instruct-2512` | 9.2B | 18 GB |
| `salamandra` | `BSC-LT/salamandra-7b-instruct` | 7.8B | 16 GB |
| `gpt` | `gpt-5.4`, through the OpenAI API | | |

The GPU memory holds the bfloat16 weights. The scores of experiments 1 and 3
add a float32 copy of the output layer, between 2 and 5 GB.

## Repository layout

| Directory | Content |
|---|---|
| `data` | The dataset of category members and their human typicality, and the Wikipedia articles of the neuron analysis. |
| `experiments` | The [cinnamon](https://github.com/nlp-unibo/cinnamon) project that runs every experiment. |
| `notebooks` | One notebook per experiment, and one for the evaluation. |
| `results` | The outputs, one directory per experiment. |

The `Dockerfile` at the root builds the environment for a GPU server.

The project in `experiments` holds four packages. The package
`configurations` registers one configuration per experiment and one per
model. The package `components` holds the classes that the configurations
build, and `utility` holds the prompts, the dataset loader, the parsers and
the run records. The package `tests` holds one test file per experiment and
one for the evaluation, the models, the utilities and run.py. The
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

The extra `gpu` installs PyTorch and transformers for the open models, and
the extra `api` installs the OpenAI client for GPT. A machine without a GPU
needs only `uv sync`, which runs the random Scattergories model and the
evaluation of existing results.

The open models need an NVIDIA GPU whose driver supports CUDA 13, with the
memory of the table above. Llama and Gemma are gated. Accept their licences
on their Hugging Face pages, then store a token with `uv run hf auth login`. The first run downloads each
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
uv run python run.py rating --setting yes_no --model gemma --sanity-check
uv run python run.py fill_gap --model llama --template generic
uv run python run.py scattergories --model llama --rounds with_history \
    --use-strategies true
uv run python run.py evaluation
uv run python run.py scattergories --model gpt --list
```

The experiments are `rating`, `pairwise`, `fill_gap` and `scattergories`.
The command `evaluation` summarizes the results. The option `--setting`
selects the settings of `rating`, and `--template` the templates of
`fill_gap`. The option `--prompt-language` selects the `native` or the
`english` prompts of `rating` and `pairwise`. An omitted
`--model` or filter selects every value, and a filter that the experiment
lacks is an error. The option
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

### Rating, pairwise and fill in the gap

Each model and language writes into `results/<experiment>/<model>/<language>`.
A setting of `rating` and a template of `fill_gap` add their own directory,
as in `results/rating/likert_5/<model>/<language>`. The file `results.csv`
holds the results, and `metadata.json` holds the run settings: the
parameters, the prompt, the model configuration and the library versions.

1. A rating row copies the dataset row of the member. The settings
   `likert_7`, `likert_5` and `continuous` add the rating and the raw answer.
   A Likert answer must be a single integer of its scale. A continuous answer
   must be a single number between 0 and 1, with a decimal point or a decimal
   comma. The setting `yes_no` adds the probability and the log-probability
   of yes and of no. The log-odds `logp_yes - logp_no` rank the members
   without the saturation of `p_yes / (p_yes + p_no)`.
2. A pairwise row holds the two members of a pair, their dataset rows, the
   winner and the raw answer. Every pair of a category is asked once. The
   configuration `seed` and the dataset rows of the two members draw which
   member is option A, so a resumed run asks every pair in the same order. The
   answer must be the letter A or B.
3. A fill-in-the-gap row copies the dataset row of the member. It adds the
   log-probability of the member as the answer to the template, its number of
   tokens, and the mean log-probability per token. The template `generic`
   states "One example of the category bird is ___.", and `indefinite_prod`
   asks "Name an example of the category bird: ___". The mean corrects for the length of the member,
   since every further token lowers the total. GPT does not run this
   experiment, since its API scores only the first token of an answer.

The parameter `prompt_language` of `rating` and `pairwise` separates the
language of the instructions from the language of the members. With `native`,
the prompt and the category name are in the language of the members. With
`english`, German or Spanish members appear in the English prompt with the
English category name, and the `yes_no` setting scores `Yes` and `No`.

The ablation separates the instructions from the members. The template and the
category name both belong to the instructions and change together. Both prompts show every pair in the same order. The results go to
`results/rating/english_prompt/<setting>/<model>/<language>` and
`results/pairwise/english_prompt/<model>/<language>`.

These experiments do not sample. The open models decode greedily and GPT
answers with temperature 0. The open models also run PyTorch deterministic
algorithms, so a rerun on the same hardware and software repeats every
answer. An answer that cannot be parsed is final and keeps an empty value in
`results.csv`. The evaluation parses the raw answers again.

The `yes_no` and `fill_gap` scores of the open models come from float32
logits, since their bfloat16 output layer would round the logits to a coarse
grid. The whole model must then fit on the GPUs. An answer is scored on the
tokens that follow the chat text, as the model would generate them. The API returns
only the 5 likeliest first answer tokens of GPT, so the less likely of its two
answers is missing for most members.

### Evaluation

The evaluation compares the results of every experiment with the human norms,
for every model and language with results. One configuration evaluates each
experiment, and an experiment without results is skipped with a warning. The
table of each experiment goes to `results/<experiment>/evaluation.csv`.

The evaluations of `rating` and `pairwise` parse every raw answer again and
count four statuses. An `exact` answer consists of a valid value. A
`first_line` answer holds a valid value on its first line only, followed by
other text such as an explanation, which the strict parser rejects. A
`framed` answer holds a valid value inside a frame of its model. A frame is a
regular expression that matches the start of the first line. An `invalid` answer
holds no valid value in any of these forms, so the model made a generation
error, such as a refusal. Every model keeps its exact answers.
The models of the parameter `first_line_models` also keep their first-line
answers. Its default lists Llama and EuroLLM, which follow their answers with
an explanation. Both evaluations also keep the framed answers of the models of
the parameter `answer_frames`. In the rating evaluation, its default lists
only EuroLLM, which answers in Spanish `**Respuesta: 5**`. In the pairwise
evaluation, its default lists only Salamandra, which answers in Spanish
`La respuesta correcta es "B".`, in German `B = <member>`, and in English
sometimes `Answer: B`.

For `rating` and `fill_gap`, the evaluation reports the Pearson and Spearman
correlations with their p-values, for every setting or template. It correlates
the ratings, the log-odds of `yes_no`, and both the total and the mean
log-probability of `fill_gap`. For `rating`, it also reports the bias of the
model on the scale from 0 to 1, per quartile of human typicality. A rating
from 1 to 7 maps to that scale as `(r - 1) / 6`, and a rating from 1 to 5 as
`(r - 1) / 4`. The setting `yes_no` uses `p_yes / (p_yes + p_no)`.
When the API does not return one of the two answers, the evaluation gives it the
probability that the other leaves, `1 - p`. This counts all other tokens as the
missing answer. Dropping these members instead would remove the ones that GPT is
surest of. The file `results.csv` keeps the empty values.

For `pairwise`, a Bradley-Terry model fitted on the winners gives every
member a strength within its category, and the evaluation correlates that
strength with the human norms. It also reports the share of pairs that option
A wins, with the share of pairs in which A is more typical by the human norms.
A gap between the two shows a preference for a position. The score
`bradley_terry` comes from the plain model. The score `bradley_terry_position`
comes from a model that also fits a factor on the odds that option A wins,
reported as `a_advantage`. A preference for a position then does not move the
strengths.

The evaluation `mixed_effects` fits the human typicality on the model score
with one slope per language. It fits every experiment and model with results
in the three languages. It uses the 1 to 7 ratings, the Bradley-Terry
strengths with the position factor, and the total log-probability of the
template `generic`. Both
values are standardized within each language. A likelihood-ratio test
compares the slopes per language with a single shared slope.

One fit covers
every member, with a random intercept per category. Another covers the
members with norms in all three languages. These members fall in 3
categories, too few to estimate a category variance, so this fit uses a fixed
intercept per category.
The table goes to `results/mixed_effects/evaluation.csv`.

The evaluation `per_category` correlates the same scores with the norms
within every category of every model and language. A category counts when at
least 5 of its members have a score and a norm. A category whose scores are
all equal, as when a model gives every member the same rating, has no
correlation. It counts among the categories but not in the statistics of the
correlations.

The correlation of every category goes to
`results/per_category/evaluation_by_category.csv`. The table
`results/per_category/evaluation.csv` has one row per experiment, model and
language. It reports the number of categories, the median, quartiles, minimum
and maximum of their correlations, and the share of categories with
`p < 0.05`.

The evaluation `prompt_language` compares the native and the English prompts of
`rating` and `pairwise`, and writes `results/prompt_language/evaluation.csv`. A
row covers the members of one language with a norm and a score under both
prompts. It reports the Spearman correlation with the norms under each prompt,
and the change from native to English.

The 95% interval of the change comes
from 2000 bootstrap resamples of the members. It does not cover the choice of
the categories or, for `pairwise`, the uncertainty of the strengths. The column
`spearman_between` correlates the two scores, and `same_answer` reports the
share of equal ratings, equal yes or no answers, or equal winners. The invalid
answers are counted per prompt. A run without its native run is skipped with a
warning.

The evaluation `neurons` writes five tables into `results/neurons`. Only the
members with a word frequency count. The table `selection.csv` reports, per
model, seed and language, the correlation of the selected neurons on the
held-out half, each signed by its correlation on the selection half, against
the random sets. The table `overlap.csv` reports the neurons that the sets of
two or three languages share, against the overlap of random sets with as
many neurons per layer. The table `transfer.csv` correlates the neurons of
one language with the norms of another, on all members and on the members of
every language. The table `confound.csv` asks whether the selected neurons
track the norms or the rating that the model is about to give. On the
held-out half, it correlates the neurons with the norms and with the
reference ratings of the model, each also with the other removed, against
the random sets. The table `evaluation.csv` reports, per ablated set and
target language, the Spearman correlation of the ratings, its drop from the
reference, and the z-score of that drop among the random sets and among the
matched sets. For a selected set, the column `range_drop` estimates the part
of the drop that a narrower range of ratings causes alone. It gives the
ratings under ablation to the members in the order of their reference ratings.
The table also reports the perplexity of the articles, its ratio to the
reference and a bootstrap interval of the change in loss per token. The
ratings follow the parse rules of the rating evaluation, with the same defaults of
`first_line_models` and `answer_frames`. The evaluation skips a model without
its activations, with a warning. Run it where the activations lie.

For `scattergories`, the evaluation compares the typicality of the members
that the agents produced with that of the other members with the same initial,
with the rank-biserial correlation. It also reports the share of valid
answers, their mean typicality percentile and the points of the agents. A row
covers all agents of a game, and a game with strategies adds one row per
agent. Every value is averaged over the seeds, and
`evaluation_by_seed.csv` holds the values of every game.

### Scattergories

In each round, every agent answers each category with one word that starts
with the letter of the round. A blank answer, an answer with another initial
and a word already used score 0 points. Among the other answers, a shared
answer scores 5 points and a unique one 10 points. The only scoring answer of
a category scores 20 points. The valid points count only the answers that are
members of their own category.

An accented initial vowel counts as its plain
vowel, so `Águila` starts with A, while `ñ` stays apart from `n`. Some
members carry a sense in brackets or a slash in the dataset, such as
`hook (hanging)` or `mono/s`. Such a member answers to the spellings of the
table `SPELLINGS` in `utility/dataset.py`. The senses of one word in a
category merge into one member with their mean typicality.

A game without strategies has four agents with the same prompt. A game with
strategies has one agent per strategy: prototypical, peripheral, frequency
based and neutral. A game plays one of three round settings.

1. In `without_history`, every round is independent, one per letter.
2. In `with_history`, each agent also sees the points of every agent, and the
   seed orders the letters.
3. In `with_history_sampling`, each round draws its letter, for 26 or 52
   rounds. A word already used with the same letter scores 0.

Every model samples at temperature 0.8, and the open models also with top-p
0.9. A configuration plays the seeds 42, 2026 and 1337, and GPT, which takes
no seed, plays only the first. The games go to
`results/scattergories/<model>/<language>/<strategies>/<rounds>/seed_<seed>`,
one directory per round. The file `metadata.json` of a game holds its settings,
as in the other experiments, with its letters and the prompt templates that it
fills. The games of 24 December 2026 and earlier do not have this file. An
unfinished game whose recorded settings differ raises an error. To play it
again, delete its directory. The command `evaluation` reports the points of the
agents, averaged over the seeds.

### Neuron analysis

The command `neurons` asks which feed-forward neurons of the six open models track
typicality, whether the languages share them, and whether the model needs
them to rate. It adapts the neuron-level analysis of Tang et al. (2024) from
a language to a graded property. One run per model covers three steps, and
writes into `results/neurons/<model>`.

1. Record. The model reads the 1 to 7 rating prompt of every member in every
   language, and the run keeps the inputs of every down projection, the
   neurons, at the last token of the prompt. The prompt names the member
   before the category, so only a later token can combine the two. The run
   also keeps the mean of every neuron over the tokens of the prompts of
   each language, without the first token, which holds outlying activations
   in many models.
2. Select. For each of the seeds 42, 2026 and 1337, a split of the categories
   of each language into two halves selects the neurons on one half. Both the
   neurons and the human norms lose the mean of each category and the linear
   effect of the word frequency, from wordfreq, within the categories. The 1
   percent of the neurons with the largest absolute Spearman correlation with
   the norms form the selected set. Five random sets hold as many neurons
   per layer. Five matched sets do the same, drawn only from the neurons
   whose means, in every language, are no larger than the largest selected
   neuron of their layer. A few neurons of Gemma hold means up to 346, while
   the selected neurons stay below 12, and a random set that holds one of
   them breaks the model. The 52 members that wordfreq does not know take no
   part.
3. Ablate. The run holds every set at the means of the target language while
   the model rates the members of each language again, greedily and in
   batches. It also scores the first 512 tokens of 200 Wikipedia articles
   per language. A run without ablation gives the reference, with the same
   batches, so it does not reuse the results of the rating experiment.

A run per model holds 100 conditions in each of the three languages. The
files of every step are final, so an interrupted run resumes the missing
ones. A sanity check uses the first 3 categories and the first 3 articles.

The experiment `neuron_perplexity` asks where an ablation changes the
perplexity. It keeps the loss of every token of the articles, without
ablation and with each selected set of seed 42. A set is held at every
position, or at every position but the first. It logs
the change of the loss at the first token, at the next 15 and after them.
It needs the selected sets of the neuron analysis:

```bash
sbatch cluster/run.sbatch neuron_perplexity gemma
```

The articles come from `data/wikipedia`, which the module `utility.wikipedia`
samples once, with a network connection:

```bash
uv run python -m utility.wikipedia
```

It draws 20 days from September 2024 to August 2025, and reads the first 500
articles created on each day. The training data of Llama 3.1 ends in December
2023, and that of Gemma 3 in August 2024. The training data of the other four
open models may hold these articles. It keeps the first 200 articles per language created on these
days that hold at least 512 words. Redirects and disambiguation pages do not
count.

Each line of `<language>.jsonl` holds the text of one article with the
URL of its revision. Wikipedia text is licensed under CC BY-SA 4.0, and these
URLs attribute the articles. The Wikimedia API asks every client to name a
contact, which the environment variable `WIKIPEDIA_CONTACT` sets, such as an
email address. The API limits the rate of requests, so the sample waits one
second between requests and longer when the API refuses one.

## Reproducing the paper

The open models run on a Slurm cluster inside an Apptainer image. GPT runs on
a local machine or on the cluster. The scripts in `experiments/cluster` request
the partition `sbuild` for the build, the downloads and the removals, and
`l40s` for the experiments. Another cluster needs its own names in the
`#SBATCH --partition` line of each script.

### Setting up the cluster

The jobs keep the image in `experiments` and the Hugging Face cache under
`$SCRATCH/hf_home`. The scripts set `SCRATCH` to `/scratch.hpc/$USER` when the
cluster does not set it. Set up the cluster once, from a login node:

1. Export `SCRATCH`, since the commands below read it.
2. Install uv and clone the repository on scratch.
3. Accept the licences of Llama and Gemma on their Hugging Face pages.
4. Store a Hugging Face token in the cache that the jobs read.

```bash
export SCRATCH=${SCRATCH:-/scratch.hpc/$USER}
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/katkorre/typicality_and_LLMs.git \
    "$SCRATCH/typicality_and_LLMs"
cd "$SCRATCH/typicality_and_LLMs/experiments"
HF_HOME="$SCRATCH/hf_home" uvx --from huggingface_hub hf auth login
```

Apptainer exists only on the compute nodes, so `hf` runs through uv on the
login node. The download jobs read the token from `$SCRATCH/hf_home`, not from
the default cache in the home directory.

### Building the image

Submit every job from the `experiments` directory. A job writes its log into
`experiments/logs`. The build job builds the image `env.sif` and checks that
the registry holds valid configurations:

```bash
mkdir -p logs
sbatch cluster/build.sbatch
```

The image pins its libraries, so an image built before the neuron analysis
lacks scipy and wordfreq and must be built again. Wait until
`squeue -u "$USER"` no longer lists the job. The log
`logs/build_<job id>.log` then ends with `done`. Every other job stops at once
when `env.sif` is missing.

### Running a sanity check

A sanity check downloads Llama and runs experiment 1 on 3 categories. The
experiment job starts once the download succeeds:

```bash
download=$(sbatch --parsable cluster/download.sbatch llama | cut -d ';' -f 1)
sbatch --dependency="afterok:$download" --kill-on-invalid-dep=yes \
    cluster/run.sbatch rating llama --sanity-check
```

The results go to `results/sanity_check`, and the log of the experiment to
`logs/typicality_<job id>.log`. Llama stays in the cache, so the full run does
not download it again.

### Running the open models

The full run submits one chain of jobs per model:

```bash
after=
for model in llama gemma qwen ministral eurollm salamandra; do
  after=$(cluster/model.sh "$model" ${after:+--after "$after"} | tail -n 1)
done
```

The six models take about 122 GB together, so the script `cluster/model.sh`
holds one model on disk at a time. For one model, it submits three stages of
jobs. A job on the build partition downloads the model into
`$SCRATCH/hf_home`. Then one job per experiment runs the model offline, all
in parallel, except the check `neuron_perplexity`, which waits for the
neuron analysis. Once every experiment job succeeds, a last job removes
the model from the cache, and the next model starts downloading.

A job that fails or reaches its time limit of 24 hours cancels the jobs that
wait for it, including those of the later models. The model stays on disk, and
the end of the job log states the reason. Start the loop again with the list
from that model, such as `for model in qwen ministral eurollm salamandra`. The
unfinished experiments of that model then resume.

The script `cluster/neurons.sh` runs only the neuron analysis and its
perplexity check, with the same chain of one model at a time. Without
arguments, it runs Qwen, Ministral, EuroLLM and Salamandra:

```bash
cluster/neurons.sh
cluster/neurons.sh ministral salamandra
```

After a failure, run it again with the list from the model that failed.

The script `cluster/run.sbatch` also runs one experiment of a downloaded
model, and `cluster/download.sbatch` and `cluster/remove.sbatch` take a model
key alone. Two jobs must not select the same configuration, since both would
write the same results.

### Running the ablation of the prompt language

The script `cluster/model.sh` includes the English prompts, since its jobs
select every value of `prompt_language`. When the other experiments are finished,
the script `cluster/english_prompt.sh` runs only the English prompts, with the
same chain of one model at a time. Without arguments, it runs the six open
models:

```bash
cluster/english_prompt.sh
cluster/english_prompt.sh qwen ministral
```

The answer frames of the evaluation come from the answers to the native prompts.
Compare the invalid answers of both prompts in the evaluation, and read the raw
answers of a model whose number rises.

GPT runs the ablation from the `experiments` directory. The evaluation compares
it only in the settings that also have native results:

```bash
uv run python run.py rating --model gpt --setting likert_7 \
    --language german spanish
uv run python run.py pairwise --model gpt --prompt-language english
uv run python run.py evaluation
```

### Running GPT and the evaluation

The cluster writes the results into the `results` directory of the clone on
scratch. Copy them from the repository root of the local machine, where
`<cluster>` is the login node and `<scratch>` the value of `$SCRATCH`:

```bash
rsync -av <cluster>:<scratch>/typicality_and_LLMs/results/ results/
```

GPT runs from the `experiments` directory, with three settings of 26 rounds to
bound its cost. The evaluation then covers every model:

```bash
for experiment in rating pairwise; do
  uv run python run.py "$experiment" --model gpt
done
uv run python run.py scattergories --model gpt --num-rounds 26 \
    --rounds without_history with_history with_history_sampling
uv run python run.py evaluation
```

GPT can also run on the cluster, before the copy of the results. The script
`cluster/gpt.sbatch` runs one experiment through uv on the partition of the
experiments, without a GPU. It reads the key from the environment of the
submitting shell:

```bash
export OPENAI_API_KEY=...
for experiment in rating pairwise; do
  sbatch cluster/gpt.sbatch "$experiment"
done
sbatch cluster/gpt.sbatch scattergories --num-rounds 26 \
    --rounds without_history with_history with_history_sampling
```

## Configuration

Every experiment is registered with cinnamon in the namespace `typicality`.
The file `configurations/models.py` registers one configuration per model.
It sets the model name, and the batch size, deterministic mode, retries or
concurrent requests.

An open model also names the transformers class that loads it, the options of
its tokenizer and the variables of its chat template. Qwen answers without
its thinking mode. Ministral's default system prompt states the current date,
which its configuration pins to 2025-12-01 so that the prompt does not change.

Each experiment registers one configuration, whose field `model` holds a
model key. The other models are variants of that field, as are the
languages, the settings of experiment 1, the templates of experiment 3 and
the Scattergories settings. A component builds its model only when it has
work left. The file `configurations/base.py` holds the dataset, the language
and the decoding that the experiments share.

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
