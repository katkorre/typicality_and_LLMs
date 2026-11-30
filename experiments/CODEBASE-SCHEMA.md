# Codebase schema

## run.py

`main` calls `setup` and `experiments`, parses the command line, and calls
`prepare` with `--list` or `run_experiment` otherwise. The function `setup`
configures `logging` and calls `Registry.build`. The function `prepare` checks
the options with `models_of`, `as_values` and `Registry.retrieve_variant_values`,
then calls `select_keys`. The
function `run_experiment` calls `prepare` and `Registry.from_key(key).run()`
for every selected key, and returns the components. The notebooks call
`setup`, `prepare` and `run_experiment`.

The function `model_repository` calls
`Registry.retrieve_configuration`, and the cluster scripts `download.sbatch`
and `remove.sbatch` call it. The functions `models_of` and
`select_keys` call `Registry.retrieve_keys` and `model_of`, which calls
`Registry.retrieve_variant_values` and `utility.records.model_tag`. The module
depends on `configurations.base`.

## configurations

The module `base` names the namespace of every key in `NAMESPACE`, and
declares the key of every model, with the open models in `OPEN_MODELS`. Its
class `ExperimentConfig` holds the dataset, the language and the `model`
field, whose variants are the model keys. Its subclass `GenerationConfig` adds the decoding of the experiments
that generate.

The module `models` registers one configuration per model key, bound to
`components.models.HFModel`, `OpenAIModel` or `RandomModel`. The modules
`rating`, `pairwise`, `fill_gap`, `category_check` and `scattergories` each
register one configuration, bound to the component of the experiment. The
`CategoryCheckConfig` of `category_check` subclasses the `RatingConfig` of
`rating`. The
`ScattergoriesConfig` method `model_post_init` adds the condition that limits
`num_rounds` to games with sampling. The modules `evaluation` and `analysis`
register `EvaluationConfig` and `AnalysisConfig`.

## components.rating

`Rating.run` calls `utility.records.check_settings` and `Rating.load`, which
calls `utility.dataset.load_members`. Then it calls `Registry.from_key` on its
model key and `utility.records.record_run`. For every pending member, it calls
`utility.prompts.category_name` and `Rating.ask`. The method `ask` calls the
`answer_logprobs` method of the model in the `yes_no` setting. In the other
settings, it calls the `generate` method of the model and `Rating.parse`,
which calls `utility.parsing.parse_choice` or `utility.parsing.parse_number`.
The module holds `SCALES`, and depends on pandas.

## components.pairwise

`Pairwise.run` calls `utility.records.check_settings`,
`utility.dataset.load_members` and `Pairwise.pairs`. Then it calls
`Registry.from_key` on its model key and `utility.records.record_run`. For
every batch of pairs, it calls `utility.prompts.category_name`, the `generate`
method of the model and `utility.parsing.parse_choice`. The module depends on
pandas.

## components.fill_gap

`FillGap.run` calls `utility.records.check_settings` and
`utility.dataset.load_members`. Then it calls `Registry.from_key` on its model
key and `utility.records.record_run`. For every pending member, it calls
`utility.prompts.category_name`, `utility.prompts.indefinite_article` and the
`completion_logprob` method of the model. The module depends on pandas.

## components.category_check

`CategoryCheck` subclasses `components.rating.Rating`. `CategoryCheck.run`
calls `utility.records.check_settings`, `Rating.load` and
`utility.prompts.category_name`. Then it calls `Registry.from_key` on its
model key and `utility.records.record_run`. For every pending member, it calls
`Rating.ask` once per name. The run ends with `CategoryCheck.summarize`. The
method `summarize` calls `scores`, `same` or `flipped`, and `spearman`. The module depends on
numpy, pandas and scipy.

## components.evaluation

`Evaluation.run` calls `utility.dataset.typicality_column` and
`Evaluation.scores` for the results of every setting, model and language, and
`Evaluation.agreement` for every score. The method `scores` reads
`components.rating.SCALES`. The method `agreement` calls the scipy functions
`pearsonr` and `spearmanr`. The module depends on numpy, pandas and scipy.

## components.analysis

`Analysis.run` calls `Analysis.summarize` and `Analysis.format_cells`. The
method `summarize` reads the `scores.csv` files of every finished game. The module depends on
pandas.

## components.game

`Scattergories.__init__` calls `Registry.retrieve_configuration` on its model
key, to read its name and whether it takes a seed. `Scattergories.run` calls
`Registry.from_key` on its model key. It then calls
`utility.dataset.load_gold`, `Scattergories.letter_sequence` and
`Scattergories.play_game` for every unfinished game.

`Scattergories.play_game` reads back finished rounds through its local
`record` and reseeds the model every round. It calls
`Scattergories.build_agents`, `components.agent.Agent.play`,
`utility.scoring.score_answers` and
`utility.scoring.score_answers_with_typicality`. The module depends on
pandas.

## components.agent

`Agent.play` calls `Agent.build_prompt`, the `generate` method of its model
with the decoding of the game, and `utility.parsing.parse_word`.
`Agent.build_prompt` calls `utility.prompts.category_name`. It reads the
Scattergories tables of `utility.prompts`, whose names start with
`SCATTERGORIES_`, and formats `SCATTERGORIES_PROMPTS`.

## components.models

`HFModel`, `OpenAIModel` and `RandomModel` subclass the abstract `ChatModel`.
`ChatModel` declares `reseed`, `generate`, `answer_logprobs` and
`completion_logprob`. It also
holds `logsumexp`. `HFModel` imports transformers and torch inside its
methods. `OpenAIModel` imports openai inside its constructor. `HFModel.__init__` calls `HFModel.pin_date` and `HFModel.needs_bos`.
`HFModel.generate` calls `HFModel.encode`, which calls `HFModel.chat_text`.

`HFModel.answer_logprobs` calls `HFModel.encode`, `HFModel.answer_ids`,
`HFModel.next_token_logprobs` and `logsumexp`. `HFModel.completion_logprob`
calls `HFModel.encode`, `HFModel.answer_ids` and
`HFModel.next_token_logprobs`. The method `answer_ids` calls
`HFModel.chat_text`. The method
`next_token_logprobs` reads the cached property `HFModel.output_weight`.
`OpenAIModel.generate` calls `OpenAIModel.complete` and
`OpenAIModel.report_stops`. The method `OpenAIModel.answer_logprobs` calls
`OpenAIModel.complete` and `logsumexp`. `RandomModel` reads the dataset with
pandas.

## utility

`dataset.load_gold` calls `dataset.load_members`, which reads the dataset
with pandas. `records.check_settings` and `records.record_run` read and write
`metadata.json`. The function `records.model_settings` calls
`Registry.retrieve_configuration` and `records.model_tag`, and
`records.library_versions` reads the installed versions. The function
`parsing.parse_word` calls `parsing.normalize_word`. The function
`scoring.score_answers_with_typicality` calls `scoring.prepare_gold`, which
calls `scoring.normalize_text`. The module `prompts` holds the category
names with `category_name`, then one section of prompts per experiment:
`RATING_PROMPTS` by setting with `YES_NO_ANSWERS`, `PAIRWISE_PROMPTS`,
`FILL_GAP_PROMPTS` by template with `indefinite_article`, and the tables of
Scattergories.

## tests

`tests/conftest.py` builds the registry once, and holds `FakeModel` and the
fixtures that build a registered experiment with a fake model. The files
`test_rating.py`, `test_pairwise.py`, `test_fill_gap.py`,
`test_category_check.py`, `test_scattergories.py` and `test_evaluation.py`
test one experiment each, and call the `run` method of its component. Every
test states what it checks in its docstring. The
file `test_models.py` tests the models, and compares
`HFModel.answer_logprobs` and `HFModel.completion_logprob` with tiny Llama
and Gemma 3 models when torch is
installed. The file `test_utility.py` tests the dataset loader, the parsers
and the records. The file `test_run.py` builds every key and calls
`run.main`.
