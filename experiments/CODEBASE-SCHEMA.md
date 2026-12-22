# Codebase schema

## run.py

The cinnamon decorator `setup` builds the registry over the working directory
before every call of `main`, and calls `main` when run.py is the script being
run. `main` calls `configure_logging` and `experiments`, parses the command
line, and calls `prepare` with `--list` or `run_experiment` otherwise. The
function `build_registry` calls `configure_logging` and `Registry.build`. The
function `prepare` checks
the options with `models_of`, `as_values` and `Registry.retrieve_variant_values`,
then calls `select_keys`. The
function `run_experiment` calls `prepare` and `Registry.from_key(key).run()`
for every selected key, and returns the components. The notebooks call
`build_registry`, `prepare` and `run_experiment`.

The function `model_repository` calls
`Registry.retrieve_configuration`, and the cluster scripts `download.sbatch`
and `remove.sbatch` call it. The function `models_of` calls
`Registry.retrieve_keys` and `model_of`, which calls
`Registry.retrieve_variant_values` and `utility.records.model_tag`. The
function `select_keys` calls `Registry.retrieve_keys` with variant values, and
`Registry.retrieve_variant_values` to read the values of each filter. The module
depends on `configurations.base`.

## configurations

The module `base` declares the cinnamon `Namespace` of every key in
`NAMESPACE`, and every key with `NAMESPACE.key`: one per model, with the open
models in `OPEN_MODELS`, and one per experiment and evaluation, the neuron
analysis included. Every module
registers its configurations with these keys. Its
class `ExperimentConfig` holds the dataset, the language and the `model`
field, whose variants are the model keys. Its subclass `GenerationConfig` adds the decoding of the experiments
that generate. `PromptLanguageConfig` subclasses it for `rating` and `pairwise`,
with the field `prompt_language`. Its method `default` adds the condition that
excludes an English prompt with English members.

The module `models` registers one configuration per model key, bound to
`components.models.HFModel`, `OpenAIModel` or `RandomModel`. The modules
`rating`, `pairwise`, `fill_gap`, `scattergories` and `neurons` each
register one configuration, bound to the component of the experiment. The
`ScattergoriesConfig` method `default` adds the condition that limits
`num_rounds` to games with sampling. The module `evaluation` registers one
key named `evaluation` per experiment, tagged with the experiment, one
tagged `mixed_effects`, one tagged `per_category`,
`PromptLanguageEvaluationConfig` one tagged `prompt_language`, and
`NeuronEvaluationConfig` one tagged `neurons`. `CorrelationConfig` registers the key of `fill_gap`
through a class method. Its subclass `ParsedCorrelationConfig` registers the
key of `rating`, and `PairwiseEvaluationConfig` subclasses it.
`ScattergoriesEvaluationConfig` and `SelectedScoresConfig` subclass
`EvaluationConfig`, and `MixedEffectsConfig` and `CategoryEvaluationConfig`
subclass `SelectedScoresConfig`. Its field `evaluations` holds the keys of the
rating, pairwise and fill_gap evaluations.

## components.rating

`Rating.__init__` calls `utility.records.prompt_root` and
`utility.records.run_dir`. `Rating.run` calls `utility.records.check_settings` and `Rating.load`, which
calls `utility.dataset.load_members`. Then it calls `Registry.from_key` on its
model key and `utility.records.record_run`. For every pending member, it calls
`utility.prompts.category_name` and `Rating.ask`. The method `ask` calls the
`answer_logprobs` method of the model in the `yes_no` setting. In the other
settings, it calls the `generate` method of the model and `parse_rating`,
which calls `utility.parsing.parse_choice` or `utility.parsing.parse_number`.
The module holds `SCALES`, and depends on pandas.

## components.pairwise

`Pairwise.__init__` calls `utility.records.prompt_root` and
`utility.records.run_dir`. `Pairwise.run` calls `utility.records.check_settings`,
`utility.dataset.load_members` and `Pairwise.pairs`, which seeds one
`random.Random` per pair. Then it calls
`Registry.from_key` on its model key and `utility.records.record_run`. For
every batch of pairs, it calls `utility.prompts.category_name`, the `generate`
method of the model and `utility.parsing.parse_choice`. The module depends on
pandas.

## components.fill_gap

`FillGap.run` calls `utility.records.check_settings` and
`utility.dataset.load_members`. Then it calls `Registry.from_key` on its model
key and `utility.records.record_run`. For every pending member, it calls
`utility.prompts.category_name` and the
`completion_logprob` method of the model. The module depends on pandas.

## components.evaluation

`Evaluation.run` calls the `evaluate` method of its subclass.
`CorrelationEvaluation` subclasses `Evaluation`. Its method `evaluate` calls
the `members` method of its subclass and `agreement` for every entry, and
`agreement` calls the scipy functions `pearsonr` and `spearmanr`. The
function `reparse` calls `utility.parsing.parse_answer` for every raw answer.
`RatingEvaluation` subclasses `CorrelationEvaluation`, and `FillGapEvaluation`
subclasses `RatingEvaluation`. `RatingEvaluation.members` calls `reparse` with
`components.rating.parse_rating` in the settings of
`components.rating.SCALES`, `utility.dataset.typicality_column`, and the
`scores` method of its class for the results of every setting, model and
language. `RatingEvaluation.scores` reads `components.rating.SCALES`.

`PairwiseEvaluation` subclasses `CorrelationEvaluation`. Its method
`members` calls `reparse` with `utility.parsing.parse_choice` and
`components.pairwise.CHOICES`, `utility.dataset.load_members`,
`utility.dataset.typicality_column`, and `PairwiseEvaluation.strengths` without
and with the position advantage. The method `strengths` calls
`bradley_terry`.

`MixedEffectsEvaluation` subclasses `Evaluation`. Its method `evaluate` calls
`selected_scores`, and `mixed_effects` for every model, on all members and on
the shared ones. The function `selected_scores` calls `Registry.from_keys` on
the `evaluations` and their `members` methods. The function `mixed_effects`
calls the statsmodels functions `mixedlm` and `ols`, and the scipy function
`chi2.sf`. `CategoryEvaluation` subclasses `Evaluation`. Its method `evaluate`
calls `selected_scores` and the scipy function `spearmanr` for every
category.

`PromptLanguageEvaluation` subclasses `Evaluation`. Its method `evaluate` calls
`Registry.from_keys` on the rating and pairwise evaluations, points their
directory at the runs of each prompt with `utility.records.prompt_root`, and
calls their `members` methods. It then calls `PromptLanguageEvaluation.answers`,
`spearman_change` and the scipy function `spearmanr`. The function
`spearman_change` calls the scipy functions `spearmanr` and `rankdata`.

`NeuronEvaluation` subclasses `Evaluation` and writes five tables in `run`,
which calls `NeuronEvaluation.tables`. The method `tables` calls
`components.neurons.load_recording`, and `selection_row`, `overlap_rows`,
`transfer_rows`, `confound_row` and `ablation_rows`. The first four call
`aligned_correlation` or `expected_overlap`, and `aligned_correlation` calls
`components.neurons.correlations`. The method `tables` passes
`confound_row` the reference ratings of `reference_ratings`. Both it and
`ablation_rows` read ratings through `ratings`, which calls `reparse` with
`components.rating.parse_rating`. The method `ablation_rows` also calls
the scipy function `spearmanr`, `bootstrap_interval` and `range_drop`, which
calls `spearmanr`.

`ScattergoriesEvaluation` subclasses `Evaluation`. Its method `evaluate` calls
`utility.dataset.load_gold` once per language, and `game_answers`,
`game_points` and `game_row` for every finished game. The method `game_row`
calls `utility.scoring.initial` and `rank_biserial`, which calls the scipy function
`mannwhitneyu`. The module depends on cinnamon, numpy, pandas, scipy and
statsmodels.

## components.neurons

`Neurons.run` calls `utility.records.check_settings` on every recorded run of
its model. It then calls `Neurons.record` per language and
`Neurons.conditions`. The method `record` calls
`utility.dataset.load_members`, `Neurons.prompt` and the `ffn_activations`
method of the model. `Neurons.prompt` calls `utility.prompts.category_name`.
`Neurons.language_model` builds the model once with `Registry.from_key`, and
calls `utility.records.record_run`.

The method `conditions` calls `Neurons.select`, which calls
`load_recording`, `split_categories`, `correlations` and `random_sets`, and
`Neurons.matched`, which calls `random_sets` with the magnitude of every
neuron. For
every condition and language, `run` calls the `ablate` method of the model,
`Neurons.rate` and `Neurons.perplexity`. `Neurons.rate` calls the `generate`
method of the model and `components.rating.parse_rating`.
`Neurons.perplexity` calls `utility.wikipedia.load_articles` and the
`text_nll` method of the model.

`PerplexityCheck.run` builds the model with `Registry.from_key` and calls
`utility.wikipedia.load_articles`, and the `token_nll` and `ablate` methods
of the model.

The function `load_recording` calls `frequency`, which calls the wordfreq
function `zipf_frequency` and reads `utility.dataset.SPELLINGS`. The
function `correlations` calls `residualize` and the scipy function
`rankdata`. The module depends on numpy, pandas, scipy and wordfreq.

## components.scattergories

`Scattergories.__init__` calls `Registry.retrieve_configuration` on its model
key, to read its name and whether it takes a seed. `Scattergories.run` calls
`Registry.from_key` on its model key. It then calls
`utility.dataset.load_gold`, `Scattergories.letter_sequence` and
`Scattergories.play_game` for every unfinished game.

`Scattergories.play_game` reads back finished rounds through its local
`record`, which calls `utility.scoring.initial`, and reseeds the model every
round. It calls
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
`HFModel.ffn_activations` and `HFModel.ablate` read the cached property
`HFModel.ffn_layers` and hook its down projections. `ffn_activations` calls
`HFModel.encode`. `HFModel.text_nll` calls `HFModel.token_nll`, which reads
`HFModel.output_weight`.
`OpenAIModel.generate` calls `OpenAIModel.complete` and
`OpenAIModel.report_stops`. The method `OpenAIModel.answer_logprobs` calls
`OpenAIModel.complete` and `logsumexp`. `RandomModel` reads the dataset with
pandas, and `RandomModel.generate` calls `utility.scoring.initial`.

## utility

`dataset.load_gold` calls `dataset.load_members`, which reads the dataset
with pandas, and `scoring.normalize_text`, and reads `dataset.SPELLINGS`. `records.check_settings` and `records.record_run` read and write
`metadata.json`. The function `records.check_settings` checks a recorded run against the
results file that it receives, or against any recorded run without one. The function `records.model_settings` calls
`Registry.retrieve_configuration` and `records.model_tag`, and
`records.library_versions` reads the installed versions. The function
`parsing.parse_word` calls `parsing.normalize_word`, and `parsing.parse_answer`
calls the parser that it receives. The function
`scoring.score_answers` calls `scoring.normalize_text` and `scoring.initial`.
The function `scoring.score_answers_with_typicality` calls
`scoring.prepare_gold`, `scoring.normalize_text` and `scoring.initial`. The
function `prepare_gold` calls `scoring.normalize_text`. The function `wikipedia.sample` calls
`wikipedia.created`, `wikipedia.long_pages` and `wikipedia.article`, which
call `wikipedia.api`, and `wikipedia.main` writes the samples. The module `prompts` holds the category
names with `category_name`, then one section of prompts per experiment:
`RATING_PROMPTS` by setting with `YES_NO_ANSWERS`, `PAIRWISE_PROMPTS`,
`FILL_GAP_PROMPTS` by template, and the tables of
Scattergories.

## tests

`tests/conftest.py` builds the registry once, and holds `FakeModel` and the
fixtures that build a registered experiment with a fake model. The files
`test_rating.py`, `test_pairwise.py`, `test_fill_gap.py` and
`test_scattergories.py` test one experiment each,
and call the `run` method of its component. The file `test_evaluation.py`
tests the evaluation of the four experiments. Every test states what it checks
in its docstring. The
file `test_models.py` tests the models, and compares
`HFModel.answer_logprobs` and `HFModel.completion_logprob` with tiny Llama
and Gemma 3 models when torch is
installed. The file `test_utility.py` tests the dataset loader, the parsers,
the records and the Wikipedia sample. The file `test_neurons.py` tests the
selection, a run of `Neurons` and of `PerplexityCheck` with a fake model and
its evaluation, and the neuron hooks and `HFModel.text_nll` with tiny Llama,
Gemma 3, Qwen3.5 and Ministral 3 models when
torch is installed. The file `test_run.py` builds every key and calls
`run.main`.
