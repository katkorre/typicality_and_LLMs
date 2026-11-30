# Codebase schema

## run.py

`main` configures `logging`, builds the registry over the project root, and
checks the options of the chosen experiment with `models_of`. It then calls
`select_keys` and `Registry.from_key(key).run()` for every selected key.
`models_of` and `select_keys` call `Registry.retrieve_keys` and
`Registry.retrieve_user_tags`. The function `select_keys` also calls
`Registry.retrieve_variant_values`. The module depends on
`configurations.base`.

## configurations

`base.ExperimentConfig` holds the parameters that every experiment shares,
and `base.NAMESPACE` names the namespace of every key. The modules `rating`,
`pairwise`, `logprob` and `scattergories` each subclass `ExperimentConfig`
once per experiment. They register one subclass per model with
`register_class`, which binds it to the component of the experiment. The
`ScattergoriesConfig` method `model_post_init` adds the condition that limits
`num_rounds` to games with sampling. The module `evaluation` registers
`EvaluationConfig`, which binds `components.evaluation.Evaluation`.

## components.rating

`Rating.run` calls `utility.records.check_settings` and
`utility.dataset.load_members`. Then it instantiates one class of
`components.models.BACKENDS` and calls `utility.records.record_run`. For every
pending member, it calls the `reseed` and `generate` methods of the model,
`utility.prompts.category_name` and `utility.parsing.parse_choice`. The module
depends on pandas.

## components.pairwise

`Pairwise.run` calls `utility.records.check_settings`,
`utility.dataset.load_members` and `pairs`. Then it instantiates one class of
`components.models.BACKENDS` and calls `utility.records.record_run`. For every
batch of pairs, it calls `utility.prompts.category_name`, the `generate`
method of the model and `utility.parsing.parse_choice`. The module depends on
pandas.

## components.logprob

`Logprob.run` calls `utility.records.check_settings` and
`utility.dataset.load_members`. Then it instantiates one class of
`components.models.BACKENDS` and calls `utility.records.record_run`. For every
pending member, it calls `utility.prompts.category_name` and the
`answer_logprobs` method of the model. The module depends on pandas.

## components.evaluation

`Evaluation.run` calls `agreement` for the results of every model and
language. The function `agreement` calls `scores`,
`utility.dataset.typicality_column`, and the scipy functions `pearsonr` and
`spearmanr`. The module depends on pandas and scipy.

## components.game

`load_gold` calls `utility.dataset.load_members` and
`utility.dataset.typicality_column`. `Scattergories.run` instantiates one class
of `components.models.BACKENDS` with the dataset path. It then calls
`load_gold`, `Scattergories.letter_sequence` and `Scattergories.play_game` for
every unfinished game.

`Scattergories.play_game` reads back finished rounds through its local
`record` and reseeds the model every round. It calls `build_agents`,
`components.agent.Agent.play`, `utility.scoring.score_answers` and
`utility.scoring.score_answers_with_typicality`. The module depends on
pandas.

## components.agent

`Agent.play` calls `Agent.build_prompt`, the `generate` method of its model,
and `utility.parsing.parse_word`. `Agent.build_prompt` calls
`utility.prompts.category_name`. It reads `STRATEGY_HEADER`, `STRATEGIES`,
`SCORES` and `USED_WORDS`, then calls `utility.prompts.build_prompt`.
`components.game.build_agents` reads `utility.prompts.STRATEGIES`.

## components.analysis

`main` calls `summarize`, which reads the `scores.csv` files of every finished
game. The module depends on pandas.

## components.models

`HFModel`, `OpenAIModel` and `RandomModel` subclass the abstract `ChatModel`.
`ChatModel` declares `reseed`, `generate` and `answer_logprobs`. `HFModel`
imports transformers and torch inside its methods, and `OpenAIModel` imports
openai. `HFModel.__init__` calls `needs_bos`. `HFModel.generate` calls
`HFModel.encode`.

`HFModel.answer_logprobs` calls `HFModel.encode`,
`HFModel.next_token_logprobs` and `logsumexp`. The method
`next_token_logprobs` reads the cached property `HFModel.output_weight`.
`OpenAIModel.generate` calls `OpenAIModel.complete` and `report_stops`. The
method `OpenAIModel.answer_logprobs` calls `OpenAIModel.complete` and
`logsumexp`. `RandomModel` reads the dataset with pandas.

## utility

`dataset.load_members` reads the dataset with pandas. `records.check_settings`
and `records.record_run` read and write `metadata.json`, and
`records.library_versions` reads the installed versions. The function
`parsing.parse_word` calls `parsing.normalize_word`. The function
`scoring.score_answers_with_typicality` calls `scoring.prepare_gold`, which
calls `scoring.normalize_text`. The module `prompts` holds the prompts of every
experiment and `category_name`.

## tests

`tests/conftest.py` holds `FakeModel` and the fixtures of experiments 1 to 3.
The files `test_rating.py`, `test_pairwise.py`, `test_logprob.py`,
`test_scattergories.py` and `test_evaluation.py` test one experiment each, and
call the `run` method of its component. The file `test_models.py` tests the
backends, and compares `HFModel.answer_logprobs` with tiny Llama and Gemma 3
models when torch is installed. The file `test_utility.py` tests the dataset
loader, the parsers and the records. The file `test_run.py` builds every key
and calls `run.main`.
