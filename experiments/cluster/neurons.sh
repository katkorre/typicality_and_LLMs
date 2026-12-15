#!/bin/bash
# Runs the neuron analysis and its perplexity check on open models, one model
# after the other. Run from the experiments directory, on a login node, after
# cluster/build.sbatch:
#
#   cluster/neurons.sh                       # qwen ministral eurollm salamandra
#   cluster/neurons.sh ministral salamandra
#
# For each model, the script submits four jobs, each after the success of the
# one before it: the download, the neuron analysis, the perplexity check, and
# the removal of the model. The download of a model waits for the removal of
# the previous one, so one model is on disk at a time. A job that fails or
# reaches its time limit cancels the jobs that wait for it, including those of
# the later models, and the model stays on disk. Running the script again from
# the model that failed resumes its unfinished files. The script prints the job
# ids of every model.
#
# Unlike cluster/model.sh, the script submits no other experiment.

set -euo pipefail

models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(qwen ministral eurollm salamandra)
fi
for model in "${models[@]}"; do
  case "$model" in
    llama|gemma|qwen|ministral|eurollm|salamandra) ;;
    *) echo "the cluster runs the open models, not '$model'" >&2; exit 2 ;;
  esac
done
mkdir -p logs

# `--parsable` prints the job id, followed by `;cluster` on a federation.
submit() {
  sbatch --parsable "$@" | cut -d ';' -f 1
}

after=()
for model in "${models[@]}"; do
  download=$(submit ${after[@]+"${after[@]}"} cluster/download.sbatch "$model")
  neurons=$(submit --dependency="afterok:$download" --kill-on-invalid-dep=yes \
    cluster/run.sbatch neurons "$model")
  perplexity=$(submit --dependency="afterok:$neurons" --kill-on-invalid-dep=yes \
    cluster/run.sbatch neuron_perplexity "$model")
  remove=$(submit --dependency="afterok:$perplexity" --kill-on-invalid-dep=yes \
    cluster/remove.sbatch "$model")
  echo "$model: download $download, neurons $neurons," \
    "perplexity $perplexity, removal $remove"
  after=(--dependency="afterok:$remove" --kill-on-invalid-dep=yes)
done
