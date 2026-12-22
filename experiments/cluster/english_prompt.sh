#!/bin/bash
# Runs the ablation of the prompt language on open models, one model after the
# other: rating and pairwise on the German and Spanish members, with English
# prompts and category names. Run from the experiments directory, on a login
# node, after cluster/build.sbatch:
#
#   cluster/english_prompt.sh                # the six open models
#   cluster/english_prompt.sh qwen ministral
#
# For each model, the script submits the download, then one job per experiment,
# in parallel, and the removal of the model once both succeed. The download of
# a model waits for the removal of the previous one, so one model is on disk at
# a time. A job that fails or reaches its time limit cancels the jobs that wait
# for it, including those of the later models, and the model stays on disk.
# Running the script again from the model that failed resumes its unfinished
# files. The script prints the job ids of every model.
#
# cluster/model.sh also runs this ablation, as part of rating and pairwise. The
# two scripts must not run the same model at once.

set -euo pipefail

models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(llama gemma qwen ministral eurollm salamandra)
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
  after_download=(--dependency="afterok:$download" --kill-on-invalid-dep=yes)
  rating=$(submit "${after_download[@]}" cluster/run.sbatch rating "$model" \
    --prompt-language english)
  pairwise=$(submit "${after_download[@]}" cluster/run.sbatch pairwise "$model" \
    --prompt-language english)
  remove=$(submit --dependency="afterok:$rating:$pairwise" \
    --kill-on-invalid-dep=yes cluster/remove.sbatch "$model")
  echo "$model: download $download, rating $rating, pairwise $pairwise," \
    "removal $remove"
  after=(--dependency="afterok:$remove" --kill-on-invalid-dep=yes)
done
