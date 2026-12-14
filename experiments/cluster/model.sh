#!/bin/bash
# Runs one open model on every experiment, then removes it from the cache.
# Run from the experiments directory, on a login node, after
# cluster/build.sbatch:
#
#   cluster/model.sh qwen
#   cluster/model.sh ministral --after 123456
#
# The script submits three stages of jobs. The download job fetches the
# model. Once it succeeds, one job per experiment runs, in parallel, except
# neuron_perplexity, which waits for the neuron analysis. Once every
# experiment job succeeds, the removal job deletes the model. A job that fails
# or reaches its time limit cancels the jobs that wait for it, so the model
# stays on disk. Running this script again then resumes the unfinished
# experiments, downloads nothing that is cached, and removes the model at the
# end. The script prints the job ids on standard error, and the id of the
# removal alone on standard output.
#
# `--after JOBID` starts the download only after that job succeeds, such as
# the removal of the previous model. A chain of models therefore holds one
# model on disk at a time:
#
#   after=
#   for model in llama gemma qwen ministral eurollm salamandra; do
#     after=$(cluster/model.sh "$model" ${after:+--after "$after"} | tail -n 1)
#   done
#
# A failed job also cancels the later models of the chain. Start the loop
# again from the model that failed. Two scripts must not run the same model at
# once, since both would write the same results.

set -euo pipefail

MODEL=${1:?name a model: llama, gemma, qwen, ministral, eurollm or salamandra}
case "$MODEL" in
  llama|gemma|qwen|ministral|eurollm|salamandra) ;;
  *) echo "the cluster runs the open models, not '$MODEL'" >&2; exit 2 ;;
esac
AFTER=()
if [ $# -gt 1 ]; then
  if [ "$2" != "--after" ] || [ -z "${3:-}" ]; then
    echo "usage: cluster/model.sh MODEL [--after JOBID]" >&2
    exit 2
  fi
  AFTER=(--dependency="afterok:$3" --kill-on-invalid-dep=yes)
fi
mkdir -p logs

# `--parsable` prints the job id, followed by `;cluster` on a federation.
submit() {
  sbatch --parsable "$@" | cut -d ';' -f 1
}

download=$(submit ${AFTER[@]+"${AFTER[@]}"} cluster/download.sbatch "$MODEL")
echo "download $download" >&2

after_download=(--dependency="afterok:$download" --kill-on-invalid-dep=yes)
jobs=()
for experiment in rating pairwise fill_gap; do
  jobs+=("$(submit "${after_download[@]}" cluster/run.sbatch "$experiment" "$MODEL")")
done
for rounds in without_history with_history; do
  jobs+=("$(submit "${after_download[@]}" cluster/run.sbatch scattergories "$MODEL" \
    --rounds "$rounds")")
done
for num_rounds in 26 52; do
  jobs+=("$(submit "${after_download[@]}" cluster/run.sbatch scattergories "$MODEL" \
    --rounds with_history_sampling --num-rounds "$num_rounds")")
done
neurons=$(submit "${after_download[@]}" cluster/run.sbatch neurons "$MODEL")
# The perplexity check ablates the sets that the neuron analysis selects.
jobs+=("$neurons" "$(submit --dependency="afterok:$neurons" --kill-on-invalid-dep=yes \
  cluster/run.sbatch neuron_perplexity "$MODEL")")
echo "experiments ${jobs[*]}" >&2

remove=$(submit --dependency="afterok:$(IFS=:; echo "${jobs[*]}")" \
  --kill-on-invalid-dep=yes cluster/remove.sbatch "$MODEL")
echo "removal $remove" >&2
echo "$remove"
