#!/bin/bash
#SBATCH --job-name=typicality
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.log

# Runs one experiment with one Hugging Face model, writing under ../results.
# Submit from the experiments directory, after cluster/build.sbatch and the
# download of the model by cluster/download.sbatch. cluster/model.sh submits
# both stages and every experiment of a model:
#
#   sbatch cluster/run.sbatch rating llama --sanity-check  # 3 categories
#   sbatch cluster/run.sbatch rating llama                 # every language
#   sbatch cluster/run.sbatch pairwise gemma --language german
#   sbatch cluster/run.sbatch rating llama --setting yes_no --overwrite
#   sbatch cluster/run.sbatch fill_gap gemma --template generic
#   sbatch cluster/run.sbatch neurons llama
#   sbatch cluster/run.sbatch neuron_perplexity gemma      # after neurons
#   sbatch cluster/run.sbatch scattergories llama --use-strategies true \
#     --rounds with_history
#
# The first argument names the experiment and the second the model. The other
# arguments are the options of run.py, which runs every matching
# configuration.
#
# A finished table or game is skipped and an unfinished one resumes, so a job
# that hits its time limit continues when it is submitted again. The API
# model, gpt, needs no GPU and runs through cluster/gpt.sbatch.
#
# The partition has to be named: the default is `sbuild`, which has no GPU.

set -euo pipefail

EXPERIMENT=${1:?name an experiment: rating, pairwise, fill_gap, scattergories, neurons or neuron_perplexity}
MODEL=${2:?name a model: llama, gemma, qwen, ministral, eurollm or salamandra}
case "$MODEL" in
  llama|gemma|qwen|ministral|eurollm|salamandra) ;;
  *) echo "the cluster runs the open models, not '$MODEL'" >&2; exit 2 ;;
esac

SCRATCH=${SCRATCH:-/scratch.hpc/${USER:-$(id -un)}}
mkdir -p logs ../results

if [ ! -f env.sif ]; then
  echo "missing $PWD/env.sif, run cluster/build.sbatch first" >&2
  exit 2
fi

echo "$(date -Is) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Offline, so a model that download.sbatch did not download fails at once rather
# than downloading on a node that may have no network.
# The parent directory holds the dataset and the results.
apptainer exec --nv --bind "$SCRATCH,$(dirname "$PWD")" \
  --env PYTHONPATH="$PWD" \
  --env PYTHONUNBUFFERED=1 \
  --env HF_HOME="$SCRATCH/hf_home" \
  --env HF_HUB_OFFLINE=1 \
  env.sif python run.py "$EXPERIMENT" --model "$MODEL" "${@:3}"

echo "$(date -Is) done"
