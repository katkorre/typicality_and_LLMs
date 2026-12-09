#!/bin/bash
#SBATCH --job-name=typicality-gpt
#SBATCH --partition=l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.log

# Runs one experiment with GPT, writing under ../results. Submit from the
# experiments directory, with OPENAI_API_KEY exported in the submitting shell:
#
#   sbatch cluster/gpt.sbatch pairwise --sanity-check  # 3 categories
#   sbatch cluster/gpt.sbatch pairwise --language german
#   sbatch cluster/gpt.sbatch scattergories --num-rounds 26 --rounds with_history
#
# The first argument names the experiment. The other arguments are the options
# of run.py, which runs every matching configuration. GPT does not run
# fill_gap.
#
# The job runs on the partition of the experiments without a GPU, since GPT
# needs only network access. The Apptainer image holds no OpenAI client, so
# the job runs through uv. sbatch passes the environment of the submitting
# shell, including the key and the path of uv. The key thus never enters a
# file. A job that stops resumes when it is submitted again.

set -euo pipefail

EXPERIMENT=${1:?name an experiment: rating, pairwise or scattergories}
: "${OPENAI_API_KEY:?export OPENAI_API_KEY before submitting}"
mkdir -p logs ../results

echo "$(date -Is) on $(hostname)"
uv sync --locked --extra api
PYTHONUNBUFFERED=1 uv run --no-sync python run.py "$EXPERIMENT" --model gpt "${@:2}"

echo "$(date -Is) done"
