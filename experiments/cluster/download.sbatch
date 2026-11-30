#!/bin/bash
#SBATCH --job-name=typicality-download
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=sbuild
#SBATCH --output=logs/download_%j.log

# Downloads one open model into $SCRATCH/hf_home, where run.sbatch reads it
# offline. cluster/model.sh submits this job, after cluster/build.sbatch:
#
#   sbatch cluster/download.sbatch qwen
#
# The argument is a model key, and the repository is the model_name of its
# configuration in configurations/models.py. A model already in the cache
# downloads only its missing files. Llama and Gemma are gated. Accept their
# licences on the Hugging Face website, then store a token once with
# `hf auth login`, run with HF_HOME=$SCRATCH/hf_home so the token lands where
# this job reads it.

set -euo pipefail

MODEL=${1:?name a model: llama, gemma, qwen, ministral, eurollm or salamandra}
SCRATCH=${SCRATCH:-/scratch.hpc/${USER:-$(id -un)}}
HF_HOME="$SCRATCH/hf_home"
mkdir -p logs "$HF_HOME/hub"

if [ ! -f env.sif ]; then
  echo "missing $PWD/env.sif, run cluster/build.sbatch first" >&2
  exit 2
fi

REPO=$(apptainer exec --bind "$SCRATCH" --env PYTHONPATH="$PWD" env.sif \
  python -c "
import logging, sys
from pathlib import Path
logging.disable(logging.CRITICAL)
from cinnamon.registry import Registry
import run
Registry.build(directory=Path('.').resolve())
print(run.model_repository(sys.argv[1]))" "$MODEL")
echo "$(date -Is) downloading $REPO for $MODEL"

CACHE="models--${REPO//\//--}"

# Scratch is slow under small writes, and a download writes in small pieces,
# so a model not yet in the cache goes to a per-job directory on the node's
# own disk when that disk has room for the largest model, about 28 GB. The
# finished model then moves to scratch in one step, so the cache never holds
# half of it. A model already in the cache, or a node without room, downloads
# on scratch directly, where the download fetches only the missing files.
LOCAL="${TMPDIR:-/tmp}/${USER:-$(id -un)}-typicality-download-${SLURM_JOB_ID:-$$}"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
free_gb=$(df -Pk "$LOCAL" | awk 'NR==2 { print int($4 / 1048576) }')
echo "local disk has $free_gb GB free"
if [ ! -e "$HF_HOME/hub/$CACHE" ] && [ "$free_gb" -ge 40 ]; then
  DOWNLOAD="$LOCAL/hf_home"
  mkdir -p "$DOWNLOAD"
  if [ -f "$HF_HOME/token" ]; then cp "$HF_HOME/token" "$DOWNLOAD/token"; fi
else
  DOWNLOAD="$HF_HOME"
fi

# The patterns skip Llama's `original/` directory and Ministral's
# `consolidated.safetensors`, second copies of the weights that transformers
# never reads. They keep the `chat_template.jinja` files of Qwen, Ministral
# and EuroLLM. Xet is disabled because a Xet download can keep the weights in
# a blob store that every repository of the cache shares, outside the
# directory of the model that this job moves and that remove.sbatch deletes.
apptainer exec --bind "$SCRATCH" --bind "$LOCAL" \
  --env HF_HOME="$DOWNLOAD" --env HF_HUB_DISABLE_XET=1 \
  env.sif python -c "
import sys
from huggingface_hub import snapshot_download
patterns = ['*.json', '*.jinja', 'tokenizer*', 'model*.safetensors']
print(snapshot_download(sys.argv[1], allow_patterns=patterns))" "$REPO"

# `-a` keeps the symlinks of the cache, which are relative to it.
if [ "$DOWNLOAD" != "$HF_HOME" ]; then
  echo "moving $REPO to scratch"
  rm -rf -- "${HF_HOME:?}/hub/$CACHE.partial"
  cp -a "$DOWNLOAD/hub/$CACHE" "$HF_HOME/hub/$CACHE.partial"
  mv -T "$HF_HOME/hub/$CACHE.partial" "$HF_HOME/hub/$CACHE"
fi

# A link of the cache that points outside the model directory breaks once the
# local disk is cleared. Fail here, before an experiment loads the model.
broken=$(find -L "$HF_HOME/hub/$CACHE" -type l)
if [ -n "$broken" ]; then
  echo "broken links in $HF_HOME/hub/$CACHE:" >&2
  echo "$broken" >&2
  exit 1
fi

echo "$(date -Is) done"
