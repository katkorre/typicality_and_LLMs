#!/bin/bash
#SBATCH --job-name=typicality-remove
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --partition=sbuild
#SBATCH --output=logs/remove_%j.log

# Removes one open model from $SCRATCH/hf_home, to free the disk for the next
# model. cluster/model.sh submits this job once every experiment of the model
# has ended without error:
#
#   sbatch cluster/remove.sbatch qwen
#
# The argument is a model key, as for cluster/download.sbatch. Only the files
# of that model's repository are removed. The token, the other models and the
# results stay.

set -euo pipefail

MODEL=${1:?name a model: llama, gemma, qwen, ministral, eurollm or salamandra}
SCRATCH=${SCRATCH:-/scratch.hpc/${USER:-$(id -un)}}
HF_HOME="$SCRATCH/hf_home"

if [ ! -f env.sif ]; then
  echo "missing $PWD/env.sif, run cluster/build.sbatch first" >&2
  exit 2
fi

# huggingface_hub deletes the files of the repository, including those of a
# blob store that the cache shares, and keeps the files of other repositories.
apptainer exec --bind "$SCRATCH" --env PYTHONPATH="$PWD" \
  --env HF_HOME="$HF_HOME" env.sif python -c "
import logging, sys
from pathlib import Path
logging.disable(logging.CRITICAL)
from cinnamon.registry import Registry
from huggingface_hub import scan_cache_dir
import run
Registry.build(directory=Path('.').resolve())
repo = run.model_repository(sys.argv[1])
cache = scan_cache_dir()
found = [r for r in cache.repos if r.repo_type == 'model' and r.repo_id == repo]
if not found:
    print(f'{repo} is not in the cache, nothing to remove')
    sys.exit()
revisions = [revision.commit_hash for revision in found[0].revisions]
strategy = cache.delete_revisions(*revisions)
print(f'removing {repo}, {strategy.expected_freed_size_str}')
strategy.execute()" "$MODEL"
echo "$(date -Is) done"
