#!/bin/bash
#SBATCH --job-name=typicality-build
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=sbuild
#SBATCH --output=logs/build_%j.log

# Builds the image and checks the registry. `apptainer` exists only on
# compute nodes, so both run here and not on a login node. Submit from the
# directory that holds this project:
#
#   mkdir -p logs && sbatch cluster/build.sbatch
#
# The models are downloaded one at a time by cluster/model.sh, which runs a
# model on every experiment and then removes it.

set -euo pipefail

SCRATCH=${SCRATCH:-/scratch.hpc/${USER:-$(id -un)}}

# Remove stale Apptainer layers and abandoned build directories. Do not run
# this job alongside another image build that uses the same scratch path.
echo "clearing Apptainer cache under $SCRATCH"
rm -rf -- "$SCRATCH/apptainer_cache" "$SCRATCH/apptainer_tmp"

# Scratch is slow under small writes, and the build writes in small pieces,
# so it goes to a per-job directory on the node's own disk when that disk has
# room for it. Without room it falls back to scratch, where slow beats running
# out of room.
LOCAL="${TMPDIR:-/tmp}/${USER:-$(id -un)}-typicality-build-${SLURM_JOB_ID:-$$}"
SCRATCH_TMP="$SCRATCH/apptainer_tmp/${SLURM_JOB_ID:-$$}"
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL" "$SCRATCH_TMP"' EXIT

free_gb() {
  df -Pk "$LOCAL" | awk 'NR==2 { print int($4 / 1048576) }'
}

# The layers take about 4 GB and the unpacked image about 10 GB.
echo "local disk has $(free_gb) GB free"
if [ "$(free_gb)" -ge 20 ]; then
  export APPTAINER_CACHEDIR="$LOCAL/apptainer_cache"
  export APPTAINER_TMPDIR="$LOCAL/apptainer_tmp"
else
  echo "under 20 GB, building on scratch instead (slow)" >&2
  export APPTAINER_CACHEDIR="$SCRATCH/apptainer_cache"
  export APPTAINER_TMPDIR="$SCRATCH_TMP"
fi
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

# `--ignore-fakeroot-command` is required. The user is not in /etc/subuid, so
# apptainer injects a host `libfakeroot.so` built against GLIBC 2.38 into an
# Ubuntu 22.04 image with 2.35, and `%post` dies before its first line.
echo "building env.sif"
apptainer build --ignore-fakeroot-command --force env.sif cluster/env.def

echo "checking the registry"
apptainer exec --bind "$SCRATCH" --env PYTHONPATH="$PWD" env.sif python -c "
from pathlib import Path
from cinnamon.registry import Registry
valid, invalid = Registry.build(directory=Path('.').resolve())
print(len(valid), 'valid,', len(invalid), 'excluded by conditions')
assert valid, 'no valid configuration'"

echo "done"
