#!/bin/bash
# =============================================================================
# SLURM job script - Revision R2 orchestrator (4x A10G, g5.12xlarge)
#
# Storage rule: nothing but code stays on disk. Every heavy file (HF cache,
# outputs, merged/quantized models, prediction files, W&B staging, temp files)
# goes to node-local scratch (/scratch, 3.5 TB NVMe) and is deleted when the
# job ends - also on failure or cancellation (trap). W&B is the record.
#
# Usage (head node, inside the repo's script/ directory):
#   sbatch slurm/revision_r2.sh <phase> <test_overlap_policy> [model-short-name]
#     phase               : smoke | silma | newmodels | large | ptq | report | all
#     test_overlap_policy : allow | error | drop  (Stage-2 training rows that
#                           are also test questions; no default on purpose)
#   e.g. sbatch slurm/revision_r2.sh newmodels allow aya-expanse-8b
#
# Resubmit-safe: configurations with a finished W&B run are skipped.
# =============================================================================

#SBATCH --job-name=revision_r2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:4
#SBATCH --partition=dcv-4gpu-g5-ond
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --error=slurm/logs/%x_%j.err

PHASE="${1:?phase required}"
POLICY="${2:?test_overlap_policy required (allow|error|drop)}"
ONLY="${3:-}"

module load anaconda3
eval "$(conda shell.bash hook)"
source activate medical_llm

cd /home/oelgendy/arabic-medical-llm/script || exit 1

# ---- node-local scratch (never the shared home) ---------------------------
SCRATCH_BASE="${R2_SCRATCH_BASE:-/scratch}"
if [ ! -d "$SCRATCH_BASE" ] || [ ! -w "$SCRATCH_BASE" ]; then
    echo "FATAL: $SCRATCH_BASE is not a writable directory on $(hostname)"; exit 1
fi
case "$(df -P "$SCRATCH_BASE" | tail -1 | awk '{print $1}')" in
    *:*) echo "FATAL: $SCRATCH_BASE is a network filesystem"; exit 1 ;;
esac
export R2_SCRATCH="$SCRATCH_BASE/r2_${SLURM_JOB_ID}"

cleanup() {
    echo "[cleanup] removing $R2_SCRATCH"
    rm -rf "$R2_SCRATCH"
    echo "[cleanup] scratch after cleanup:"; df -h "$SCRATCH_BASE" | tail -1
    ls -A "$SCRATCH_BASE" 2>/dev/null | grep -c '^r2_' | sed 's/^/[cleanup] r2_* dirs left on scratch: /'
}
trap cleanup EXIT
trap 'echo "[signal] job interrupted"; exit 143' TERM INT

mkdir -p "$R2_SCRATCH"/{hf/hub,outputs,predictions,wandb,tmp,pycache,cache}
export HF_HOME="$R2_SCRATCH/hf"
export HF_HUB_CACHE="$R2_SCRATCH/hf/hub"
unset TRANSFORMERS_CACHE HF_DATASETS_CACHE
export WANDB_DIR="$R2_SCRATCH/wandb"
export WANDB_CACHE_DIR="$R2_SCRATCH/wandb/cache"
export WANDB_DATA_DIR="$R2_SCRATCH/wandb/data"
export WANDB_ARTIFACT_DIR="$R2_SCRATCH/wandb/artifacts"
export TMPDIR="$R2_SCRATCH/tmp"
export XDG_CACHE_HOME="$R2_SCRATCH/cache"
export PYTHONPYCACHEPREFIX="$R2_SCRATCH/pycache"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export R2_ENV_NAME=medical_llm

# medical_llm must not be modified (the published results depend on it), but
# ALLaM-7B ships a SentencePiece-only tokenizer. `sentencepiece` is therefore
# installed into a throw-away directory on scratch and put on PYTHONPATH.
mkdir -p "$R2_SCRATCH/pylibs"
pip install --quiet --no-deps --no-cache-dir --only-binary=:all: \
    --target "$R2_SCRATCH/pylibs" "sentencepiece==0.2.0" \
    || { echo "FATAL: could not install sentencepiece to scratch"; exit 1; }
export PYTHONPATH="$R2_SCRATCH/pylibs${PYTHONPATH:+:$PYTHONPATH}"
python -c "import sentencepiece, google.protobuf; print('sentencepiece', sentencepiece.__version__, '| protobuf', google.protobuf.__version__)"

echo "============================================"
echo "Job ID      : $SLURM_JOB_ID"
echo "Node        : $SLURMD_NODENAME"
echo "Phase       : $PHASE   only: ${ONLY:-<all>}   test-overlap policy: $POLICY"
echo "Scratch     : $R2_SCRATCH"
echo "Started     : $(date)"
echo "============================================"
df -h "$SCRATCH_BASE" | tail -1
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv

ARGS=(--phase "$PHASE" --test_overlap_policy "$POLICY")
[ -n "$ONLY" ] && ARGS+=(--only "$ONLY")

python scripts/run_revision_r2.py "${ARGS[@]}" --dry-run
python scripts/run_revision_r2.py "${ARGS[@]}"
RC=$?

echo "============================================"
echo "Phase '$PHASE' finished at $(date) with exit code $RC"
echo "============================================"
exit $RC
