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
R2_START_MARK="$(mktemp)"   # timestamp reference; only files newer than this are this job's

cleanup() {
    echo "[cleanup] removing $R2_SCRATCH"
    rm -rf "$R2_SCRATCH"
    # GPT-QModel writes a gptq_log_*.log into the working directory (the repo)
    find . -maxdepth 1 -type f -name 'gptq_log_*.log' -newer "$R2_START_MARK" -delete 2>/dev/null
    rm -f "$R2_START_MARK"
    echo "[cleanup] scratch after cleanup:"; df -h "$SCRATCH_BASE" | tail -1
    ls -A "$SCRATCH_BASE" 2>/dev/null | grep -c '^r2_' | sed 's/^/[cleanup] r2_* dirs left on scratch: /'
}
trap cleanup EXIT
trap 'echo "[signal] job interrupted"; exit 143' TERM INT

# A cancelled job can be killed before its trap has finished (job 15388 left
# 18 GB behind). Remove the scratch dirs of this revision's jobs that are no
# longer in the queue.
if command -v squeue >/dev/null 2>&1; then
    for d in "$SCRATCH_BASE"/r2_*; do
        [ -d "$d" ] || continue
        id="${d##*/r2_}"
        [ "$id" = "$SLURM_JOB_ID" ] && continue
        case "$id" in *[!0-9]*) continue ;; esac
        if ! squeue -h -j "$id" -o %T 2>/dev/null | grep -q .; then
            echo "[sweep] removing stale scratch dir $d (job $id is not in the queue)"
            rm -rf "$d"
        fi
    done
fi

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
export PYTHONUNBUFFERED=1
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

# ---- quantization env (phase ptq only): a venv on scratch -------------------
# The nodes run Amazon Linux 2 (glibc 2.26): PyTorch 2.6.0 is the newest
# release installable here, so current GPT-QModel / llm-compressor (torch >=
# 2.8 / 2.9) cannot be used. The venv re-uses medical_llm's packages read-only
# (same torch 2.6.0+cu124) and adds, on scratch only:
#   transformers 4.51.3 (+ its tokenizers / huggingface_hub), autoawq 0.2.9,
#   gptqmodel 2.2.0 installed WITHOUT its compiled kernels (they need GCC >= 9;
#   the node has 7.3) - the pure-PyTorch kernel is used.
# medical_llm itself is not modified. A leftover flash_attn build in
# medical_llm cannot be loaded on this OS and is hidden from the venv.
build_ptq_env() {
    local V="$R2_SCRATCH/venv_r2"
    python -m venv --system-site-packages "$V" || return 1
    local SP; SP=$("$V/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    echo "import sys; sys.modules['flash_attn'] = None" > "$SP/r2_block_flash_attn.pth"
    "$V/bin/pip" install --quiet --prefer-binary "transformers==4.51.3" "autoawq==0.2.9" 2>&1 \
        | grep -v -E "dependency resolver|trl 1.0.0 requires" ; [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
    CUDA_VISIBLE_DEVICES="" "$V/bin/pip" install --quiet --prefer-binary --no-build-isolation \
        "gptqmodel==2.2.0" || return 1
    "$V/bin/python" -c "import torch, transformers, gptqmodel, awq; print('quantization env: torch', torch.__version__, '| transformers', transformers.__version__, '| gptqmodel', gptqmodel.__version__, '| autoawq', awq.__version__)" 2>&1 | tail -1
    export R2_PTQ_PYTHON="$V/bin/python"
    du -sh "$V" | sed 's/^/quantization env size on scratch: /'
}
case ",$PHASE," in
    *,ptq,*|*,all,*) build_ptq_env || { echo "FATAL: could not build the quantization env"; exit 1; } ;;
esac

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
