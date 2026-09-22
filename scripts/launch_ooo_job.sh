#!/usr/bin/env bash
# Exactly one GPU per job. Refuses to start otherwise.
set -euo pipefail

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "refusing: set CUDA_VISIBLE_DEVICES to a single index (e.g. 3)" >&2
  exit 1
fi
if [[ "$CUDA_VISIBLE_DEVICES" == *","* || "$CUDA_VISIBLE_DEVICES" == *":"* || "$CUDA_VISIBLE_DEVICES" == *" "* ]]; then
  echo "refusing: one card only, got CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+$ ]]; then
  echo "refusing: CUDA_VISIBLE_DEVICES must be a single integer, got $CUDA_VISIBLE_DEVICES" >&2
  exit 1
fi

BONUS="ioe"
SEED="0"
TASK="mujoco/halfcheetah/medium-v0"
OFFLINE_UPDATES="1000000"
ONLINE_FRAMES="1000000"
EVAL_FREQ="10000"
WANDB_MODE="online"
EXTRA=()

usage() {
  cat <<'EOF'
Usage: CUDA_VISIBLE_DEVICES=<k> ./scripts/launch_ooo_job.sh [options]

  --bonus rnd|ioe|ioe_rnd     default: ioe
  --seed INT                  default: 0
  --task NAME                 default: mujoco/halfcheetah/medium-v0
  --offline-updates INT       default: 1000000
  --online-frames INT         default: 1000000
  --eval-freq INT             default: 10000
  --wandb-mode MODE           default: online
  -- extra args passed through to main_offline2online2offline.py
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bonus) BONUS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --offline-updates) OFFLINE_UPDATES="$2"; shift 2 ;;
    --online-frames) ONLINE_FRAMES="$2"; shift 2 ;;
    --eval-freq) EVAL_FREQ="$2"; shift 2 ;;
    --wandb-mode) WANDB_MODE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

# Shared box: inductor defaults to nproc compile workers and can spike load.
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STEM="${TASK//\//_}"
TAG="${STEM}_${BONUS}_seed${SEED}"
mkdir -p runs/logs runs/buffers
BUF="runs/buffers/${TAG}.npz"
LOG="runs/logs/${TAG}.log"

IOE_YAML="configs/ooo/iql-ooo/${STEM}_ioe.yaml"
if [[ "$BONUS" == "ioe" && -f "$IOE_YAML" ]]; then
  CMD=(
    python main_offline2online2offline.py
    --config "$IOE_YAML"
  )
else
  CMD=(
    python main_offline2online2offline.py
    --algo iql-ooo
    --task "$TASK"
    algo:iql-ooo
    --algo.explore-bonus "$BONUS"
  )
fi
CMD+=(
  --train.offline-updates "$OFFLINE_UPDATES"
  --train.online-frames "$ONLINE_FRAMES"
  --train.eval-freq "$EVAL_FREQ"
  --train.seed "$SEED"
  --train.save-online-buffer "$BUF"
  --wandb.group ooo-ioe
  --wandb.mode "$WANDB_MODE"
)
if [[ ${#EXTRA[@]} -gt 0 ]]; then
  CMD+=("${EXTRA[@]}")
fi

echo "device=${CUDA_VISIBLE_DEVICES:-unset} tag=$TAG" | tee "$LOG"
printf ' %q' "${CMD[@]}" | tee -a "$LOG"
echo | tee -a "$LOG"
exec "${CMD[@]}" >>"$LOG" 2>&1
