#!/usr/bin/env bash
# H3: fresh IQL exploit on D_off ∪ a saved D_on. Exactly one GPU.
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

TASK="mujoco/halfcheetah/medium-v0"
BUFFER=""
UPDATES="2000000"
SEED="0"
WANDB_MODE="online"
WANDB_GROUP="ooo-ioe-h3"
EVAL_FREQ="10000"
EXTRA=()

usage() {
  cat <<'EOF'
Usage: CUDA_VISIBLE_DEVICES=<k> ./scripts/launch_ooo_retrain.sh --buffer PATH.npz [options]

  --buffer PATH               saved D_on npz (required)
  --task NAME                 default: mujoco/halfcheetah/medium-v0
  --retrain-updates INT       default: 2000000
  --seed INT                  default: 0
  --eval-freq INT             default: 10000
  --wandb-mode MODE           default: online
  --wandb-group NAME          default: ooo-ioe-h3
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --buffer) BUFFER="$2"; shift 2 ;;
    --task) TASK="$2"; shift 2 ;;
    --retrain-updates) UPDATES="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --eval-freq) EVAL_FREQ="$2"; shift 2 ;;
    --wandb-mode) WANDB_MODE="$2"; shift 2 ;;
    --wandb-group) WANDB_GROUP="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA+=("$@"); break ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done

if [[ -z "$BUFFER" ]]; then
  echo "refusing: --buffer PATH.npz is required" >&2
  exit 1
fi

export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
STEM="${TASK//\//_}"
TAG="${STEM}_h3_$(basename "$BUFFER" .npz)_s${SEED}"
mkdir -p runs/logs
LOG="runs/logs/${TAG}.log"
YAML="configs/ooo/iql-ooo/${STEM}.yaml"

CMD=(
  python main_ooo_retrain.py
)
if [[ -f "$YAML" ]]; then
  CMD+=(--config "$YAML")
else
  CMD+=(--algo iql-ooo --task "$TASK")
fi
CMD+=(
  --train.online-buffer-path "$BUFFER"
  --train.retrain-updates "$UPDATES"
  --train.eval-freq "$EVAL_FREQ"
  --train.seed "$SEED"
  --wandb.group "$WANDB_GROUP"
  --wandb.mode "$WANDB_MODE"
)
if [[ ${#EXTRA[@]} -gt 0 ]]; then
  CMD+=("${EXTRA[@]}")
fi

echo "device=${CUDA_VISIBLE_DEVICES:-unset} tag=$TAG" | tee "$LOG"
printf ' %q' "${CMD[@]}" | tee -a "$LOG"
echo | tee -a "$LOG"
exec "${CMD[@]}" >>"$LOG" 2>&1
