#!/usr/bin/env bash
# Isolated FrankaKitchen stack. Does NOT touch the shared oorl venv.
# No torch. No CUDA. Safe to run on the lab box while other GPUs are busy.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$ROOT/.ext/kitchen-venv"
PY="${PYTHON:-python3}"

mkdir -p "$ROOT/.ext"
if [[ ! -x "$EXT/bin/python" ]]; then
  echo "creating $EXT"
  "$PY" -m venv "$EXT"
fi

"$EXT/bin/python" -m pip install -U pip
# Pin mujoco to the generation-era 3.2.x line. Shared oorl venv has 3.11,
# which can push kitchen object qpos outside the 0.3-norm completion ball.
"$EXT/bin/python" -m pip install \
  "numpy" \
  "gymnasium" \
  "minari>=0.5.1" \
  "mujoco==3.2.3" \
  "gymnasium-robotics"

echo "ok: $EXT/bin/python"
"$EXT/bin/python" - <<'PY'
import gymnasium, gymnasium_robotics, minari, mujoco
print("gymnasium", gymnasium.__version__)
print("gymnasium_robotics", getattr(gymnasium_robotics, "__version__", "?"))
print("minari", minari.__version__)
print("mujoco", mujoco.__version__)
PY
echo "next: $EXT/bin/python scripts/diagnose_kitchen_reward.py --episodes 5"
