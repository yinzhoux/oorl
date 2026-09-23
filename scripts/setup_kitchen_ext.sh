#!/usr/bin/env bash
# Isolated FrankaKitchen stack. Does NOT touch the shared oorl venv.
# No torch. No CUDA. Safe to run on the lab box while other GPUs are busy.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXT="$ROOT/.ext/kitchen-venv"

# Do not create or mutate environments on the shared 5090 box.
if [[ "$(hostname -s 2>/dev/null || hostname)" == "lightyear" && "${FORCE_KITCHEN_EXT:-}" != "1" ]]; then
  echo "refusing: will not create a venv on lightyear/5090" >&2
  echo "run this on a personal machine, or set FORCE_KITCHEN_EXT=1 if you really mean it" >&2
  exit 1
fi

pick_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    echo "$PYTHON"
    return
  fi
  local candidates=(
    "${HOME}/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12"
    "${HOME}/.local/share/uv/python/cpython-3.13-linux-x86_64-gnu/bin/python3.13"
  )
  local extra
  extra="$(command -v python3.12 || true)"
  [[ -n "$extra" ]] && candidates+=("$extra")
  extra="$(command -v python3 || true)"
  [[ -n "$extra" ]] && candidates+=("$extra")
  local c
  for c in "${candidates[@]}"; do
    [[ -x "$c" ]] || continue
    if "$c" -c "import ensurepip" >/dev/null 2>&1; then
      echo "$c"
      return
    fi
  done
  echo "refusing: no python with ensurepip (system python3-venv is often missing)" >&2
  exit 1
}

PY="$(pick_python)"
echo "base-python=$PY"

mkdir -p "$ROOT/.ext"
if [[ ! -x "$EXT/bin/python" || ! -x "$EXT/bin/pip" ]]; then
  echo "creating $EXT"
  rm -rf "$EXT"
  "$PY" -m venv "$EXT"
fi

"$EXT/bin/python" -m pip install -U pip
# Pin mujoco to the generation-era 3.2.x line. Shared oorl venv has 3.11,
# which can push kitchen object qpos outside the 0.3-norm completion ball.
"$EXT/bin/python" -m pip install \
  "numpy" \
  "gymnasium" \
  "minari[hf]>=0.5.1" \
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
