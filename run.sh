#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset PYTHONHOME PYTHONPATH
if [[ -n "${AEROTFC_PYTHON:-}" ]]; then
    exec "$AEROTFC_PYTHON" "$root/aerotfc.py" "$@"
elif [[ -x "$root/.venv/bin/python" ]]; then
    exec "$root/.venv/bin/python" "$root/aerotfc.py" "$@"
elif [[ -x "$root/runtime/bin/python3" && -d "$root/deps" ]]; then
    export PYTHONPATH="$root/deps"
    exec "$root/runtime/bin/python3" -B -S "$root/aerotfc.py" "$@"
else
    exec python3 "$root/aerotfc.py" "$@"
fi
