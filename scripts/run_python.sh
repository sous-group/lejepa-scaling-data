#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
python_exe="${LEVJEPA_LANCE_PYTHON:-}"
if [[ -z "$python_exe" && -x "$repo_root/.venv/bin/python" ]]; then
  python_exe="$repo_root/.venv/bin/python"
fi
if [[ -z "$python_exe" ]]; then
  python_exe=$(command -v python3)
fi
[[ -x "$python_exe" ]] || {
  echo "Python interpreter is not executable: $python_exe" >&2
  exit 2
}

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_exe" "$@"
