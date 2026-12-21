#!/usr/bin/env bash
set -euo pipefail
umask 077
export ROOT="${ROOT:-/home/tahiti/PromptStressLab}"
export RUN="${RUN:-$ROOT/EXTENDED_V2/RQ_RUN_1}"
PY="${PY:-/home/tahiti/Forensics/.venv_forensics/bin/python}"
if [[ ! -x "$PY" ]]; then
    printf '%s\n' "Python not found at $PY. Set PY=/absolute/path/to/your/existing/python" >&2
    exit 2
fi
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="${PSL_OMP_THREADS:-1}" MKL_NUM_THREADS="${PSL_MKL_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${PSL_BLAS_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
if [[ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" && -z "${PYTORCH_ALLOC_CONF:-}" ]]; then
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
stage="${1:-check}"
if [[ "$#" -gt 1 ]]; then echo "Use a single stage and environment variables. See help." >&2; exit 2; fi
case "$stage" in
  help|-h|--help) cat "$DIR/README.md"; exit 0 ;;
  install) echo "Source: $DIR"; exit 0 ;;
  selftest) exec "$PY" -u "$DIR/selftest.py" ;;
  test-full) exec "$PY" -u "$DIR/selftest.py" full ;;
  test-models) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -u "$DIR/test_models.py" ;;
  check|freeze|pilot|run|generate|likelihood|analyze|figures|summary|all|status|export) ;;
  *) printf 'Unknown stage %s. Use help.\n' "$stage" >&2; exit 2 ;;
esac
[[ -d "$ROOT" ]] || { echo "ROOT not found: $ROOT" >&2; exit 2; }
if [[ "$stage" == status ]]; then exec "$PY" -u "$DIR/main.py" status; fi
mkdir -p "$RUN/logs"
LOG="$RUN/logs/$(date -u +%Y%m%dT%H%M%SZ)_${stage}_${ONLY:-all}_$$.log"
printf 'Live log at %s\n' "$LOG"
{
  if [[ "$stage" == "all" || "$stage" == "pilot" || "$stage" == "freeze" ]]; then
    "$PY" -u "$DIR/selftest.py"
  fi
  "$PY" -u "$DIR/main.py" "$stage"
} 2>&1 | tee "$LOG"
