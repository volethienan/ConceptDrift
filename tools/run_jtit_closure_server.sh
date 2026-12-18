#!/usr/bin/env bash
# Extended DEVELOPMENT matrix. Not untouched confirmation or analyst validation.
set -euo pipefail
TASK_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_REPO_ROOT"
TASK_WORKERS="${TASK_WORKERS:-28}"
if ! [[ "$TASK_WORKERS" =~ ^([1-9]|1[0-9]|2[0-8])$ ]]; then
    echo "TASK_WORKERS must be an integer from 1 to 28." >&2
    exit 2
fi
TASK_PREPARED="${TASK_PREPARED:-prepared_streams_v2}"
TASK_MATRIX="${TASK_MATRIX:-focused}"
stage=jtit_closure_extended
if [[ "$TASK_MATRIX" == cross_source ]]; then stage=jtit_closure_cross_source; fi
TASK_OUTPUT="${TASK_OUTPUT:-results/$stage}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
# Activate an existing environment; never create one or upgrade its packages.
if [[ -n "${TASK_VENV:-}" ]]; then
    if [[ ! -f "$TASK_VENV/bin/activate" ]]; then
        echo "Existing environment not found: $TASK_VENV/bin/activate" >&2
        exit 2
    fi
    source "$TASK_VENV/bin/activate"
elif [[ -z "${VIRTUAL_ENV:-}" && -z "${TASK_PYTHON:-}" ]]; then
    for TASK_ENV_CANDIDATE in .venv .venv-revision .venv-cpu venv; do
        if [[ -f "$TASK_ENV_CANDIDATE/bin/activate" ]]; then
            source "$TASK_ENV_CANDIDATE/bin/activate"
            break
        fi
    done
    if [[ -z "${VIRTUAL_ENV:-}" ]]; then
        echo "No existing virtual environment found. Activate it first or set TASK_VENV=/path/to/venv." >&2
        exit 2
    fi
fi
TASK_PYTHON="${TASK_PYTHON:-python}"
if ! "$TASK_PYTHON" -c 'import sys, torch, numpy, pandas, sklearn, scipy, yaml, psutil; print("Python:", sys.executable); print("PyTorch:", torch.__version__)'; then
    echo "The selected Python environment lacks required project packages; check TASK_VENV or TASK_PYTHON." >&2
    exit 2
fi
if [[ "${TASK_CHECK_ENV_ONLY:-0}" == 1 ]]; then
    exit 0
fi
mkdir -p "$TASK_OUTPUT/logs"
args=(--prepared-root "$TASK_PREPARED" --output-root "$TASK_OUTPUT"
      --seeds-per-dataset 3 --models-per-stream 5)
if [[ "$TASK_MATRIX" != cross_source ]]; then
    args+=(--datasets nf-cse-cic-ids2018-v3 nf-ton-iot-v3 nf-unsw-nb15-v3)
fi
# Local pilot found no stable rare-coverage gain. Default to 270 informative
# timing/fixed-K/adaptive-legacy runs; TASK_MATRIX=all explicitly runs all 495.
case "$TASK_MATRIX" in
    focused)
        args+=(--conditions timing_uniform_delay0 timing_uniform_delay5
               timing_cluster_stratified_delay0 timing_cluster_stratified_delay5
               k_fixed8 k_adaptive_legacy)
        ;;
    all) ;;
    cross_source) args+=(--cross-source) ;;
    *) echo "TASK_MATRIX must be focused, all or cross_source" >&2; exit 2 ;;
esac
# Verify inputs and record the complete plan before any worker starts.
"$TASK_PYTHON" tools/run_jtit_closure_pilot.py "${args[@]}"
pids=()
for ((worker=1; worker<=TASK_WORKERS; worker++)); do
    "$TASK_PYTHON" tools/run_jtit_closure_pilot.py "${args[@]}" --execute --resume \
        --shard "$worker/$TASK_WORKERS" > "$TASK_OUTPUT/logs/worker_$worker.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
done
if ((failed)); then
    echo "A worker failed; inspect logs and rerun unchanged code with the same output root." >&2
    exit 1
fi
"$TASK_PYTHON" tools/analyze_jtit_closure.py --pilot-root "$TASK_OUTPUT" \
    --output "results_snapshot/$stage"
echo "Verified results: results_snapshot/$stage"
