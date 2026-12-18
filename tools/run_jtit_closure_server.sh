#!/usr/bin/env bash
# Extended DEVELOPMENT matrix. Not untouched confirmation or analyst validation.
set -euo pipefail
TASK_WORKERS="${TASK_WORKERS:-28}"
if ! [[ "$TASK_WORKERS" =~ ^([1-9]|1[0-9]|2[0-8])$ ]]; then
    echo "TASK_WORKERS must be an integer from 1 to 28." >&2
    exit 2
fi
TASK_OUTPUT="${TASK_OUTPUT:-results/jtit_closure_extended}"
TASK_PREPARED="${TASK_PREPARED:-prepared_streams_v2}"
TASK_PYTHON="${TASK_PYTHON:-python}"
TASK_MATRIX="${TASK_MATRIX:-focused}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
mkdir -p "$TASK_OUTPUT/logs"
args=(--prepared-root "$TASK_PREPARED" --output-root "$TASK_OUTPUT"
      --datasets nf-cse-cic-ids2018-v3 nf-ton-iot-v3 nf-unsw-nb15-v3
      --seeds-per-dataset 3 --models-per-stream 5)
# Local pilot found no stable rare-coverage gain. Default to 270 informative
# timing/fixed-K/adaptive-legacy runs; TASK_MATRIX=all explicitly runs all 495.
case "$TASK_MATRIX" in
    focused)
        args+=(--conditions timing_uniform_delay0 timing_uniform_delay5
               timing_cluster_stratified_delay0 timing_cluster_stratified_delay5
               k_fixed8 k_adaptive_legacy)
        ;;
    all) ;;
    *) echo "TASK_MATRIX must be focused or all" >&2; exit 2 ;;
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
    --output results_snapshot/jtit_closure_extended
echo "Verified development results: results_snapshot/jtit_closure_extended"
