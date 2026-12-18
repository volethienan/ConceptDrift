# JTIT supplementary timing controls

## Raw evidence for the 270 development runs

The raw audit on 19 December 2026 used the server checkout at commit `9d07179c` and the original `results/jtit_closure_extended` directory. All 270 receipt jobs matched unique plan entries, and all recorded source and input digests matched the files. For every job, the four recorded SHA-256 digests matched the config, window CSV, summary and bulk-query ledger. All 8,640 evaluated windows were present in order, scored exactly 2,048 suffix flows each and spent at most 16 fast verification units.

Rerunning the analyzer against both raw arms confirmed identical query IDs, noisy verdicts and bulk IDs for all 90 paired timing comparisons. The regenerated analysis JSON, run CSV and matched ledger JSON were byte-identical to the server snapshot. These checks verify artifact consistency. They do not measure analyst response times.

## Frozen design

Use the previously evaluated CIC-IDS2017 streams 4001–4003 and CIDDS-001 streams 5001–5003. Cross each stream with model seeds 91–95, two feature-only query schedules (uniform and cluster-stratified), and two training delays (0 and 5 windows). This gives 120 runs and 60 within-selector pairs. Both delays use identical acquisition, 10% simulated independent verdict error, the same replay configuration and no propagated alarms. Score the common suffix. Report early minus delayed macro-F1, benign false-positive rate and attack recall in percentage points. Average model pairs within each stream first and report each capture separately. These are supplemental comparisons on previously studied captures.

## Server launch

From the existing checkout on the default branch:

```bash
cd /workspace/anvlt/ConceptDrift
git pull --ff-only origin dasp-v2-infra
TASK_PYTHON=/workspace/anvlt/.venv/bin/python TASK_MATRIX=cross_source TASK_WORKERS=28 bash tools/run_jtit_closure_server.sh
```

The existing server environment has a working Python executable at the path above. The launcher checks its imports, limits numerical libraries to one thread per worker, writes the full plan before starting workers, and verifies completed receipts when resuming. Raw files and worker logs go into `results/jtit_closure_cross_source/`. The analysis goes into `results_snapshot/jtit_closure_cross_source/`. Expected completion is 120 runs and 60 matched pairs. Keep the raw directory for later audit. To reproduce or resume the historical 270-run plan, use its original runner revision because its plan pins the runner hash.
