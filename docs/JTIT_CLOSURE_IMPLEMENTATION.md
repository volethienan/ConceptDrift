# JTIT closure implementation

This work implements the existing-data and local-pilot parts of the reviewer closure plan. It does not claim new analyst measurements, native SOTA reproduction, new independent captures, or confirmed rare-attack improvement.

## Data and interpretation

- `tools/analyze_jtit_closure.py` validates pairs and reports source effects, stream ranges and leave-one-source-out sensitivity for existing E6/E7. These are descriptive sensitivity summaries, not independent-deployment confidence intervals.
- E7 is an early-verification **policy** contrast. It changes both selection and label timing. The revised manuscript removes the timing-only interpretation and the unexplained Bayesian equivalence claim.
- A new canonical anonymous manuscript lives at `paper/jtit/closure_revision/source/`. Earlier submission sources/PDFs are preserved. `tools/build_jtit_closure_package.py --build` builds only from this source and adds the descriptive reanalysis to its supplement. Initial scoped replacements are recorded in `revision_changes.json`. No reference entries changed; the abstract was not regenerated, but one comparison-description sentence was corrected.
- All 71 available main-table cells now display half-ranges reconstructed from the historical summary; every F1/FPR mean was checked unchanged. Decimal alignment is fixed by explicit cell widths. A displayed 0.000 is rounded, not zero deployment uncertainty. Full numerical-source validation and adapter fidelity beyond the documented differences remain open.

## Experimental changes

Defaults retain historical behavior. New settings live in `BaselineConfig`.

| Setting | Scope |
|---|---|
| `fast_lane="fixed_schedule"` | Feature-only acquisition mechanism experiment, not adaptive purity |
| `fast_lane_fixed_selector` | `uniform` or `cluster_stratified`, independent of model predictions and labels |
| `fast_lane_training_delay` | Withhold selected labels from learner updates for 0 or 5 windows; no propagated alarms |
| `fast_lane_scheduler` | Historical largest-first or size-stratified scheduling, retaining uniform certificate draws |
| `fast_lane_exploration_cost` | Reserve up to 4 of the existing 16 cost units for feature-small-cluster discovery; those draws alone do not certify groups |
| `fast_lane_cost_aware_k` | Conservative adaptive-K capacity based on the declared maximum cost per query |

Timing arms have identical queried IDs, noisy verdicts and bulk queries. Labels from window t first train after prediction at t+delay; thus the next prediction they can influence is t+delay+1. Pending labels past the stream end are not used to improve past predictions. Ledger fields expose availability and undelivered batches. Fixed acquisition uses unit costs so model-dependent cost cannot confound the timing contrast.

The coverage 2×2 retains min_cluster=10 and r=4 to isolate scheduler and exploration reserve. It does not silently lower the certificate standard or promise direct propagation for singletons. Small attacks mixed inside a large feature cluster may still be missed. Adaptive-K is evaluated against fixed-K and the prior adaptive rule; it is not automatically selected as a new main method.

## Local pilot

```powershell
$env:PYTHONPATH='src;.'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/run_jtit_closure_pilot.py --prepared-root 'C:/Users/AnThiwn/Desktop/Q!/prepared_streams_v2' --output-root results/jtit_closure_pilot_20261218 --execute
python tools/analyze_jtit_closure.py --pilot-root results/jtit_closure_pilot_20261218
```

The default plan has 44 runs: two development datasets × one stream seed × two model seeds × eleven conditions. All 36 windows are retained. Pilot results are not untouched confirmation. The analyzer requires every planned run, validates output receipts and matched timing ledgers, pools common suffix counts, and separately reports full-window unqueried family/volume counts. Those denominators must not be combined.

Inputs and imported source files are hashed in the plan. Resume validates receipts and rejects changed code, environments, configurations or data. Use a new output root after a substantive change. Do not pull new code into a running matrix.

## Extended matrix on the user's server

The shell launcher defaults to **270 development runs**, three datasets × three streams × five model seeds × six focused timing/adaptive conditions. Set `TASK_MATRIX=all` with a fresh `TASK_OUTPUT` for the complete 495-run matrix; coverage and cost-aware variants had no consistent local benefit, so they are not in the default expanded run. It runs an input preflight, then disjoint shards, checks worker exits and validates the completed matrix. Actual runtime depends on server hardware; use the observed local timing only as a rough planning input.

```bash
git pull
TASK_WORKERS=28 bash tools/run_jtit_closure_server.sh
```

Optional environment variables: `TASK_PREPARED`, `TASK_OUTPUT`, `TASK_PYTHON`, `TASK_WORKERS`. The defaults use `prepared_streams_v2`, `results/jtit_closure_extended`, `python`, and 28 workers. Rerun unchanged code to resume. The launcher does not download datasets, upgrade the environment or invoke paid services.

Return `results_snapshot/jtit_closure_extended/`, the plan and per-run receipts/logs. Keep raw `windows.csv` and query ledgers available for checking family and timing results. No new capture is called confirmation by this launcher; independent confirmation needs a separately specified source after development choices are fixed.

## Adapter fidelity record from existing implementation

| Adapter | Pinned source documented in code | Differences under this study | Validation boundary |
|---|---|---|---|
| AOC-IDS | `xinchen930/AOC-IDS@41bfd751` | Bounded history; partial delayed labels; warm-up-only scaling and queried-label operating point | Native published-setting reproduction not newly verified |
| CND-IDS | `Sean-Fuhrman/CND-IDS@a09eecf2` | Window tasks; limited labels/memory; clustering and threshold choices adapted to available labels | Native published-setting reproduction not newly verified |
| SOUL | `amalapuram/SOUL@be0d4eb5` | Bounded replay; pseudo-label/GPM implementation under common contract; queried-label threshold | Native published-setting reproduction not newly verified |

These are provenance pointers documented in `src/dasp_nids/sota_adapters.py`, not a fresh external certification. Primary verification-rule comparisons use the same ER backbone and access contract.

## Remaining external evidence

Real analyst turnaround/error/abstention and wall-clock queueing, genuinely unused captures, and native SOTA reproduction require separate evidence. Pilot success cannot close those items. Report negative rare-group results and retain the current main method until a candidate is selected on dev and checked independently.

## Completed local validation (18 December 2026)

- Full suite: 382 tests passed, seven warnings. Two added analysis tests also passed (384 total assessed cases).
- Local pilot: 44/44 runs, 739.1 seconds of measured loop time (imports/preflight excluded). Eight timing acquisition pairs matched query IDs, noisy verdicts and bulk queries. Receipt-checked resume completed without retraining.
- Fixed-query early timing increased suffix Macro-F1 by 18.13/5.44 percentage points on NF-CSE/NF-ToN for uniform acquisition, and 6.41/1.88 for feature-stratified acquisition, averaging two model seeds per one stream per source.
- Combined coverage changes versus original scheduler: +0.70/-2.21 points on NF-CSE/NF-ToN. No consistent rare-group improvement was demonstrated. The main method is retained.
- Prior adaptive-K versus fixed K=8: +2.80/-0.20 points. Cost-aware K: +2.38/-2.83. These are mixed development results, not a replacement selection or confirmation.
- All 71 available main-table F1/FPR means matched the historical summary while half-ranges were restored. Ten manuscript pages and four initial supplement pages were visually checked; the final supplement additionally reports the exploratory pilot.

The pooled family/volume counts repeat the same physical stream across model seeds; they are diagnostics, not independent attack samples.

The server launcher accepts 1–28 workers and defaults to 28. Each run uses one PyTorch thread; OpenMP, MKL, OpenBLAS, NumExpr and BLIS are also limited to one thread per worker. Values above 28 are rejected before preflight.

The launcher activates the existing repository `.venv` automatically (then tries `.venv-revision`, `.venv-cpu`, `venv`). It preserves an already active virtual environment or an explicit `TASK_PYTHON`. For a different existing environment, use `TASK_VENV=/path/to/venv bash tools/run_jtit_closure_server.sh`. It checks required packages before preflight and does not create environments or upgrade packages. Use `TASK_CHECK_ENV_ONLY=1 bash tools/run_jtit_closure_server.sh` to check activation without starting experiments.
