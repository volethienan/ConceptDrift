"""Local post-review pilots on existing development captures, not confirmation.

CPU only by default. No historical result directory is reused. Timing controls
have feature-only acquisition, no alarms, and differ only in training availability.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from dasp_nids.runner import StreamingExperiment
from tools.run_jtit_revision import DATASET_SEEDS, _base_overrides, _lane, configure_job
from tools.run_original_review import parse_shard, shard_jobs


def conditions(ov):
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    items = []
    for selector in ("uniform", "cluster_stratified"):
        for delay in (0, 5):
            items.append((f"timing_{selector}_delay{delay}", er | _lane(5, 16, "fixed_schedule") | {
                "baselines.fast_lane_fixed_selector": selector,
                "baselines.fast_lane_training_delay": delay,
                "baselines.fast_lane_subwindow_delay": 0.5,
                "baselines.fast_lane_label_noise": 0.1,
            }))
    common = er | _lane(5, 16, "purity") | {
        "baselines.fast_lane_label_noise": 0.1,
        "baselines.fast_lane_cost_model": "boundary",
        "baselines.fast_lane_high_cost": 2,
        "baselines.fast_lane_subwindow_delay": 0.5,
    }
    for scheduler in ("largest", "size_stratified"):
        for reserve in (0, 4):
            items.append((f"coverage_{scheduler}_reserve{reserve}", common | {
                "baselines.fast_lane_scheduler": scheduler,
                "baselines.fast_lane_exploration_cost": reserve,
            }))
    for name, rule, cost_aware in (("fixed8", "fixed", False),
                                   ("adaptive_legacy", "adaptive", False),
                                   ("adaptive_cost_aware", "adaptive", True)):
        items.append((f"k_{name}", common | {
            "baselines.fast_lane_k_rule": rule,
            "baselines.fast_lane_cost_aware_k": cost_aware,
        }))
    return items


class PilotExperiment(StreamingExperiment):
    def __init__(self, config):
        super().__init__(config)
        self.bulk_ledger = {}

    def _query_indices(self, window):
        chosen = super()._query_indices(window)
        self.bulk_ledger[int(window.index)] = chosen.tolist()
        return chosen


def source_identity():
    names = [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "src/dasp_nids").glob("*.py"))]
    names += ["tools/run_jtit_closure_pilot.py", "tools/run_jtit_revision.py",
              "tools/run_original_review.py", "tools/run_dasp_v2.py"]
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}


def run(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    selected = conditions(_base_overrides(args.selection))
    status = "development_pilot_not_confirmation"
    if getattr(args, "cross_source", False):
        status = "supplemental_cross_source_timing_control"
        args.datasets = ("cic-ids2017", "cidds-001")
        args.seeds_per_dataset = 3
        args.models_per_stream = 5
        if args.conditions:
            raise ValueError("cross-source matrix has four fixed timing conditions")
        selected = [(name, settings) for name, settings in selected if name.startswith("timing_")]
    if args.conditions:
        unknown = set(args.conditions) - {n for n, _ in selected}
        if unknown:
            raise ValueError(f"unknown conditions {sorted(unknown)}")
        selected = [(n, c) for n, c in selected if n in args.conditions]
    jobs = []
    for ds in args.datasets:
        for seed in DATASET_SEEDS[ds][:args.seeds_per_dataset]:
            for model in (91, 92, 93, 94, 95)[:args.models_per_stream]:
                for condition, settings in selected:
                    jobs.append(dict(dataset=ds, scenario="Natural-Chronological", stream_seed=seed,
                                     model_seed=model, condition=condition, method="experience_replay",
                                     overrides=settings, stream=str(args.prepared_root / "natural" / ds /
                                     "Natural-Chronological" / f"stream_seed{seed}.npz")))
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    streams = {j["stream"] for j in jobs}
    for stream in streams:
        if not Path(stream).is_file():
            raise FileNotFoundError(stream)
    provenance = dict(status=status, sources=source_identity(),
                      python=sys.version, platform=platform.platform(), jobs=jobs,
                      packages={n: importlib.metadata.version(n) for n in
                                ("torch", "numpy", "scikit-learn", "pandas", "scipy")},
                      inputs={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in [args.config, args.selection, *map(Path, sorted(streams))]})
    plan = root / "pilot_plan.json"
    if plan.exists():
        previous = json.loads(plan.read_text(encoding="utf-8"))
        if previous != provenance:
            raise ValueError("pilot plan/environment/source changed; use a fresh output root")
    else:
        temporary = plan.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        os.replace(temporary, plan)
    selected_jobs = shard_jobs(jobs, parse_shard(args.shard))
    print(f"{status}: {len(jobs)} planned, {len(selected_jobs)} this worker; root={root}", flush=True)
    if not args.execute:
        return
    started = time.perf_counter()
    for i, job in enumerate(selected_jobs, 1):
        cfg = configure_job(args, job)
        # Keep pilot outputs clearly separate from jtit_r1 historical evidence.
        cfg.output.directory = str(root / "runs" / job["dataset"])
        dest = Path(cfg.output.directory) / cfg.output.run_name
        done = dest / "PILOT_COMPLETE.json"
        if done.exists() and args.resume:
            receipt = json.loads(done.read_text())
            for name, digest in receipt["files"].items():
                if hashlib.sha256((dest / name).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"changed pilot output: {dest / name}")
            continue
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"{dest}: use --resume for completed runs or a fresh root")
        experiment = PilotExperiment(cfg)
        result = experiment.run()
        (dest / "bulk_queries.json").write_text(json.dumps(experiment.bulk_ledger), encoding="utf-8")
        names = ("windows.csv", "config.yaml", "summary.json", "bulk_queries.json")
        done.write_text(json.dumps(dict(job=job, files={n: hashlib.sha256((dest/n).read_bytes()).hexdigest()
                                                      for n in names}), indent=2), encoding="utf-8")
        elapsed = time.perf_counter() - started
        print(f"[{i}/{len(selected_jobs)}] {job['dataset']} m{job['model_seed']} {job['condition']} "
              f"F1={result.summary['mean_macro_f1']:.4f} elapsed={elapsed:.1f}s", flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, default=Path("results/jtit_closure_pilot"))
    p.add_argument("--config", type=Path, default=ROOT / "configs/modular_dasp_main.yaml")
    p.add_argument("--selection", type=Path, default=ROOT / "results_snapshot/dev/dev_selection.json")
    p.add_argument("--datasets", nargs="+", choices=("nf-cse-cic-ids2018-v3", "nf-ton-iot-v3", "nf-unsw-nb15-v3"),
                   default=["nf-cse-cic-ids2018-v3", "nf-ton-iot-v3"])
    p.add_argument("--models-per-stream", type=int, choices=(1, 2, 3, 4, 5), default=2)
    p.add_argument("--seeds-per-dataset", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--conditions", nargs="+")
    p.add_argument("--cross-source", action="store_true",
                   help="Use the frozen 120-run CIC-IDS2017/CIDDS-001 timing-control matrix")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--shard", help="Disjoint worker K/N; preflight all jobs before launch")
    p.set_defaults(device="cpu", threads=1)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
