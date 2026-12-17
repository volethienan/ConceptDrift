"""28-core resumable experiment runner for the JTIT Round-1 major revision.

Covers five experimental suites requested by Reviewers 1 and 2 across
all seven chronological flow-stream datasets (three design-calibration datasets
plus four unseen evaluation datasets, including CIC-IDS2017-Improved and CTU-13):

  * ``e1_sota``           : SOTA adaptive NIDS (AOC-IDS INFOCOM'24, CND-IDS DAC'25,
                            SOUL'24), stream trees (HAT, ARF), tabular GBDT, and
                            continual learners (Online MLP, A-GEM, EWC), plus
                            classifier-agnostic fast-lane pairings (ARF, HAT, GBDT, SOUL).
  * ``e2_latency_window`` : Causal intra-window verification turnaround tau in
                            {0.25, 0.50, 0.75} and window-granularity sensitivity
                            n in {1024, 2048, 4096, 8192} under both constant
                            wall-clock throughput and fixed per-window budgets.
  * ``e3_adaptive_k``     : Unsupervised budget-bounded Kneedle selection of K_t
                            versus fixed K in {2, 4, 8, 16, 32}.
  * ``e4_cost``           : Heterogeneous analyst verification costs (subtype
                            complexity 2x/3x and boundary ambiguity 2x).
  * ``e5_new_datasets``   : Complete main, delay-curve, noise, prospective, memory,
                            budget and acceptance-rule matrix on CIC-IDS2017-Improved
                            and CTU-13.
  * ``e6_latency_cost``   : Targeted follow-up crossing sub-window label delay
                            with weighted cost and clean or noisy verification.
                            Run explicitly. The legacy ``all`` plan remains E1–E5.
  * ``e7_latency_controls`` : Delayed-only and fast-verification-without-
                               suffix-alarms controls on the E6 scoring flows.

Shards never contend on a shared plan file during ``--execute``, so 28 parallel
workers start cleanly on both Linux and Windows:

    python tools/run_jtit_revision.py --suite all --prepared-root prepared_streams_v2 \
        --output-root results/jtit_revision --preflight
    python tools/run_jtit_revision.py --suite all --prepared-root prepared_streams_v2 \
        --output-root results/jtit_revision --execute --resume --shard 1/28
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from dasp_nids.config import load_config  # noqa: E402
from dasp_nids.original_review import identity, sha256  # noqa: E402
from dasp_nids.runner import StreamingExperiment  # noqa: E402
from tools.run_dasp_v2 import apply_overrides, certified_epsilon, load_selection  # noqa: E402
from tools.run_original_review import inspect_prepared, parse_shard, shard_jobs  # noqa: E402

VERSION = "jtit-r1-runner-20261215-v1"
SCENARIO = "Natural-Chronological"

DATASET_SEEDS: dict[str, tuple[int, ...]] = {
    "nf-unsw-nb15-v3": (2001, 2002, 2003),
    "nf-cse-cic-ids2018-v3": (3001, 3002, 3003),
    "nf-ton-iot-v3": (3001, 3002, 3003),
    "cic-ids2017": (4001, 4002, 4003),
    "cidds-001": (5001, 5002, 5003),
    "cic-ids2017-improved": (6001, 6002, 6003),
    "ctu-13": (7001, 7002, 7003),
}
CALIBRATION_DATASETS = ("nf-unsw-nb15-v3", "nf-cse-cic-ids2018-v3", "nf-ton-iot-v3")
UNSEEN_DATASETS = ("cic-ids2017", "cidds-001", "cic-ids2017-improved", "ctu-13")
NEW_DATASETS = ("cic-ids2017-improved", "ctu-13")
ALL_DATASETS = tuple(DATASET_SEEDS)
MODEL_SEEDS = (91, 92, 93, 94, 95)
ORIGINAL_SUITES = ("e1_sota", "e2_latency_window", "e3_adaptive_k", "e4_cost", "e5_new_datasets")
SUITES = (*ORIGINAL_SUITES, "e6_latency_cost", "e7_latency_controls", "all")
LATENCY_COST_DATASETS = ("nf-cse-cic-ids2018-v3", "cidds-001", "ctu-13")


def _lane(delay: int, fast: int, kind: str, **extra) -> dict:
    clusters = 16 if kind == "representative" else max(2, fast // 2)
    base = {
        "training.label_delay": delay,
        "baselines.fast_label_budget": fast,
        "baselines.fast_lane": kind,
        "baselines.fast_lane_clusters": clusters,
        "baselines.fast_lane_test_labels": 4,
        "baselines.fast_lane_epsilon": 0.3,
        "baselines.fast_lane_delta": 0.25,
    }
    return base | extra


def _base_overrides(selection_path: Path):
    sel = load_selection([selection_path])

    def get(method: str) -> dict:
        if method == "hat_adapted":
            return {"sota.hat_grace_period": 50, "sota.hat_leaf_prediction": "nba"}
        if method == "gbdt_adapted":
            return {"sota.gbdt_max_iter": 50, "sota.gbdt_max_leaf_nodes": 31, "sota.gbdt_learning_rate": 0.1}
        return dict(sel[method]["overrides"])

    return get


def suite_e1_sota(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """SOTA NIDS, continual/stream baselines, and classifier-agnostic fast-lane pairings."""
    b128 = {"baselines.update_label_budget": 128}
    d5 = b128 | {"training.label_delay": 5}
    items: list[tuple[str, str, dict, tuple[str, ...]]] = [
        ("online_mlp@d5", "online_mlp", ov("online_mlp") | d5, ALL_DATASETS),
        ("agem@d5", "agem", ov("agem") | d5, ALL_DATASETS),
        ("ewc@d5", "online_ewc_v2", ov("online_ewc_v2") | d5, ALL_DATASETS),
        ("hat@d5", "hat_adapted", ov("hat_adapted") | d5, ALL_DATASETS),
        ("gbdt@d5", "gbdt_adapted", ov("gbdt_adapted") | d5, ALL_DATASETS),
        ("aoc_ids@d5", "aoc_ids_adapted", ov("aoc_ids_adapted") | d5, ALL_DATASETS),
        ("cnd_ids@d5", "cnd_ids_adapted", ov("cnd_ids_adapted") | d5, ALL_DATASETS),
        ("soul@d5", "soul_adapted", ov("soul_adapted") | d5, ALL_DATASETS),
    ]
    # Classifier-agnostic pairings: HAT, GBDT, SOUL (ARF on new datasets is in e5; add missing ARF pairings here)
    for tag, method in (("hat", "hat_adapted"), ("gbdt", "gbdt_adapted")):
        base = ov(method) | b128
        for lane in ("uniform", "representative", "purity"):
            items.append((f"{tag}+{lane}@d5_k16", method, base | _lane(5, 16, lane), ALL_DATASETS))
    arf_base = ov("arf_adapted") | b128
    for lane in ("uniform", "representative", "purity"):
        items.append((f"arf+{lane}@d5_k16", "arf_adapted", arf_base | _lane(5, 16, lane), NEW_DATASETS))
    soul_base = ov("soul_adapted") | b128
    items.append(("soul+purity@d5_k16", "soul_adapted", soul_base | _lane(5, 16, "purity"), ALL_DATASETS))
    return items


def suite_e2_latency_window(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Causal sub-window verification latency tau and window-size sensitivity n."""
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    items: list[tuple[str, str, dict, tuple[str, ...]]] = []

    # 1. Sub-window verification turnaround tau in {0.25, 0.50, 0.75}
    for pct, tau in ((25, 0.25), (50, 0.50), (75, 0.75)):
        for lane in ("purity", "representative"):
            items.append(
                (
                    f"er+{lane}@d5_k16_tau{pct}",
                    "experience_replay",
                    er | _lane(5, 16, lane, **{"baselines.fast_lane_subwindow_delay": tau}),
                    ALL_DATASETS,
                )
            )
    items.append(
        (
            "er+uniform_knn@d5_k16_tau50",
            "experience_replay",
            er | _lane(5, 16, "uniform_knn", **{"baselines.fast_lane_subwindow_delay": 0.50}),
            ALL_DATASETS,
        )
    )

    # 2. Window-size sensitivity n in {1024, 2048, 8192} on identical post-warmup flows
    # Regime A: Constant wall-clock analyst rate (B/n = 128/4096, k/n = 16/4096) and constant wall-clock bulk delay
    rate_specs = (
        (1024, 32, 4, 20),
        (2048, 64, 8, 10),
        (8192, 256, 32, 2),
    )
    er_raw = ov("experience_replay")
    for w_size, b_tot, k_fast, d_win in rate_specs:
        w_ov = {"data.regranulate_window_size": w_size, "baselines.update_label_budget": b_tot}
        items.append((f"er@w{w_size}_rate", "experience_replay", er_raw | w_ov | {"training.label_delay": d_win}, ALL_DATASETS))
        for lane in ("uniform", "representative", "purity"):
            extra = {"baselines.fast_lane_clusters": max(2, k_fast)} if lane == "representative" else {}
            items.append(
                (
                    f"er+{lane}@w{w_size}_rate",
                    "experience_replay",
                    er_raw | w_ov | _lane(d_win, k_fast, lane, **extra),
                    ALL_DATASETS,
                )
            )

    # Regime B: Fixed per-window budget (B=128, k=16, d=5) across n in {1024, 2048, 8192}
    for w_size in (1024, 2048, 8192):
        w_ov = {"data.regranulate_window_size": w_size, "baselines.update_label_budget": 128}
        items.append((f"er@w{w_size}_fixed", "experience_replay", er_raw | w_ov | {"training.label_delay": 5}, ALL_DATASETS))
        for lane in ("representative", "purity"):
            items.append(
                (
                    f"er+{lane}@w{w_size}_fixed",
                    "experience_replay",
                    er_raw | w_ov | _lane(5, 16, lane),
                    ALL_DATASETS,
                )
            )
    return items


def suite_e3_adaptive_k(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Unsupervised Adaptive-K_t versus fixed K grid across budgets and analyst errors."""
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    adapt = {"baselines.fast_lane_k_rule": "adaptive"}
    items: list[tuple[str, str, dict, tuple[str, ...]]] = [
        ("er+purity_kadapt@d5_k16", "experience_replay", er | _lane(5, 16, "purity", **adapt), ALL_DATASETS),
        (
            "er+purity_kadapt@d5_k16_noise10",
            "experience_replay",
            er | _lane(5, 16, "purity", **adapt, **{"baselines.fast_lane_label_noise": 0.10}),
            ALL_DATASETS,
        ),
        (
            "er+purity_kadapt@d5_k16_group10",
            "experience_replay",
            er | _lane(5, 16, "purity", **adapt, **{"baselines.fast_lane_noise_model": "group", "baselines.fast_lane_label_noise": 0.10}),
            ALL_DATASETS,
        ),
    ]
    for fast in (4, 8, 32):
        items.append((f"er+purity_kadapt@d5_k{fast}", "experience_replay", er | _lane(5, fast, "purity", **adapt), ALL_DATASETS))
    for k_fixed in (2, 4, 16, 32):
        items.append(
            (
                f"er+purity@d5_k16_c{k_fixed}",
                "experience_replay",
                er | _lane(5, 16, "purity", **{"baselines.fast_lane_clusters": k_fixed}),
                UNSEEN_DATASETS,
            )
        )
    return items


def suite_e4_cost(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Heterogeneous analyst verification cost models (subtype complexity & boundary ambiguity)."""
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    items: list[tuple[str, str, dict, tuple[str, ...]]] = []
    c2 = {"baselines.fast_lane_cost_model": "complexity", "baselines.fast_lane_high_cost": 2}
    c3 = {"baselines.fast_lane_cost_model": "complexity", "baselines.fast_lane_high_cost": 3}
    b2 = {"baselines.fast_lane_cost_model": "boundary", "baselines.fast_lane_high_cost": 2}
    n10 = {"baselines.fast_lane_label_noise": 0.10}

    for lane in ("uniform", "uniform_knn", "hierarchical", "representative", "purity"):
        items.append((f"er+{lane}@d5_k16_cost_complex2", "experience_replay", er | _lane(5, 16, lane, **c2), ALL_DATASETS))
    for lane in ("representative", "purity"):
        items.append((f"er+{lane}@d5_k16_cost_complex2_noise10", "experience_replay", er | _lane(5, 16, lane, **c2, **n10), ALL_DATASETS))
        items.append((f"er+{lane}@d5_k16_cost_complex3", "experience_replay", er | _lane(5, 16, lane, **c3), ALL_DATASETS))
    for lane in ("uniform", "representative", "purity"):
        items.append((f"er+{lane}@d5_k16_cost_bound2", "experience_replay", er | _lane(5, 16, lane, **b2), ALL_DATASETS))
    for lane in ("representative", "purity"):
        items.append((f"er+{lane}@d5_k16_cost_bound2_noise10", "experience_replay", er | _lane(5, 16, lane, **b2, **n10), ALL_DATASETS))
    return items


def suite_e5_new_datasets(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Complete core, delay, noise, prospective, memory, budget and acceptance matrix on new datasets."""
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    arf = ov("arf_adapted") | {"baselines.update_label_budget": 128}
    items: list[tuple[str, str, dict, tuple[str, ...]]] = [
        ("er@d0", "experience_replay", er | {"training.label_delay": 0}, NEW_DATASETS),
        ("er+representative@d0_k16", "experience_replay", er | _lane(0, 16, "representative"), NEW_DATASETS),
        ("er+purity@d0_k16", "experience_replay", er | _lane(0, 16, "purity"), NEW_DATASETS),
        ("er@d5", "experience_replay", er | {"training.label_delay": 5}, NEW_DATASETS),
        ("er_iwms@d5", "experience_replay", er | {"training.label_delay": 5, "baselines.replay_sampling": "iwms"}, NEW_DATASETS),
        ("er_uncertainty@d5", "experience_replay", er | {"training.label_delay": 5, "baselines.query_policy": "uncertainty"}, NEW_DATASETS),
        ("arf@d5", "arf_adapted", arf | {"training.label_delay": 5}, NEW_DATASETS),
    ]
    for lane in ("anomaly", "uniform", "self_train", "ilab", "uniform_knn", "hierarchical", "representative", "purity"):
        items.append((f"er+{lane}@d5_k16", "experience_replay", er | _lane(5, 16, lane), NEW_DATASETS))

    # Delay sweep d in {1, 2, 10}
    for d in (1, 2, 10):
        items.append((f"er@d{d}", "experience_replay", er | {"training.label_delay": d}, NEW_DATASETS))
        for lane in ("uniform", "representative", "purity"):
            items.append((f"er+{lane}@d{d}_k16", "experience_replay", er | _lane(d, 16, lane), NEW_DATASETS))

    # Analyst error models at 10%
    for lane in ("uniform_knn", "hierarchical", "representative", "purity"):
        items.append((f"er+{lane}@d5_k16_noise10", "experience_replay", er | _lane(5, 16, lane, **{"baselines.fast_lane_label_noise": 0.10}), NEW_DATASETS))
        items.append(
            (
                f"er+{lane}@d5_k16_group10",
                "experience_replay",
                er | _lane(5, 16, lane, **{"baselines.fast_lane_noise_model": "group", "baselines.fast_lane_label_noise": 0.10}),
                NEW_DATASETS,
            )
        )

    # Prospective h in {1, 2} and cross-window memory
    for lane in ("representative", "purity"):
        for h in (1, 2):
            items.append((f"er+{lane}@d5_k16_h{h}", "experience_replay", er | _lane(5, 16, lane, **{"baselines.fast_lane_horizon": h}), NEW_DATASETS))
        items.append((f"er+{lane}_m2@d5_k16", "experience_replay", er | _lane(5, 16, lane, **{"baselines.fast_lane_memory": 2}), NEW_DATASETS))
        items.append(
            (
                f"er+{lane}_m2@d5_k16_noise10",
                "experience_replay",
                er | _lane(5, 16, lane, **{"baselines.fast_lane_memory": 2, "baselines.fast_lane_label_noise": 0.10}),
                NEW_DATASETS,
            )
        )
        items.append(
            (
                f"er+{lane}_mc@d5_k16",
                "experience_replay",
                er | _lane(5, 16, lane, **{"baselines.fast_lane_memory": 1, "baselines.fast_lane_memory_check": True}),
                NEW_DATASETS,
            )
        )

    # Fast-budget sweep k in {4, 8, 32} and design/acceptance ablations
    for fast in (4, 8, 32):
        for lane in ("uniform", "purity"):
            items.append((f"er+{lane}@d5_k{fast}", "experience_replay", er | _lane(5, fast, lane), NEW_DATASETS))

    rules = {
        "one": {"baselines.fast_lane_test_labels": 1, "baselines.fast_lane_epsilon": certified_epsilon(1)},
        "majority": {"baselines.fast_lane_acceptance": "majority"},
    }
    noises = {
        "": {},
        "_noise10": {"baselines.fast_lane_label_noise": 0.10},
        "_group10": {"baselines.fast_lane_noise_model": "group", "baselines.fast_lane_label_noise": 0.10},
    }
    for rname, rextra in rules.items():
        for nsuf, nextra in noises.items():
            items.append((f"er+purity_{rname}@d5_k16{nsuf}", "experience_replay", er | _lane(5, 16, "purity", **rextra, **nextra), NEW_DATASETS))

    items.extend(
        [
            ("er+purity_nosplit@d5_k16", "experience_replay", er | _lane(5, 16, "purity", **{"baselines.fast_lane_split": False}), NEW_DATASETS),
            ("er+purity_all@d5_k16", "experience_replay", er | _lane(5, 16, "purity", **{"baselines.fast_lane_candidates": "all"}), NEW_DATASETS),
            ("er+purity_pseudo@d5_k16", "experience_replay", er | _lane(5, 16, "purity", **{"baselines.fast_lane_pseudo_labels": True}), NEW_DATASETS),
        ]
    )
    return items


def suite_e6_latency_cost(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Compare three rules given identical label timing and verification cost limits."""
    er = ov("experience_replay") | {"baselines.update_label_budget": 128}
    common = {
        "data.regranulate_window_size": 4096,
        "baselines.fast_lane_subwindow_delay": 0.50,
        "baselines.fast_lane_cost_model": "boundary",
        "baselines.fast_lane_high_cost": 2,
        "baselines.fast_lane_noise_model": "independent",
    }
    return [
        (
            f"er+{name}@d5_k16_tau50_cost_bound2{suffix}",
            "experience_replay",
            er | _lane(5, 16, lane, **common) | {
                "baselines.fast_lane_acceptance": acceptance,
                "baselines.fast_lane_label_noise": noise,
            },
            LATENCY_COST_DATASETS,
        )
        for name, lane, acceptance in (
            ("representative", "representative", "all"),
            ("purity", "purity", "all"),
            ("purity_majority", "purity", "majority"),
        )
        for suffix, noise in (("", 0.0), ("_noise10", 0.10))
    ]


def suite_e7_latency_controls(ov) -> list[tuple[str, str, dict, tuple[str, ...]]]:
    """Match E6's scoring suffix and isolate the effect of alarm propagation."""
    noisy_purity = "er+purity@d5_k16_tau50_cost_bound2_noise10"
    config = next(settings for name, _, settings, _ in suite_e6_latency_cost(ov) if name == noisy_purity)
    delayed = ov("experience_replay") | {
        "data.regranulate_window_size": 4096,
        "training.label_delay": 5,
        "baselines.update_label_budget": 128,
        "baselines.query_policy": "uniform",
        "baselines.fast_label_budget": 0,
        "baselines.fast_lane_subwindow_delay": 0.50,
    }
    return [
        ("er@d5_tau50_score_only", "experience_replay", delayed, LATENCY_COST_DATASETS),
        (
            "er+purity_no_suffix_alarms@d5_k16_tau50_cost_bound2_noise10",
            "experience_replay",
            config | {"baselines.fast_lane_suppress_suffix_alarms": True},
            LATENCY_COST_DATASETS,
        ),
    ]


def build_jobs(args) -> list[dict]:
    ov = _base_overrides(args.selection)
    builders = {
        "e1_sota": suite_e1_sota,
        "e2_latency_window": suite_e2_latency_window,
        "e3_adaptive_k": suite_e3_adaptive_k,
        "e4_cost": suite_e4_cost,
        "e5_new_datasets": suite_e5_new_datasets,
        "e6_latency_cost": suite_e6_latency_cost,
        "e7_latency_controls": suite_e7_latency_controls,
    }
    chosen_suites = ORIGINAL_SUITES if args.suite == "all" else (args.suite,)
    filter_datasets = set(args.datasets) if args.datasets else set(ALL_DATASETS)
    model_seeds = MODEL_SEEDS[: args.models_per_stream]

    seen_keys: set[tuple[str, int, int, str]] = set()
    jobs: list[dict] = []
    for s_name in chosen_suites:
        for condition, method, overrides, datasets in builders[s_name](ov):
            if args.conditions and condition not in set(args.conditions):
                continue
            for ds in datasets:
                if ds not in filter_datasets:
                    continue
                seeds = DATASET_SEEDS[ds][: args.seeds_per_dataset]
                for s_seed in seeds:
                    stream = str(Path(args.prepared_root) / "natural" / ds / SCENARIO / f"stream_seed{s_seed}.npz")
                    for m_seed in model_seeds:
                        key = (ds, s_seed, m_seed, condition)
                        if key in seen_keys:
                            continue
                        seen_keys.add(key)
                        jobs.append(
                            {
                                "stage": "jtit_r1",
                                "suite": s_name,
                                "dataset": ds,
                                "scenario": SCENARIO,
                                "stream_seed": s_seed,
                                "model_seed": m_seed,
                                "method": method,
                                "condition": condition,
                                "overrides": overrides,
                                "stream": stream,
                            }
                        )
    return jobs


def configure_job(args, job: dict):
    cfg = copy.deepcopy(load_config(args.config))
    metadata = inspect_prepared(job["stream"])
    cfg.data.source = "prepared_npz"
    cfg.data.path = str(Path(job["stream"]).resolve())
    cfg.data.scenario = job["scenario"]
    cfg.data.random_seed = cfg.data.stream_seed = job["stream_seed"]
    cfg.data.n_windows = metadata["n_windows"]
    cfg.data.window_size = metadata["window_size"]
    cfg.data.n_features = metadata["n_features"]
    cfg.training.model_seed = job["model_seed"]
    cfg.training.device = args.device
    cfg.training.num_threads = args.threads
    cfg.dasp.baseline = job["method"]
    cfg.original_review.enabled = False
    cfg.baselines.update_label_budget = 128
    apply_overrides(cfg, job["overrides"])
    cfg.output.directory = str(Path(args.output_root) / "jtit_r1" / job["dataset"] / job["scenario"])
    cfg.output.run_name = f"{job['condition']}_stream{job['stream_seed']}_model{job['model_seed']}"
    cfg.output.save_checkpoints = False
    return cfg


def run_identity(cfg) -> dict:
    record = identity(cfg)
    record["runner"] = {"version": VERSION, "sha256": sha256(ROOT / "tools" / "run_jtit_revision.py")}
    return record


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def run(args) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.threads))

    jobs = build_jobs(args)
    shard = parse_shard(args.shard)
    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    selected = shard_jobs(jobs, shard)

    plan_path = root / f"jtit_r1_{args.suite}_plan.json"
    if shard is None or not plan_path.exists():
        try:
            _atomic_write_json(
                plan_path,
                {
                    "version": VERSION,
                    "suite": args.suite,
                    "planned_runs": len(jobs),
                    "environment": {
                        "platform": platform.platform(),
                        "processor": platform.processor(),
                        "python": sys.version.split()[0],
                    },
                    "jobs": jobs,
                },
            )
        except PermissionError:
            pass  # concurrent Windows shard already replacing plan file

    print(f"[{args.suite}] total planned runs: {len(jobs)}; this worker: {len(selected)}", flush=True)
    if args.preflight:
        streams = sorted({job["stream"] for job in selected})
        for stream in streams:
            inspect_prepared(stream)
        print(f"preflight OK: {len(streams)} prepared stream files verified", flush=True)
    if not args.execute:
        return

    completed_file = (
        root / f"jtit_r1_{args.suite}_completed.json"
        if shard is None
        else root / f"jtit_r1_{args.suite}_completed.shard{shard[0]}of{shard[1]}.json"
    )
    completed = []
    t0 = time.perf_counter()
    for index, job in enumerate(selected, 1):
        cfg = configure_job(args, job)
        destination = Path(cfg.output.directory) / cfg.output.run_name
        provenance = run_identity(cfg)
        if (destination / "COMPLETE").is_file():
            if not args.resume:
                raise FileExistsError(f"{destination}: completed run exists; pass --resume")
            summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
        else:
            if destination.exists() and any(destination.iterdir()):
                # Clean up interrupted partial run directory automatically on --resume
                if args.resume:
                    for stale in destination.iterdir():
                        if stale.is_file():
                            stale.unlink()
                else:
                    raise FileExistsError(f"{destination}: partial run exists; pass --resume")
            result = StreamingExperiment(cfg).run()
            summary = result.summary
            _atomic_write_json(destination / "provenance.json", provenance)
            names = ["windows.csv", "summary.json", "config.yaml", "provenance.json"]
            receipt = {"version": VERSION, "files": {name: sha256(destination / name) for name in names}}
            _atomic_write_json(destination / "COMPLETE", receipt)
        completed.append(dict(job) | {"summary": summary})
        if index % 20 == 0 or index == len(selected):
            _atomic_write_json(completed_file, completed)
        elapsed = time.perf_counter() - t0
        rate = elapsed / index
        eta_min = rate * (len(selected) - index) / 60.0
        print(
            f"[{index}/{len(selected)}] {job['condition']} {job['dataset']} "
            f"s{job['stream_seed']}/m{job['model_seed']} "
            f"F1={summary['mean_macro_f1']:.4f} ({rate:.1f}s/run, ETA {eta_min:.1f}m)",
            flush=True,
        )


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suite", default="all", choices=SUITES)
    p.add_argument("--config", type=Path, default=ROOT / "configs/modular_dasp_main.yaml")
    p.add_argument("--selection", type=Path, default=ROOT / "results_snapshot/dev/dev_selection.json")
    p.add_argument("--prepared-root", type=Path, default=Path("prepared_streams_v2"))
    p.add_argument("--output-root", type=Path, default=Path("results/jtit_revision"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--shard", help="K/N shard specification, e.g. 1/28")
    p.add_argument("--datasets", nargs="+", choices=ALL_DATASETS)
    p.add_argument("--conditions", nargs="+")
    p.add_argument("--seeds-per-dataset", type=int, default=3)
    p.add_argument("--models-per-stream", type=int, default=5)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
