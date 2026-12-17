"""Aggregate and statistically test all JTIT Round-1 revision experiments.

Reads completed run directories under ``<results>/jtit_r1`` and merges them with
the historical 5-dataset snapshots in ``results_snapshot/`` so every table and
figure in the revised manuscript comes from one auditable snapshot folder:
``results_snapshot/jtit_r1/``.

Outputs:
  * ``jtit_r1_runs.csv``          : per-run unqueried Macro-F1, benign FPR, burst
                                    detection/latency, budget spent, chosen K_t, timing.
  * ``jtit_r1_summary.csv``       : per-(dataset, condition) means and stream ranges.
  * ``stream_contrasts.csv``      : paired stream-level differences across all 7 datasets.
  * ``statistical_tests.json``    : Friedman test + Iman-Davenport F + Nemenyi CD +
                                    two-sided Wilcoxon signed-rank with Holm-Bonferroni
                                    step-down correction + 95% bootstrap CI + Bayesian
                                    signed-rank ROPE (+-0.01) across independent streams.
  * ``friedman_ranks.csv``        : average ranks across the 21 disjoint streams and 7 datasets.
  * ``burst_volume_recall.csv``   : attack recall stratified by episode flow volume
                                    (1-9 rare, 10-49 small, 50-199 medium, >=200 large).
  * ``adaptive_k_diagnostics.csv``: mean/IQR of unsupervised K_t and runtime per window.
  * ``hardware_timing.json``      : CPU/OS/software provenance and per-window wall-clock times.

    python tools/analyze_jtit_revision.py --results results/jtit_revision \
        --output-dir results_snapshot/jtit_r1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from tools.analyze_dasp_v2 import (  # noqa: E402
    VERIFY2_METRICS,
    bayesian_signed_rank,
    holm,
    verify2_run_metrics,
)
from tools.run_jtit_revision import (  # noqa: E402
    ALL_DATASETS, DATASET_SEEDS, MODEL_SEEDS, SCENARIO, suite_e4_cost,
)

RUN_KEY = ["dataset", "stream_seed", "model_seed", "condition"]
TIMING_COLUMNS = [
    "fast_lane_seconds_per_window", "window_total_seconds_mean", "window_total_seconds_p95",
]

VOLUME_BINS = (
    ("1-9 (rare)", 1, 9),
    ("10-49 (small)", 10, 49),
    ("50-199 (medium)", 50, 199),
    ("200+ (large)", 200, 10**9),
)

MAIN_METHODS_FOR_FRIEDMAN = (
    "er@d5",
    "er_iwms@d5",
    "er_uncertainty@d5",
    "arf@d5",
    "online_mlp@d5",
    "agem@d5",
    "ewc@d5",
    "hat@d5",
    "gbdt@d5",
    "aoc_ids@d5",
    "cnd_ids@d5",
    "soul@d5",
    "er+anomaly@d5_k16",
    "er+uniform@d5_k16",
    "er+uniform_knn@d5_k16",
    "er+hierarchical@d5_k16",
    "er+representative@d5_k16",
    "er+purity@d5_k16",
    "er+purity_kadapt@d5_k16",
)


def _extra_window_diagnostics(run_dir: Path, *, cost_budget: int | None = None) -> dict[str, float]:
    w = pd.read_csv(run_dir / "windows.csv")
    ev = w[~w["warmup"].astype(bool)]
    if cost_budget is not None:
        spent = ev.get("fast_budget_spent", pd.Series(np.nan, index=ev.index))
        if ev.empty or not spent.between(0, cost_budget).all():
            raise ValueError(f"{run_dir}: missing or out-of-budget fast-lane costs (limit {cost_budget})")
    phases = ev.reindex(columns=["prediction_decision_seconds", "update_seconds"]).copy()
    phases["fast_lane_seconds"] = ev.get(
        "fast_lane_seconds", np.nan if "fast_lane" in ev else 0.0,
    )
    out = dict.fromkeys(TIMING_COLUMNS, np.nan)
    if not ev.empty and np.isfinite(phases.to_numpy()).all() and phases.ge(0).all().all():
        total_sec = phases.sum(axis=1)
        out.update(
            fast_lane_seconds_per_window=float(phases["fast_lane_seconds"].mean()),
            window_total_seconds_mean=float(total_sec.mean()),
            window_total_seconds_p95=float(total_sec.quantile(0.95)),
        )
    if "fast_k_used" in ev:
        vals = ev["fast_k_used"].dropna()
        out["fast_k_used_mean"] = float(vals.mean()) if len(vals) else np.nan
        out["fast_k_used_min"] = float(vals.min()) if len(vals) else np.nan
        out["fast_k_used_max"] = float(vals.max()) if len(vals) else np.nan
    if "fast_labels" in ev:
        out["fast_labels_mean"] = float(ev["fast_labels"].dropna().mean())
    if "fast_budget_spent" in ev:
        out["fast_budget_spent_mean"] = float(ev["fast_budget_spent"].dropna().mean())
    return out


def _burst_volume_rows(run_dir: Path, dataset: str, condition: str, stream_seed: int, model_seed: int) -> list[dict]:
    w = pd.read_csv(run_dir / "windows.csv")
    ev = w[~w["warmup"].astype(bool)]
    prefix = "uq_" if any(c.startswith("uq_subtype_support_") for c in ev.columns) else ""
    sup_cols = [c for c in ev.columns if c.startswith(f"{prefix}subtype_support_")]
    if not sup_cols:
        return []
    acc = {label: [0.0, 0.0, 0] for label, _, _ in VOLUME_BINS}
    for col in sup_cols:
        slug = col[len(f"{prefix}subtype_support_") :]
        if slug == "benign":
            continue
        rec_col = f"{prefix}subtype_recall_{slug}"
        if rec_col not in ev.columns:
            continue
        sup = ev[col].fillna(0.0).to_numpy(float)
        rec = ev[rec_col].fillna(0.0).to_numpy(float)
        for s_val, r_val in zip(sup, rec):
            if s_val <= 0:
                continue
            for label, lo, hi in VOLUME_BINS:
                if lo <= s_val <= hi:
                    acc[label][0] += s_val
                    acc[label][1] += s_val * r_val
                    acc[label][2] += 1
                    break
    rows = []
    for label, _, _ in VOLUME_BINS:
        tot_sup, tot_det, episodes = acc[label]
        if tot_sup > 0:
            rows.append(
                {
                    "dataset": dataset,
                    "condition": condition,
                    "stream_seed": stream_seed,
                    "model_seed": model_seed,
                    "volume_bin": label,
                    "episodes": episodes,
                    "support": tot_sup,
                    "detected": tot_det,
                    "recall": tot_det / tot_sup,
                }
            )
    return rows


def scan_new_runs(
    results_root: Path, *, cost_budgets: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    stage_root = results_root / "jtit_r1"
    run_rows, vol_rows = [], []
    env_info: dict = {}
    if not stage_root.exists():
        return pd.DataFrame(), pd.DataFrame(), env_info

    for ds_dir in sorted(stage_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        scen_dir = ds_dir / SCENARIO
        if not scen_dir.is_dir():
            continue
        for run_dir in sorted(scen_dir.iterdir()):
            if not (run_dir / "COMPLETE").is_file():
                continue
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            if not env_info and "environment" in summary:
                env_info = dict(summary["environment"])
            name = run_dir.name
            if "_stream" not in name or "_model" not in name:
                continue
            cond_part, tail = name.split("_stream", 1)
            s_str, m_str = tail.split("_model", 1)
            s_seed, m_seed = int(s_str), int(m_str)
            record = {
                "dataset": ds_dir.name,
                "scenario": SCENARIO,
                "stream_seed": s_seed,
                "model_seed": m_seed,
                "method": summary.get("method", ""),
                "condition": cond_part,
            }
            metrics = verify2_run_metrics(results_root, {"stage": "jtit_r1", **record})
            cost_budget = None if cost_budgets is None else cost_budgets.get(cond_part)
            extra = _extra_window_diagnostics(run_dir, cost_budget=cost_budget)
            run_rows.append(record | metrics | extra)
            vol_rows.extend(_burst_volume_rows(run_dir, ds_dir.name, cond_part, s_seed, m_seed))
    return pd.DataFrame(run_rows), pd.DataFrame(vol_rows), env_info


def load_historical_snapshots(snap_root: Path) -> pd.DataFrame:
    frames = []
    candidates = [
        snap_root / "revision_20261113/revision_runs.csv",
        snap_root / "revision_20261113/acceptance_runs.csv",
        snap_root / "revision_20261113/memory_runs.csv",
        snap_root / "audit_20261112/audit/audit_runs.csv",
        snap_root / "audit_20261112/audit_heldout/audit_runs.csv",
    ]
    for path in candidates:
        if path.is_file():
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=RUN_KEY, keep="first")
    return merged


def paired_timing_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Only compare measurements recorded together for the same run."""
    timing = runs.reindex(columns=TIMING_COLUMNS)
    eligible = np.isfinite(timing).all(axis=1) & timing.ge(0).all(axis=1)
    return runs.loc[eligible]


def timing_report(runs: pd.DataFrame, environment: dict) -> dict:
    paired = paired_timing_runs(runs)
    records = []
    if not paired.empty:
        grouped = paired.groupby("condition")
        means = grouped[TIMING_COLUMNS].mean()
        means["runs"] = grouped.size()
        means["datasets"] = grouped["dataset"].nunique()
        records = means.reset_index().to_dict(orient="records")
    return {
        "environment": environment,
        "scope": (
            "Post-warm-up windows from runs with all phase timings. Total sums "
            "prediction/decision, fast lane, and update attributed to the labeled window. "
            "Means and per-run p95 values are averaged across the same runs per condition."
        ),
        "per_condition_seconds": records,
    }


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        c for c in [*VERIFY2_METRICS, "suffix_macro_f1", "suffix_benign_fpr",
                    "suffix_attack_recall", "window_total_seconds_mean", "fast_k_used_mean",
                    "fast_labels_mean", "fast_budget_spent_mean"] if c in runs.columns
    ]
    runs = runs.copy()
    incomplete = ~runs.index.isin(paired_timing_runs(runs).index)
    runs.loc[incomplete, TIMING_COLUMNS] = np.nan
    g = runs.groupby(["dataset", "condition"])
    stream = runs.groupby(["dataset", "condition", "stream_seed"])[["uq_macro_f1", "uq_benign_fpr"]].mean()
    rng = stream.groupby(["dataset", "condition"]).agg(["min", "max", "std"])
    rng.columns = [f"{a}_stream_{b}" for a, b in rng.columns]
    out = g[metric_cols].mean().join(rng).join(g.size().rename("runs")).reset_index()
    out["uq_macro_f1_half_range"] = 0.5 * (out["uq_macro_f1_stream_max"] - out["uq_macro_f1_stream_min"])
    out["uq_benign_fpr_half_range"] = 0.5 * (out["uq_benign_fpr_stream_max"] - out["uq_benign_fpr_stream_min"])
    return out


def compute_stream_contrasts(runs: pd.DataFrame, reference: str = "er+purity@d5_k16") -> pd.DataFrame:
    means = runs.groupby(["dataset", "stream_seed", "condition"])[["uq_macro_f1", "uq_benign_fpr"]].mean()
    conditions = sorted(c for c in set(runs["condition"]) if c != reference)
    datasets = [d for d in ALL_DATASETS if d in set(runs["dataset"])]
    rows = []
    for cond in conditions:
        for ds in datasets:
            try:
                a = means.xs((ds, reference), level=("dataset", "condition"))
                b = means.xs((ds, cond), level=("dataset", "condition"))
            except KeyError:
                continue
            d = (a - b).dropna()
            if not len(d):
                continue
            rows.append(
                {
                    "reference": reference,
                    "comparator": cond,
                    "dataset": ds,
                    "streams": int(len(d)),
                    "f1_diff_ref_minus_comp_mean": float(d["uq_macro_f1"].mean()),
                    "f1_diff_ref_minus_comp_min": float(d["uq_macro_f1"].min()),
                    "f1_diff_ref_minus_comp_max": float(d["uq_macro_f1"].max()),
                    "fpr_diff_ref_minus_comp_mean": float(d["uq_benign_fpr"].mean()),
                    "fpr_diff_ref_minus_comp_min": float(d["uq_benign_fpr"].min()),
                    "fpr_diff_ref_minus_comp_max": float(d["uq_benign_fpr"].max()),
                }
            )
    return pd.DataFrame(rows)


def compute_statistical_tests(runs: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Friedman test, Nemenyi CD, and Holm-corrected Wilcoxon signed-rank + Bayesian ROPE."""
    stream_means = (
        runs.groupby(["dataset", "stream_seed", "condition"])[["uq_macro_f1", "uq_benign_fpr"]]
        .mean()
        .reset_index()
    )
    stream_means["stream_id"] = stream_means["dataset"] + "::" + stream_means["stream_seed"].astype(str)

    # 1. Friedman omnibus test across methods present on common streams
    present = [m for m in MAIN_METHODS_FOR_FRIEDMAN if m in set(stream_means["condition"])]
    piv_f1 = stream_means[stream_means["condition"].isin(present)].pivot(
        index="stream_id", columns="condition", values="uq_macro_f1"
    )
    # Keep methods available on the maximum complete block of streams, or drop incomplete columns
    if "er+purity@d5_k16" in piv_f1.columns:
        valid_streams = piv_f1["er+purity@d5_k16"].dropna().index
        piv_sub = piv_f1.loc[valid_streams].dropna(axis=1, how="any")
    else:
        piv_sub = piv_f1.dropna(axis=0, how="any")

    friedman_info: dict = {}
    rank_df = pd.DataFrame()
    if piv_sub.shape[0] >= 3 and piv_sub.shape[1] >= 3:
        n_units, k_methods = piv_sub.shape
        stat, p_val = stats.friedmanchisquare(*[piv_sub[col].to_numpy() for col in piv_sub.columns])
        denom = max(1e-12, n_units * (k_methods - 1) - stat)
        iman_f = ((n_units - 1) * stat) / denom
        p_iman = float(1.0 - stats.f.cdf(iman_f, k_methods - 1, (k_methods - 1) * (n_units - 1)))
        ranks = piv_sub.rank(axis=1, ascending=False, method="average")
        avg_ranks = ranks.mean(axis=0).sort_values()
        # Nemenyi q_alpha at alpha=0.05 via studentized range distribution / sqrt(2)
        q_alpha = float(stats.studentized_range.ppf(0.95, k_methods, np.inf) / math.sqrt(2.0))
        nemenyi_cd = float(q_alpha * math.sqrt(k_methods * (k_methods + 1) / (6.0 * n_units)))
        friedman_info = {
            "unit": "independent_disjoint_stream",
            "n_streams": int(n_units),
            "k_methods": int(k_methods),
            "friedman_chi2": float(stat),
            "friedman_p": float(p_val),
            "iman_davenport_f": float(iman_f),
            "iman_davenport_p": p_iman,
            "nemenyi_cd_alpha05": nemenyi_cd,
            "average_ranks": {k: float(v) for k, v in avg_ranks.items()},
        }
        rank_df = avg_ranks.rename("avg_rank_f1").reset_index().rename(columns={"condition": "method"})

    # 2. Pairwise Wilcoxon signed-rank + Holm + 95% bootstrap CI + Bayesian ROPE vs er+purity@d5_k16
    target = "er+purity@d5_k16"
    pairwise_records = []
    if target in set(stream_means["condition"]):
        ref_f1 = stream_means[stream_means["condition"] == target].set_index("stream_id")["uq_macro_f1"]
        ref_fpr = stream_means[stream_means["condition"] == target].set_index("stream_id")["uq_benign_fpr"]
        comparators = sorted(c for c in set(stream_means["condition"]) if c != target)
        raw_p_f1, raw_p_fpr = [], []
        rng = np.random.default_rng(20261215)
        for comp in comparators:
            c_f1 = stream_means[stream_means["condition"] == comp].set_index("stream_id")["uq_macro_f1"]
            c_fpr = stream_means[stream_means["condition"] == comp].set_index("stream_id")["uq_benign_fpr"]
            common = ref_f1.index.intersection(c_f1.index)
            if len(common) < 3:
                continue
            d_f1 = (ref_f1.loc[common] - c_f1.loc[common]).to_numpy(float)
            d_fpr = (ref_fpr.loc[common] - c_fpr.loc[common]).to_numpy(float)

            def _wilcoxon_p(diff: np.ndarray) -> float:
                nz = diff[np.abs(diff) > 1e-12]
                if len(nz) < 3:
                    return 1.0
                return float(stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)

            p1 = _wilcoxon_p(d_f1)
            p2 = _wilcoxon_p(d_fpr)
            boots = np.asarray([rng.choice(d_f1, size=len(d_f1), replace=True).mean() for _ in range(2000)])
            rope_res = bayesian_signed_rank(d_f1, rope=0.01)
            raw_p_f1.append(p1)
            raw_p_fpr.append(p2)
            pairwise_records.append(
                {
                    "target": target,
                    "comparator": comp,
                    "n_streams": int(len(common)),
                    "f1_diff_mean_target_minus_comp": float(d_f1.mean()),
                    "f1_diff_median": float(np.median(d_f1)),
                    "f1_ci95_low": float(np.quantile(boots, 0.025)),
                    "f1_ci95_high": float(np.quantile(boots, 0.975)),
                    "f1_target_wins": int((d_f1 > 0).sum()),
                    "f1_wilcoxon_p": p1,
                    "f1_bayes_p_target_better": float(rope_res["p_condition_better"]),
                    "f1_bayes_p_equivalent": float(rope_res["p_practically_equivalent"]),
                    "f1_bayes_p_target_worse": float(rope_res["p_condition_worse"]),
                    "fpr_diff_mean_target_minus_comp": float(d_fpr.mean()),
                    "fpr_target_lower_streams": int((d_fpr < 0).sum()),
                    "fpr_wilcoxon_p": p2,
                }
            )
        if pairwise_records:
            adj_f1 = holm(raw_p_f1)
            adj_fpr = holm(raw_p_fpr)
            for rec, a1, a2 in zip(pairwise_records, adj_f1, adj_fpr):
                rec["f1_holm_p"] = float(a1)
                rec["fpr_holm_p"] = float(a2)

    return {"friedman": friedman_info, "pairwise_vs_purity": pairwise_records}, rank_df


def load_cost_rerun(results_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Accept only a complete replacement of the original heterogeneous-cost suite."""
    suite = suite_e4_cost(lambda _: {})
    budgets = {
        condition: overrides["baselines.fast_label_budget"]
        for condition, _, overrides, _ in suite
    }
    expected = {
        (dataset, stream_seed, model_seed, condition)
        for condition, _, _, datasets in suite
        for dataset in datasets
        for stream_seed in DATASET_SEEDS[dataset]
        for model_seed in MODEL_SEEDS
    }
    runs, volume, environment = scan_new_runs(results_root, cost_budgets=budgets)
    actual = set(runs[RUN_KEY].itertuples(index=False, name=None)) if not runs.empty else set()
    if actual != expected or len(runs) != len(expected):
        raise ValueError(
            f"{results_root}: expected {len(expected)} E4 cost runs, "
            f"{len(expected - actual)} missing, {len(actual - expected)} unexpected"
        )
    return runs, volume, environment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=ROOT / "results/jtit_revision")
    p.add_argument("--cost-rerun-results", type=Path, help="replace the E4 cost suite using a fresh complete run root")
    p.add_argument("--snapshots", type=Path, default=ROOT / "results_snapshot")
    p.add_argument("--output-dir", type=Path, default=ROOT / "results_snapshot/jtit_r1")
    p.add_argument("--no-historical", action="store_true", help="analyze only newly executed runs")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    new_runs, vol_df, env_info = scan_new_runs(Path(args.results))
    cost_env = None
    if args.cost_rerun_results is not None:
        if new_runs.empty:
            p.error("--cost-rerun-results requires the original JTIT run directory in --results")
        cost_runs, cost_volume, cost_env = load_cost_rerun(args.cost_rerun_results)
        cost_conditions = set(cost_runs["condition"])
        new_runs = pd.concat(
            [new_runs[~new_runs["condition"].isin(cost_conditions)], cost_runs], ignore_index=True,
        )
        if not vol_df.empty:
            vol_df = vol_df[~vol_df["condition"].isin(cost_conditions)]
        vol_df = pd.concat([vol_df, cost_volume], ignore_index=True)
    hist_runs = pd.DataFrame() if args.no_historical else load_historical_snapshots(Path(args.snapshots))

    if len(new_runs) and len(hist_runs):
        combined = pd.concat([new_runs, hist_runs], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=RUN_KEY, keep="first"
        )
    elif len(new_runs):
        combined = new_runs
    else:
        combined = hist_runs

    if not len(combined):
        raise SystemExit("No runs found to analyze.")

    combined.to_csv(out / "jtit_r1_runs.csv", index=False)
    sum_df = summarize(combined)
    sum_df.to_csv(out / "jtit_r1_summary.csv", index=False)
    contrasts_df = compute_stream_contrasts(combined)
    if len(contrasts_df):
        contrasts_df.to_csv(out / "stream_contrasts.csv", index=False)

    stat_payload, rank_df = compute_statistical_tests(combined)
    (out / "statistical_tests.json").write_text(json.dumps(stat_payload, indent=2), encoding="utf-8")
    if len(rank_df):
        rank_df.to_csv(out / "friedman_ranks.csv", index=False)
    if stat_payload["pairwise_vs_purity"]:
        pd.DataFrame(stat_payload["pairwise_vs_purity"]).to_csv(out / "pairwise_wilcoxon.csv", index=False)

    if len(vol_df):
        vol_sum = (
            vol_df.groupby(["dataset", "condition", "volume_bin"])[["episodes", "support", "detected"]]
            .sum()
            .reset_index()
        )
        vol_sum["recall"] = vol_sum["detected"] / vol_sum["support"].clip(lower=1.0)
        vol_sum.to_csv(out / "burst_volume_recall.csv", index=False)

    if "fast_k_used_mean" in combined.columns:
        k_sub = combined[combined["condition"].str.contains("kadapt|purity@d5_k16")].copy()
        if len(k_sub):
            k_sub.loc[~k_sub.index.isin(paired_timing_runs(k_sub).index), "fast_lane_seconds_per_window"] = np.nan
            k_diag = (
                k_sub.groupby(["dataset", "condition"])[
                    [c for c in ("uq_macro_f1", "uq_benign_fpr", "fast_k_used_mean", "fast_k_used_min", "fast_k_used_max", "fast_lane_seconds_per_window") if c in k_sub.columns]
                ]
                .mean()
                .reset_index()
            )
            k_diag.to_csv(out / "adaptive_k_diagnostics.csv", index=False)

    timing = timing_report(new_runs, env_info)
    if cost_env is not None:
        timing["cost_rerun_environment"] = cost_env
    (out / "hardware_timing.json").write_text(
        json.dumps(timing, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Analyzed {len(combined)} runs ({len(new_runs)} new, {len(combined) - len(new_runs)} historical) -> {out}")
    if stat_payload["friedman"]:
        f = stat_payload["friedman"]
        print(
            f"Friedman chi2={f['friedman_chi2']:.2f} (p={f['friedman_p']:.2e}), "
            f"Iman-Davenport F={f['iman_davenport_f']:.2f}, Nemenyi CD={f['nemenyi_cd_alpha05']:.3f}"
        )


if __name__ == "__main__":
    main()
