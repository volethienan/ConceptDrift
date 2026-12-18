"""Traceable descriptive reanalysis and local-pilot checks; no deployment inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("suffix_macro_f1", "suffix_benign_fpr", "suffix_attack_recall")


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def summarize_paired(rows, left, right, metric):
    selected = {}
    for r in rows:
        if r["condition"] not in (left, right):
            continue
        key = (r["dataset"], r["stream_seed"], r["model_seed"], r["condition"])
        if key in selected:
            raise ValueError(f"duplicate paired row {key}")
        selected[key] = float(r[metric])
    keys = {k[:3] for k in selected}
    if not keys:
        raise ValueError(f"no pairs for {left}, {right}")
    streams = defaultdict(list)
    for k in sorted(keys):
        if (*k, left) not in selected or (*k, right) not in selected:
            raise ValueError(f"missing pair {k}")
        streams[k[:2]].append(100 * (selected[(*k, left)] - selected[(*k, right)]))
    effects = {k: mean(v) for k, v in streams.items()}
    datasets = sorted({k[0] for k in effects})
    by_source = {d: mean(v for k, v in effects.items() if k[0] == d) for d in datasets}
    return dict(left=left, right=right, metric=metric, effect_pp=mean(effects.values()),
                stream_min_pp=min(effects.values()), stream_max_pp=max(effects.values()),
                positive_streams=sum(v > 0 for v in effects.values()),
                negative_streams=sum(v < 0 for v in effects.values()), n_streams=len(effects),
                n_sources=len(datasets), model_pairs_per_stream=sorted({len(v) for v in streams.values()}),
                by_source_pp=by_source,
                leave_one_source_out_pp={d: mean(v for k, v in effects.items() if k[0] != d)
                                          for d in datasets} if len(datasets) > 1 else {},
                inference_scope="descriptive on these captures; streams/models are not independent deployments")


def archived(output):
    e6 = read(ROOT / "results_snapshot/jtit_e6_latency_cost/jtit_r1_runs.csv")
    e7 = read(ROOT / "results_snapshot/jtit_e7_latency_controls/jtit_r1_runs.csv")
    prefix = "@d5_k16_tau50_cost_bound2"
    specs = [(e6, "er+purity" + prefix + noise, "er+" + comparator + prefix + noise)
             for noise in ("", "_noise10") for comparator in ("representative", "purity_majority")]
    specs.append((e7, "er+purity_no_suffix_alarms" + prefix + "_noise10", "er@d5_tau50_score_only"))
    effects = [summarize_paired(rows, a, b, metric) for rows, a, b in specs for metric in METRICS]
    manifest = []
    for p in sorted((ROOT / "results_snapshot").rglob("*")):
        if p.is_file() and p.suffix in (".csv", ".json") and output.resolve() not in p.resolve().parents:
            manifest.append(dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size,
                                 sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    report = dict(status="descriptive_reanalysis", comparisons=effects, snapshots=manifest,
                  unresolved=["analyst service times not measured", "native adapter reproduction not verified",
                              "E7 varies acquisition policy and timing together",
                              "later held-out rounds are not untouched confirmation"],
                  uncertainty="Stream min/max and leave-source-out are sensitivity summaries, not population CIs.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "archived_evidence.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["% Descriptive capture-conditional evidence; no independent-deployment CI."]
    for i, effect in enumerate(effects):
        lines.append(f"C{i+1} & {effect['effect_pp']:+.2f} & [{effect['stream_min_pp']:+.2f}, "
                     f"{effect['stream_max_pp']:+.2f}] & {effect['n_streams']} \\")
    (output / "closure_stream_ranges.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Archived reanalysis: {len(effects)} contrasts; {len(manifest)} source receipts")


def pooled(rows, prefix):
    tp, fn, fp, tn = (sum(int(float(r[f"{prefix}attack_{c}"])) for r in rows)
                      for c in ("tp", "fn", "fp", "tn"))
    f1 = mean((2*tp / max(1, 2*tp+fp+fn), 2*tn / max(1, 2*tn+fp+fn)))
    return dict(suffix_macro_f1=f1, suffix_benign_fpr=fp/max(1, fp+tn),
                suffix_attack_recall=tp/max(1, tp+fn), scored_flows=tp+fn+fp+tn,
                suffix_tp=tp, suffix_fn=fn, suffix_fp=fp, suffix_tn=tn)


def pilot(root, output):
    plan = json.loads((root / "pilot_plan.json").read_text())
    def job_key(job):
        return tuple(job[k] for k in ("dataset", "stream_seed", "model_seed", "condition"))

    pending = {job_key(job): job for job in plan["jobs"]}
    if len(pending) != len(plan["jobs"]):
        raise ValueError("duplicate planned job")
    results, timing_ledgers = [], {}
    for receipt_path in sorted(root.glob("runs/*/*/PILOT_COMPLETE.json")):
        receipt = json.loads(receipt_path.read_text())
        job = receipt["job"]
        if pending.pop(job_key(job), None) != job:
            raise ValueError(f"unexpected or duplicate receipt {receipt_path}")
        if set(receipt["files"]) != {"config.yaml", "summary.json", "windows.csv", "bulk_queries.json"}:
            raise ValueError(f"incomplete file manifest {receipt_path}")
        directory = receipt_path.parent
        for name, digest in receipt["files"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"receipt mismatch {directory / name}")
        rows = [r for r in read(directory / "windows.csv") if r["warmup"].lower() in ("false", "0")]
        if any(float(r["fast_budget_spent"]) > 16 for r in rows):
            raise ValueError("fast cost exceeded")
        stats = pooled(rows, "suffix_")
        stats.update({k: job[k] for k in ("dataset", "stream_seed", "model_seed", "condition")})
        stats.update(fast_labels_mean=mean(float(r["fast_labels"]) for r in rows),
                     fast_cost_mean=mean(float(r["fast_budget_spent"]) for r in rows),
                     k_mean=mean(float(r["fast_k_used"]) for r in rows),
                     fast_lane_seconds_mean=mean(float(r["fast_lane_seconds"]) for r in rows),
                     incomplete_mean=mean(float(r.get("fast_tests_incomplete") or 0) for r in rows),
                     exploration_cost_mean=mean(float(r.get("fast_exploration_spent") or 0) for r in rows))
        # Family counts remain separate: queried flows are excluded by uq_ columns.
        family_counts, volume_counts = {}, defaultdict(lambda: [0, 0])
        for support_key in rows[0]:
            if not support_key.startswith("uq_subtype_support_"):
                continue
            slug = support_key.removeprefix("uq_subtype_support_")
            supported = detected = 0
            for row in rows:
                n = int(float(row.get(support_key) or 0))
                hits = round(n * float(row.get("uq_subtype_recall_" + slug) or 0))
                total_volume = int(float(row.get("subtype_support_" + slug) or 0))
                size_bin = "1-9" if total_volume < 10 else "10-49" if total_volume < 50 else "50-199" if total_volume < 200 else "200+"
                supported += n
                detected += hits
                volume_counts[size_bin][0] += n
                volume_counts[size_bin][1] += hits
            family_counts[slug] = dict(support=supported, detected=detected,
                                      recall=detected/supported if supported else None)
        stats["family_counts"] = family_counts
        stats["volume_counts"] = {k: dict(support=v[0], detected=v[1], recall=v[1]/v[0] if v[0] else None)
                                  for k, v in volume_counts.items()}
        if job["condition"].startswith("timing_"):
            selector = job["overrides"]["baselines.fast_lane_fixed_selector"]
            delay = job["overrides"]["baselines.fast_lane_training_delay"]
            key = (job["dataset"], job["stream_seed"], job["model_seed"], selector)
            bulk = json.loads((directory / "bulk_queries.json").read_text())
            ledger = [(r["window"], json.loads(r["fast_query_ids"]), json.loads(r["fast_noisy_verdicts"]),
                       bulk[r["window"]]) for r in rows]
            if any(float(r["fast_alarms_added"]) != 0 for r in rows):
                raise ValueError("timing control propagated an alarm")
            timing_ledgers.setdefault(key, {})[delay] = ledger
        results.append(stats)
    if len(results) != len(plan["jobs"]):
        raise ValueError(f"incomplete pilot: {len(results)} of {len(plan['jobs'])}")
    repeated = {(r["dataset"], r["stream_seed"], r["model_seed"], r["condition"]): r for r in results}
    for key, row in repeated.items():
        other = repeated.get((*key[:3], "k_fixed8"))
        if key[3] == "coverage_largest_reserve0" and other is not None:
            if any(row[m] != other[m] for m in METRICS):
                raise ValueError(f"identical baseline configurations did not reproduce: {key[:3]}")
    for key, variants in timing_ledgers.items():
        if len(variants) != 2 or variants[0] != variants[5]:
            raise ValueError(f"timing acquisition/verdict/bulk mismatch: {key}")
    output.mkdir(parents=True, exist_ok=True)
    ledger_export = [dict(dataset=k[0], stream_seed=k[1], model_seed=k[2], selector=k[3],
                          timing_delays=[0, 5], acquisition_equal=True,
                          columns=["window", "fast_query_ids", "noisy_verdicts", "bulk_query_ids"],
                          acquisition=v[0]) for k, v in sorted(timing_ledgers.items())]
    (output / "matched_timing_ledgers.json").write_text(json.dumps(ledger_export, separators=(",", ":")), encoding="utf-8")
    effects = []
    for selector in ("uniform", "cluster_stratified"):
        if timing_ledgers:
            effects += [summarize_paired(results, f"timing_{selector}_delay0", f"timing_{selector}_delay5", m)
                        for m in METRICS]
    names = {r["condition"] for r in results}
    for a, b in (("coverage_size_stratified_reserve0", "coverage_largest_reserve0"),
                 ("coverage_largest_reserve4", "coverage_largest_reserve0"),
                 ("coverage_size_stratified_reserve4", "coverage_largest_reserve0"),
                 ("k_adaptive_legacy", "k_fixed8"), ("k_adaptive_cost_aware", "k_fixed8")):
        if a in names and b in names:
            effects += [summarize_paired(results, a, b, m) for m in METRICS]
    (output / "pilot_analysis.json").write_text(json.dumps(dict(
        status=plan["status"], completed_runs=len(results),
        matched_timing_pairs=len(timing_ledgers), results=results, contrasts=effects,
        warning="No analyst measurement, untouched capture or generalization inference. "
                "Full-window family counts and suffix scores have different denominators."), indent=2), encoding="utf-8")
    fields = [k for k in results[0] if k not in ("family_counts", "volume_counts")]
    with (output / "pilot_runs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"Pilot verified: {len(results)} runs, {len(timing_ledgers)} matched acquisition pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results_snapshot/jtit_closure")
    args = parser.parse_args()
    archived(args.output)
    if args.pilot_root:
        pilot(args.pilot_root, args.output)
