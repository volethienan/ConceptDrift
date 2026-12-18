"""Rebuild the JTIT E6/E7 result tables from the bundled snapshots."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

KEY = ("dataset", "stream_seed", "model_seed")
METRICS = ("suffix_macro_f1", "suffix_benign_fpr", "suffix_attack_recall")
PURITY = "er+purity@d5_k16_tau50_cost_bound2"
DELAYED = "er@d5_tau50_score_only"
VERIFICATION = "er+purity_no_suffix_alarms@d5_k16_tau50_cost_bound2_noise10"


def read(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def key(row):
    return tuple(row[k] for k in KEY)


def select(rows, condition):
    selected = [r for r in rows if r["condition"] == condition]
    result = {key(r): tuple(float(r[m]) for m in METRICS) for r in selected}
    if len(result) != len(selected) or len(result) != 45:
        raise ValueError(f"{condition}: expected 45 unique runs")
    return result


def contrast(left, right):
    if left.keys() != right.keys():
        raise ValueError("Unmatched comparison")
    runs = defaultdict(list)
    for k in sorted(left):
        runs[k[:2]].append(tuple(x-y for x, y in zip(left[k], right[k])))
    if len(runs) != 9 or any(len(v) != 5 for v in runs.values()):
        raise ValueError("Expected nine streams with five paired model seeds")
    return {k: tuple(map(mean, zip(*v))) for k, v in runs.items()}


def pooled(counts):
    tp, fn, fp, tn = counts
    return mean((2*tp/(2*tp+fn+fp), 2*tn/(2*tn+fn+fp))), fp/(fp+tn), tp/(tp+fn)


def audit(rows):
    full, muted, windows = defaultdict(lambda: [0]*4), defaultdict(lambda: [0]*4), defaultdict(set)
    for row in rows:
        k = key(row)
        assert row["condition"] == PURITY + "_noise10"
        assert row["window"] not in windows[k] and float(row["fast_budget_spent"]) == 16
        windows[k].add(row["window"])
        counts = [int(float(row["suffix_attack_"+c])) for c in ("tp", "fn", "fp", "tn")]
        tp, fn, fp, tn = counts
        benign = int(float(row["fast_alarms_benign"]))
        attack = int(float(row["fast_alarms_added"])) - benign
        assert sum(counts) == 2048 and 0 <= attack <= tp and 0 <= benign <= fp
        for pool, value in ((full, counts), (muted, (tp-attack, fn+attack, fp-benign, tn+benign))):
            pool[k] = [a+b for a,b in zip(pool[k],value)]
    assert len(full) == 45 and all(len(w) == 32 for w in windows.values())
    return {k:pooled(v) for k,v in full.items()}, {k:pooled(v) for k,v in muted.items()}


def latex_row(label, streams):
    values = [f"{100*mean(v):+.2f}".replace("+0.00","0.00").replace("-0.00","0.00")
              for v in zip(*streams)]
    return " & ".join([label, *values]) + r" \\"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshots", type=Path, default=Path("results_snapshot"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    e6_dir = args.snapshots / "jtit_e6_latency_cost"
    e6 = read(e6_dir / "jtit_r1_runs.csv")
    e7 = read(args.snapshots / "jtit_e7_latency_controls/jtit_r1_runs.csv")
    assert len(e6) == 270 and len(e7) == 90
    setting = "@d5_k16_tau50_cost_bound2"
    comparisons = []
    for noise, suffix in (("Clean", ""), (r"10\% flips", "_noise10")):
        for name, method in (("representative", "representative"), ("majority", "purity_majority")):
            comparisons.append((f"{noise}, purity vs. {name}",
                                contrast(select(e6, PURITY+suffix), select(e6, "er+"+method+setting+suffix))))
    fused, muted = audit(read(e6_dir / "suffix_alarm_audit.csv"))
    original = select(e6, PURITY+"_noise10")
    assert fused.keys() == original.keys()
    assert all(abs(a-b) < 1e-12 for k in fused for a,b in zip(fused[k],original[k]))
    contrasts = (
        ("E7: fast verification vs. delayed ER", contrast(select(e7,VERIFICATION),select(e7,DELAYED))),
        ("E6: propagate vs. suppress", contrast(fused,muted)),
    )
    population = {"cidds-001":"CIDDS-001", "ctu-13":"CTU-13", "nf-cse-cic-ids2018-v3":"NF-CSE"}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"jtit_e6_pairs.tex").write_text(
        "\n".join(latex_row(label, v.values()) for label,v in comparisons)+"\n",encoding="ascii")
    (args.output/"jtit_e7_controls.tex").write_text(
        "\n".join(line for label,v in contrasts for line in (
            latex_row(label,v.values()),
            *(latex_row(r"\quad "+name,[x for k,x in v.items() if k[0]==ds]) for ds,name in population.items()),
        ))+"\n",encoding="ascii")
    print("Verified and regenerated 4 E6 comparisons and 2 sets of controls.")


if __name__ == "__main__":
    main()
