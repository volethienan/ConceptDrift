"""Render fixed-acquisition timing tables from per-run suffix confusion counts."""
import argparse
import csv
import itertools
from pathlib import Path
from statistics import mean

SOURCES = (
    ("jtit_closure_extended", "nf-cse-cic-ids2018-v3", "NF-CSE", 3001),
    ("jtit_closure_extended", "nf-ton-iot-v3", "NF-ToN", 3001),
    ("jtit_closure_extended", "nf-unsw-nb15-v3", "NF-UNSW", 2001),
    ("jtit_closure_cross_source", "cic-ids2017", "CIC-IDS2017", 4001),
    ("jtit_closure_cross_source", "cidds-001", "CIDDS-001", 5001),
)


def scores(row):
    tp, fn, fp, tn = (int(row["suffix_" + key]) for key in ("tp", "fn", "fp", "tn"))
    if tp + fn + fp + tn != 65536:
        raise ValueError("Unexpected suffix denominator")
    return (100 * (tp / (2*tp + fp + fn) + tn / (2*tn + fp + fn)),
            100 * tp / (tp + fn), 100 * fp / (fp + tn))


def render(snapshots, output):
    output.mkdir(exist_ok=True, parents=True)
    effects, details = [], []
    for stage, dataset, label, start in SOURCES:
        with (snapshots / stage / "pilot_runs.csv").open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset
                    and r["condition"].startswith("timing_")]
        index = {(int(r["stream_seed"]), int(r["model_seed"]), r["condition"]): scores(r) for r in rows}
        if len(rows) != 60 or len(index) != 60:
            raise ValueError(f"Invalid timing matrix for {dataset}")
        for selector, name in (("uniform", "Uniform"), ("cluster_stratified", "Stratified")):
            stream_scores = {}
            for seed, delay in itertools.product(range(start, start + 3), (0, 5)):
                models = [index[seed, m, f"timing_{selector}_delay{delay}"] for m in range(91, 96)]
                stream_scores[seed, delay] = tuple(map(mean, zip(*models)))
            deltas = [[stream_scores[s, 0][i] - stream_scores[s, 5][i] for s in range(start, start + 3)]
                      for i in range(3)]
            effects.append([label, name, *(f"{mean(v):+.2f}".replace("-0.00", "0.00")
                                          for v in deltas)])
            recall = [mean(stream_scores[s, d][1] for s in range(start, start+3)) for d in (5, 0)]
            details.append([label, name, *(f"{v:.2f}" for v in recall),
                            *(f"{v:+.2f}" for v in deltas[0])])
    for filename, rows in (("timing_effects.tex", effects), ("timing_streams.tex", details)):
        (output / filename).write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows),
                                       encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, default=Path("results_snapshot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.snapshots, args.output)
