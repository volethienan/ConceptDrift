"""Generate JTIT appendix table rows from the archived sweep and family CSVs."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

DATASETS = (
    "nf-unsw-nb15-v3", "nf-cse-cic-ids2018-v3", "nf-ton-iot-v3",
    "cic-ids2017", "cic-ids2017-improved", "cidds-001", "ctu-13",
)
PURITY = "er+purity@d5_k16"
REP = "er+representative@d5_k16"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(output, name, rows):
    text = "".join(" & ".join(row) + r" \\" + "\n" for row in rows)
    (output / f"jtit_sweep_{name}.tex").write_text(text, encoding="ascii")


def sweep_rows(index, settings, metric="uq_macro_f1"):
    for label, condition in settings:
        cells = [index.get((dataset, condition)) for dataset in DATASETS]
        if not any(cells):
            raise ValueError(f"Missing sweep condition: {condition}")
        yield [label, *[
            "--" if cell is None else
            f"{float(cell[metric]):.3f} ({100 * float(cell['uq_benign_fpr']):.2f})"
            for cell in cells
        ]]


def family_rows(snapshots):
    families = (
        ("DoS Hulk", "dos_hulk"), ("PortScan", "portscan"), ("DDoS", "ddos"),
        ("FTP-Patator", "ftp_patator"), ("SSH-Patator", "ssh_patator"),
        ("DoS Slowloris", "dos_slowloris"), ("DoS Slowhttptest", "dos_slowhttptest"),
    )
    totals = defaultdict(lambda: [0.0, 0.0])
    for row in read_csv(snapshots / "revision_20261113/family_recall.csv"):
        if row["dataset"] == "cic-ids2017":
            total = totals[row["family"], row["condition"]]
            total[0] += float(row["detected"])
            total[1] += float(row["support"])
    for label, family in families:
        recalls = []
        for condition in ("er@d5", REP, PURITY):
            detected, support = totals[family, condition]
            if not support:
                raise ValueError(f"No support for {family}, {condition}")
            recalls.append(f"{100 * detected / support:.1f} ({detected:.0f}/{support:.0f})")
        yield [label, *recalls]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=Path, default=Path("results_snapshot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rows = read_csv(args.snapshots / "jtit_r1/jtit_r1_summary.csv")
    index = {(r["dataset"], r["condition"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate dataset and condition in the sweep")
    delay = [(f"{method}, $d={d}$", condition.format(d=d))
             for d in (0, 1, 2, 5, 10)
             for method, condition in (("ER", "er@d{d}"), ("Purity", "er+purity@d{d}_k16"))]
    latency = [(rf"{method}, $\tau={n/100:.2f}$", f"{rule}_tau{n}")
               for n in (25, 50, 75)
               for method, rule in (("Representative", REP), ("Purity", PURITY))]
    latency.append((r"Uniform + kNN, $\tau=0.50$", "er+uniform_knn@d5_k16_tau50"))
    windows = [(r"Default, $n=4096$", PURITY)]
    windows.extend((f"{label}, $n={n}$", f"er+purity@w{n}_{regime}")
                   for regime, label in (("fixed", "Per window"), ("rate", "Per flow"))
                   for n in (1024, 2048, 8192))
    design = [
        (r"Fixed $K=8$, $k=16$", PURITY),
        *((f"Fixed $K={k}$, $k=16$", f"{PURITY}_c{k}") for k in (2, 4, 16, 32)),
        (r"Adaptive $K$, $k=16$", "er+purity_kadapt@d5_k16"),
        *((f"{label}, $k={k}$", f"er+{rule}@d5_k{k}")
          for k in (4, 8, 32) for label, rule in (
              ("Uniform", "uniform"), ("Purity", "purity"), ("Adaptive purity", "purity_kadapt"))),
        (r"Fixed $K=8$, $k=4$", "er+purity@d5_k4_K8"),
        (r"Fixed $K=8$, $k=32$", "er+purity@d5_k32_K8"),
        ("Random partition", PURITY+"_random"), ("Ward partition", PURITY+"_ward"),
        ("Raw feature space", PURITY+"_rawspace"),
        *((f"Min. size $m={m}$", f"{PURITY}_min{m}") for m in (5, 20, 40)),
    ]
    noise = [
        ("Representative", REP + "_group10"),
        ("Hierarchical", "er+hierarchical@d5_k16_group10"),
        (r"Purity, $r=4$", PURITY + "_group10"),
        (r"Purity, $r=2$", "er+purity_r2@d5_k16_group10"),
        (r"Adaptive purity, $r=4$", "er+purity_kadapt@d5_k16_group10"),
    ]
    subtypes = [(label, rule + suffix)
                for suffix, setting in (("", "clean"), ("_subtype10", "missed"))
                for label, rule in (
                    (f"Purity, {setting}", PURITY), (f"Representative, {setting}", REP),
                    (f"Hierarchical, {setting}", "er+hierarchical@d5_k16"),
                    (f"Uniform + kNN, {setting}", "er+uniform_knn@d5_k16"),
                )]
    for name, settings in (("delay", delay), ("latency", latency), ("window", windows),
                           ("design", design), ("group", noise)):
        write_rows(args.output, name, sweep_rows(index, settings))
    write_rows(args.output, "subtype", sweep_rows(index, subtypes, "uq_attack_recall"))
    write_rows(args.output, "family", family_rows(args.snapshots))
    print("Regenerated seven sweep and family tables from archived results.")


if __name__ == "__main__":
    main()
