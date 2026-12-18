"""Build the closure revision from one canonical source, preserving earlier PDFs.

Bootstrap once from the existing resubmission source. Later builds use only
paper/jtit/closure_revision/source. No previous submission artifact is overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANONICAL = ROOT / "paper/jtit/closure_revision/source"

REPLACEMENTS = (
    ("labels random percentage points in the nodes", "labels random points in the nodes"),
    ("equivalent on NF-ToN ($-0.003$, posterior 1.0)",
     "lower by 0.003 on NF-ToN (a descriptive difference)"),
    ("Matched controls separate the benefit of earlier supervision from the effect of spreading alerts to later flows.",
     "Controls distinguish the early-verification policy from the added effect of spreading alerts to later flows."),
    ("Both score the same suffix as E6. E7 has 90 runs on a Windows CPU environment.",
     "Both score the same suffix as E6. This contrast changes both acquisition policy and label timing, "
     "so it estimates the combined early-verification policy rather than a timing-only effect. "
     "E7 has 90 runs on a Windows CPU environment."),
    ("The nine streams represent three sources, so the comparisons are descriptive.",
     "The nine streams represent three sources, so the comparisons are descriptive. "
     "Model seeds quantify algorithmic variability within a stream and are not independent deployments. "
     "The supplementary reanalysis reports stream-effect ranges and leave-one-source-out sensitivity; "
     "these are not population confidence intervals or tests of equivalence."),
    ("Earlier verdicts improve later predictions even when alert propagation is disabled.",
     "The early-verification policy improves later predictions even when alert propagation is disabled; "
     "the E7 contrast also changes acquisition policy and does not isolate label timing alone."),
)


def bootstrap(source):
    if CANONICAL.exists():
        raise FileExistsError("Canonical source already exists; edit it and rebuild without --bootstrap-from")
    CANONICAL.mkdir(parents=True)
    for path in source.rglob("*"):
        if path.is_file() and (path.suffix in {".tex", ".cls", ".sty", ".fd"} or "figures" in path.relative_to(source).parts):
            target = CANONICAL / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    main = CANONICAL / "main_anonymous.tex"
    original = main.read_text(encoding="utf-8")
    revised = original
    changes = []
    for before, after in REPLACEMENTS:
        if revised.count(before) != 1:
            raise ValueError(f"expected unique revision anchor: {before}")
        revised = revised.replace(before, after, 1)
        changes.append(dict(before=before, after=after))
    main.write_text(revised, encoding="utf-8")
    receipt = dict(scope="authorized reviewer-closure edits; no pipeline certification",
                   original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                   revised_sha256=hashlib.sha256(revised.encode()).hexdigest(), changes=changes,
                   abstract="One scoped comparison-description sentence changed; abstract not regenerated.",
                   citations="No citation or reference entry changed.")
    (CANONICAL.parent / "revision_changes.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def supplemental_ranges():
    evidence = json.loads((ROOT / "results_snapshot/jtit_closure/archived_evidence.json").read_text())
    rows = []
    for c in evidence["comparisons"]:
        if c["metric"] != "suffix_benign_fpr":
            continue
        if c["right"] == "er@d5_tau50_score_only":
            label = "E7 early policy vs delayed ER"
        else:
            noisy = "10\\% errors" if "noise10" in c["left"] else "Clean"
            comparator = "majority" if "majority" in c["right"] else "representative"
            label = f"{noisy}, purity vs {comparator}"
        vals = list(c["leave_one_source_out_pp"].values())
        rows.append(f"{label} & {c['effect_pp']:+.2f} & [{c['stream_min_pp']:+.2f}, {c['stream_max_pp']:+.2f}] "
                    f"& [{min(vals):+.2f}, {max(vals):+.2f}]" + r" \\")
    supplement = CANONICAL / "supplement_anonymous.tex"
    text = supplement.read_text(encoding="utf-8")
    start = "% BEGIN CLOSURE DESCRIPTIVE EVIDENCE"
    end = "% END CLOSURE DESCRIPTIVE EVIDENCE"
    block = start + "\n" + r"""
\clearpage
\section*{Descriptive reanalysis of matched comparisons}
The entries below are changes in benign FPR in percentage points. Model-seed
differences are averaged within each stream, then streams receive equal weight.
The range across nine streams and the range of the three leave-one-source-out
means describe sensitivity on these benchmark captures. They are not confidence
intervals for new deployments. No equivalence or significance is inferred.
E7 changes acquisition and availability together; it is a policy contrast.
\begin{center}\small
\begin{tabular}{lrrr}\hline
Contrast & Mean & Stream range & Leave-source-out range\\\hline
""" + "\n".join(rows) + "\n" + r"""\hline\end{tabular}
\end{center}
Every available main-table cell now displays its stream half-range, regenerated
from the archived summary. A displayed 0.000 is a rounded value, not an assertion
that independent deployment uncertainty is zero. Dashes denote unavailable cells.
The bundled JSON preserves per-source effects, contributing model-pair counts,
and SHA-256 receipts for the underlying snapshots.
""" + "\n" + end
    if start in text:
        a, tail = text.split(start, 1)
        _, b = tail.split(end, 1)
        text = a + block + b
    else:
        text = text.replace(r"\end{document}", block + "\n" + r"\end{document}")
    supplement.write_text(text, encoding="utf-8")


def refresh_main_table():
    """Fill every available half-range and align decimals without changing means."""
    path = ROOT / "results_snapshot/revision_20261113/revision_summary.csv"
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["dataset"], r["condition"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate historical summary cells")
    datasets = ("nf-unsw-nb15-v3", "nf-cse-cic-ids2018-v3", "nf-ton-iot-v3", "cic-ids2017", "cidds-001")
    specs = [("ER, labels without delay", "er@d0"),
             ("\\quad + representative", "er+representative@d0_k16"),
             ("\\quad + purity-certified", "er+purity@d0_k16"),
             ("ER", "er@d5"), ("ER + IWMS", "er_iwms@d5"),
             ("ER + uncertainty AL", "er_uncertainty@d5"), ("ARF", "arf@d5"),
             ("Anomaly lane (label-free)", "er+anomaly@d5_k16"),
             ("Uniform fast labels", "er+uniform@d5_k16"),
             ("Uniform + self-training", "er+self_train@d5_k16"),
             ("ILAB-style queries", "er+ilab@d5_k16"),
             ("Uniform + kNN", "er+uniform_knn@d5_k16"),
             ("Hierarchical sampling", "er+hierarchical@d5_k16"),
             ("Representative (uncertified)", "er+representative@d5_k16"),
             ("Purity-certified", "er+purity@d5_k16")]
    main = CANONICAL / "main_anonymous.tex"
    text = main.read_text(encoding="utf-8")
    label = text.index(r"\tlabel{main}")
    a = text.index(r"\begin{tabular}", label)
    b = text.index(r"\end{tabular}", a) + len(r"\end{tabular}")
    table = text[a:b]
    receipts = []
    for label, condition in specs:
        # Match by the exact displayed method label, including the dagger suffix.
        matching = [line for line in table.splitlines() if
                    line.split(" & ")[0].removesuffix(r"$^\dagger$") == label]
        if len(matching) != 1:
            raise ValueError(f"missing or duplicate main-table row {label}")
        old = matching[0]
        parts = old.removesuffix(r"\\").split(" & ")
        cells = []
        for dataset, cell in zip(datasets, parts[1:]):
            record = index.get((dataset, condition))
            if record is None:
                if cell.strip() != "--":
                    raise ValueError(f"missing evidence for displayed cell {dataset}/{condition}")
                cells.append("--")
                continue
            f1 = f"{float(record['uq_macro_f1']):.3f}"
            fpr = f"{100*float(record['uq_benign_fpr']):.1f}"
            if cell.startswith(r"\closuremetric"):
                previous = re.fullmatch(r"\\closuremetric\{([^}]+)\}\{[^}]+\}\{([^}]+)\}", cell)
            else:
                previous = re.fullmatch(r"(\d+\.\d+).*\((\d+\.\d+)\)", cell)
            if not previous or previous.groups() != (f1, fpr):
                raise ValueError(f"historical mean differs: {dataset}/{condition}: {cell}")
            half = (float(record["uq_macro_f1_stream_max"]) - float(record["uq_macro_f1_stream_min"])) / 2
            cells.append(r"\closuremetric{" + f1 + "}{" + f"{half:.3f}" + "}{" + fpr + "}")
            receipts.append(dict(dataset=dataset, condition=condition, f1=f1, fpr_percent=fpr,
                                 stream_half_range=half, runs=int(record["runs"])))
        new = " & ".join([parts[0], *cells]) + r"\\"
        table = table.replace(old, new, 1)
    text = text[:a] + table + text[b:]
    macro = r"\newcommand{\closuremetric}[3]{\makebox[2.5em][r]{#1}\makebox[2.8em][l]{$_{\pm#2}$}\makebox[3em][r]{(#3)}}"
    if r"\newcommand{\closuremetric}" not in text:
        text = text.replace(r"\begin{document}", macro + "\n" + r"\begin{document}", 1)
    label = text.index(r"\tlabel{main}")
    small = text.index(r"\small", label)
    if not text[small:].startswith(r"\small\setlength{\tabcolsep}{1pt}"):
        text = text[:small] + text[small:].replace(r"\small", r"\small\setlength{\tabcolsep}{1pt}", 1)
    main.write_text(text, encoding="utf-8")
    (CANONICAL.parent / "main_table_receipts.json").write_text(json.dumps(dict(
        source=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        scope="Every regenerated F1/FPR checked against the prior displayed mean; all available half-ranges shown.",
        cells=receipts), indent=2), encoding="utf-8")


def supplemental_pilot():
    path = ROOT / "results_snapshot/jtit_closure/pilot_analysis.json"
    if not path.exists():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    labels = {"timing_uniform_delay0": "Earlier labels, uniform schedule",
              "timing_cluster_stratified_delay0": "Earlier labels, stratified schedule",
              "coverage_size_stratified_reserve0": "Size-stratified vs largest-first",
              "coverage_largest_reserve4": "Discovery reserve vs none",
              "coverage_size_stratified_reserve4": "Both coverage changes vs baseline",
              "k_adaptive_legacy": "Adaptive K vs fixed K=8",
              "k_adaptive_cost_aware": "Cost-aware K vs fixed K=8"}
    contrasts = {(r["left"], r["metric"]): r for r in report["contrasts"]}
    for name, label in labels.items():
        effect = contrasts[(name, "suffix_macro_f1")]
        by_source = effect["by_source_pp"]
        rows.append(f"{label} & {by_source['nf-cse-cic-ids2018-v3']:+.2f} & "
                    f"{by_source['nf-ton-iot-v3']:+.2f}" + r" \\")
    block = r"""% BEGIN DEVELOPMENT PILOT
\clearpage
\section*{Development-only closure pilot}
This exploratory pilot retains 36 windows of one existing stream from each of
NF-CSE and NF-ToN, with two model seeds, for 44 runs. These are two benchmark
streams, not eight independent replications. Eight matched acquisition pairs
(two selectors, two datasets, two model seeds) have identical fast-query IDs,
noisy verdicts and delayed queries. The fixed schedules use only prefix features,
uniform costs, and independent 10\% errors. No alarms are propagated. Labels
train after prediction at window t or t+5, so the next prediction they can
influence is at t+1 or t+6. These schedules have no label-dependent stopping
and are mechanism controls rather than the adaptive purity algorithm.

The table gives mean paired differences in cumulative suffix Macro-F1,
in percentage points, averaged over the two model seeds within each source.
There is no independent-capture significance or equivalence claim.
\begin{center}\small\begin{tabular}{lrr}\hline
Contrast & NF-CSE & NF-ToN\\\hline
""" + "\n".join(rows) + "\n" + r"""\hline\end{tabular}\end{center}
The coverage pilot crosses largest-first/size-stratified scheduling with a
zero/four-cost-unit discovery reserve, retaining the 16-unit cap, r=4,
minimum group size 10, halfway availability and boundary-weighted costs.
It does not establish a consistent small-attack gain. Exploratory queried flows
are excluded from unqueried recall; discovery is not counted as autonomous
detection. The main method is therefore retained. Family and volume diagnostics
use full-window unqueried counts, not the common suffix denominator above.
Adaptive-K findings are also mixed. Analyst time remains unmeasured, and no
capture in this pilot supplies untouched confirmation.
% END DEVELOPMENT PILOT
"""
    path = CANONICAL / "supplement_anonymous.tex"
    text = path.read_text(encoding="utf-8")
    if "% BEGIN DEVELOPMENT PILOT" in text:
        a, tail = text.split("% BEGIN DEVELOPMENT PILOT", 1)
        _, b = tail.split("% END DEVELOPMENT PILOT", 1)
        text = a + block.rstrip() + b
    else:
        text = text.replace(r"\end{document}", block + "\n" + r"\end{document}")
    path.write_text(text, encoding="utf-8")
    main = CANONICAL / "main_anonymous.tex"
    text = main.read_text(encoding="utf-8")
    marker = r"\paragraph{Development-only mechanism pilot.}"
    if marker not in text:
        paragraph = (marker + "\nA separate 44-run pilot on existing NF-CSE and NF-ToN "
                     "development streams holds acquisition IDs and noisy verdicts fixed while changing "
                     "their training availability. The supplement reports this mechanism control and "
                     "exploratory coverage/adaptive-K variants. They do not replace the main method "
                     "or constitute independent confirmation.\n\n")
        text = text.replace(r"\section{Results}", paragraph + r"\section{Results}", 1)
    main.write_text(text, encoding="utf-8")


def build():
    engine = shutil.which("xelatex")
    if not engine:
        candidate = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/TinyTeX/bin/windows/xelatex.exe"
        if candidate.is_file():
            engine = str(candidate)
    if not engine:
        raise FileNotFoundError("xelatex is required; canonical sources are ready")
    built = []
    for name in ("main_anonymous", "supplement_anonymous"):
        for _ in range(3):
            result = subprocess.run([engine, "-halt-on-error", "-interaction=nonstopmode", name + ".tex"],
                                    cwd=CANONICAL, capture_output=True)
            if result.returncode:
                sys.stderr.buffer.write(result.stdout[-7000:])
                raise RuntimeError(f"failed {name}")
        log = (CANONICAL / (name + ".log")).read_text(errors="replace")
        if "undefined references" in log.lower() or "there were undefined citations" in log.lower():
            raise RuntimeError(f"unresolved references: {name}")
        target = CANONICAL.parent / ("JTIT_closure_" + name + ".pdf")
        shutil.copy2(CANONICAL / (name + ".pdf"), target)
        built.append(target)
    print("Built", *(str(p) for p in built), sep="\n")


def regenerate_rows():
    for script in ("make_jtit_e6_e7_tables.py", "make_jtit_sweep_tables.py",
                   "make_jtit_timing_tables.py"):
        subprocess.run([sys.executable, str(ROOT / "tools" / script),
                        "--snapshots", str(ROOT / "results_snapshot"),
                        "--output", str(CANONICAL)], check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bootstrap-from", type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--source", type=Path, default=CANONICAL)
    args = p.parse_args()
    CANONICAL = args.source.resolve()
    if args.bootstrap_from:
        bootstrap(args.bootstrap_from)
    refresh_main_table()
    supplemental_ranges()
    supplemental_pilot()
    regenerate_rows()
    if args.build:
        build()
