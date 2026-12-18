"""Inventory numerical prose, table/figure inputs and available stream metadata.

An inventory is not automatic semantic verification. Unmapped historical claims
are deliberately retained as review_required rather than falsely certified.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inventory(output, prepared_root=None):
    source = ROOT / "paper/jtit/closure_revision/source"
    claims, inputs = [], []
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix not in {".tex", ".pdf", ".cls", ".sty", ".fd", ".png", ".jpg"}:
            continue
        inputs.append(dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        if path.name not in {"main_anonymous.tex", "supplement_anonymous.tex"}:
            continue
        in_table = False
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "\\begin{tabular}" in line:
                in_table = True
            if (not in_table and not line.lstrip().startswith("%") and re.search(r"\d", line)
                    and len(line.strip()) > 50 and not line.lstrip().startswith(("\\", "{"))):
                refs = re.findall(r"\\(?:tref|ref)\{([^}]+)\}", line)
                status = "review_required"
                evidence = []
                if "12.00 percentage points" in line and "6.08" in line:
                    status = "principal_contrast_reproduced_other_clauses_require_review"
                    evidence = ["results_snapshot/jtit_e6_latency_cost/jtit_r1_runs.csv",
                                "tools/make_jtit_e6_e7_tables.py"]
                claims.append(dict(id=f"{path.stem}:L{line_number}", source=str(path.relative_to(ROOT)),
                                   line=line_number, text=line, table_refs=refs, status=status, evidence=evidence))
            if "\\end{tabular}" in line:
                in_table = False
    streams = []
    if prepared_root:
        import numpy as np
        for dataset, seed in (("nf-cse-cic-ids2018-v3", 3001), ("nf-ton-iot-v3", 3001)):
            path = prepared_root / "natural" / dataset / "Natural-Chronological" / f"stream_seed{seed}.npz"
            with np.load(path, allow_pickle=False) as data:
                times = data["timestamps"].reshape(-1)
                ids = data["source_ids"].reshape(-1)
                features = list(map(str, data["feature_names"]))
                streams.append(dict(dataset=dataset, stream_seed=seed, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                    windows=int(len(data["y"])), flows=int(data["y"].size),
                                    timestamps_nondecreasing=bool(np.all(times[1:] >= times[:-1])),
                                    unique_source_ids=int(len(np.unique(ids))),
                                    duplicate_source_ids=int(len(ids)-len(np.unique(ids))),
                                    feature_count=len(features),
                                    duration_feature_names=[n for n in features if "DURATION" in n],
                                    wall_clock_ready=False,
                                    reason="Timestamp semantics and feature availability at flow completion have not been verified; no analyst evidence packets/service times."))
    output.mkdir(parents=True, exist_ok=True)
    report = dict(status="inventory_not_full_semantic_certification", numerical_prose=claims,
                  canonical_inputs=inputs, streams=streams,
                  verified_table_scripts=["tools/make_jtit_e6_e7_tables.py", "tools/make_jtit_sweep_tables.py"],
                  historical_numerical_claims="Review-required entries are not silently declared verified.")
    (output / "source_inventory.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "numerical_claims.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["id", "source", "line", "text", "table_refs", "status", "evidence"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(claims)
    print(f"Inventoried {len(claims)} numerical paragraphs, {len(inputs)} inputs, {len(streams)} streams")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results_snapshot/jtit_closure")
    args = parser.parse_args()
    inventory(args.output, args.prepared_root)
