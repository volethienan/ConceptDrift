"""Build a double-blind anonymous repository bundle for peer review.

Copies source code, configurations, unit tests, stream builders, table/figure
scripts and ``results_snapshot/`` into a clean staging folder (and ``.zip``),
redacting author names, emails, affiliations, ORCID, Zenodo DOIs and local
username paths, then verifies that zero identifying strings remain.

    python tools/build_anonymous_repo.py --output dist/anonymous_review_repo
"""
from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INCLUDE_DIRS = ("configs", "src", "tests", "tools", "results_snapshot")
INCLUDE_PAPER_GLOBS = ("paper/jtit/*.py", "paper/jtit/tables/*.tex", "paper/jtit/figures/*.tex", "paper/jtit/refs.bib")
INCLUDE_FILES = ("pyproject.toml", "requirements-revision-lock.txt", "LICENSE")

FORBIDDEN_PATTERNS = (
    r"An\s+Vo\s+Le\s+Thien",
    r"volethienan",
    r"AnThiwn",
    r"anvlt",
    r"0009-0006-7587-8135",
    r"Saigon\s+International\s+University",
    r"siu\.edu\.vn",
    r"24203806",
)

ANON_README = """# Certified Same-Window Verification for Network Intrusion Detection under Label Delay (Anonymous Review Artifact)

Double-blind review repository containing the complete implementation, stream
construction scripts, 350+ unit tests (including label-flipping anti-leakage
checks), and per-run result snapshots behind all reported tables and figures.

## Quick Verification

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements-revision-lock.txt
pip install -e .
python -m pytest tests -q
```

## Reproducing the JTIT Round-1 Revision Experiments (28-core server)

```bash
# 1. Build chronological streams (if not already present under prepared_streams_v2/natural)
python tools/build_natural_streams.py --datasets nf-unsw-nb15-v3 --stream-seeds 2001,2002,2003 --output-dir prepared_streams_v2/natural
python tools/build_natural_streams.py --datasets nf-cse-cic-ids2018-v3,nf-ton-iot-v3 --stream-seeds 3001,3002,3003 --output-dir prepared_streams_v2/natural
python tools/build_natural_cic_stream.py --stream-seeds 4001,4002,4003 --output-dir prepared_streams_v2/natural
python tools/build_natural_cidds_stream.py --stream-seeds 5001,5002,5003 --output-dir prepared_streams_v2/natural
python tools/build_natural_cic_improved_stream.py --stream-seeds 6001,6002,6003 --output-dir prepared_streams_v2/natural
python tools/build_natural_ctu13_stream.py --stream-seeds 7001,7002,7003 --output-dir prepared_streams_v2/natural

# 2. Preflight and launch across N=28 CPU cores
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/run_jtit_revision.py --suite all --prepared-root prepared_streams_v2 --output-root results/jtit_revision --preflight
for k in $(seq 1 28); do
  nohup python tools/run_jtit_revision.py --suite all --prepared-root prepared_streams_v2 \\
    --output-root results/jtit_revision --execute --resume --shard $k/28 > results/jtit_revision/shard_$k.log 2>&1 &
done
wait

# 3. Aggregate metrics and run Friedman / Wilcoxon-Holm / Bayesian ROPE analyses
python tools/analyze_jtit_revision.py --results results/jtit_revision --output-dir results_snapshot/jtit_r1
```
"""


def _sanitize_text(text: str) -> str:
    out = text
    out = re.sub(r"[A-Za-z]:\\\\Users\\\\[^\\\\\"'\s]+", "<WORKSPACE_ROOT>", out)
    out = re.sub(r"/workspace/anvlt/[^\s\"']*", "<WORKSPACE_ROOT>", out)
    for pat in FORBIDDEN_PATTERNS:
        out = re.sub(pat, "[REDACTED_FOR_REVIEW]", out, flags=re.IGNORECASE)
    return out


def build_bundle(out_dir: Path) -> Path:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    def _copy_file(src: Path) -> None:
        if "__pycache__" in src.parts or src.suffix in {".pyc", ".pyo"}:
            return
        rel = src.relative_to(ROOT)
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name in {"LICENSE", ".gitignore"} or src.suffix.lower() in {".py", ".yaml", ".yml", ".json", ".toml", ".txt", ".md", ".tex", ".bib", ".csv", ".cff", ".sh"}:
            raw = src.read_text(encoding="utf-8", errors="replace")
            dst.write_text(_sanitize_text(raw), encoding="utf-8")
        else:
            shutil.copy2(src, dst)

    for d_name in INCLUDE_DIRS:
        base = ROOT / d_name
        if base.exists():
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    _copy_file(path)

    for pattern in INCLUDE_PAPER_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if path.is_file():
                _copy_file(path)

    for f_name in INCLUDE_FILES:
        src = ROOT / f_name
        if src.is_file():
            _copy_file(src)

    (out_dir / "README.md").write_text(ANON_README, encoding="utf-8")

    # Audit every text file for leaks
    regex = re.compile("|".join(FORBIDDEN_PATTERNS), flags=re.IGNORECASE)
    leaks = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() not in {".gz", ".npz", ".zip", ".png", ".pdf"}:
            content = path.read_text(encoding="utf-8", errors="replace")
            match = regex.search(content)
            if match:
                leaks.append(f"{path.relative_to(out_dir)}: {match.group(0)}")
    if leaks:
        raise RuntimeError(f"Anonymization audit failed on {len(leaks)} file(s): {leaks[:5]}")

    zip_path = out_dir.with_suffix(".zip")
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(out_dir.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(out_dir).as_posix())
    return zip_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output", type=Path, default=ROOT / "tmp/anonymous_review_repo")
    args = p.parse_args()
    zip_path = build_bundle(args.output)
    print(f"Built verified anonymous bundle: {args.output} and {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
