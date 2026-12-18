"""Assemble and audit a new anonymous closure artifact without changing old bundles."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import build_anonymous_repo as existing


def package(output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Use a new output path; existing bundles are preserved")
    output.mkdir(parents=True)
    # Use only the longstanding sanitizer, not the in-progress submission builder.
    # Keep host-specific JUnit XML out of the reviewer snapshot set.
    for directory in ("configs", "src", "tests", "tools"):
        for source in sorted((ROOT / directory).rglob("*")):
            if source.is_file() and source.suffix in {".py", ".yaml", ".yml", ".json", ".sh"}:
                dest = output / source.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if source == ROOT / "tools/build_anonymous_repo.py":
                    contents = subprocess.check_output(
                        ["git", "show", "HEAD:tools/build_anonymous_repo.py"], cwd=ROOT,
                    ).decode("utf-8")
                else:
                    contents = source.read_text(encoding="utf-8")
                dest.write_text(existing._sanitize_text(contents), encoding="utf-8")
    for name in ("pyproject.toml", "requirements-revision-lock.txt", "LICENSE"):
        (output / name).write_text(existing._sanitize_text((ROOT / name).read_text(encoding="utf-8")), encoding="utf-8")
    canonical = ROOT / "paper/jtit/closure_revision/source"
    for source in canonical.rglob("*"):
        if not source.is_file():
            continue
        rel = source.relative_to(canonical)
        if source.suffix not in {".tex", ".cls", ".sty", ".fd"} and "figures" not in rel.parts:
            continue
        dest = output / "manuscript" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in {".tex", ".cls", ".sty", ".fd"}:
            dest.write_text(existing._sanitize_text(source.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            shutil.copy2(source, dest)
    publication = output / "publication"
    publication.mkdir()
    for name in ("main_anonymous", "supplement_anonymous"):
        shutil.copy2(canonical.parent / f"JTIT_closure_{name}.pdf", publication)
    response = ROOT / "docs/JTIT_CLOSURE_RESPONSE_DRAFT.md"
    (publication / "response_to_reviewers.md").write_text(
        existing._sanitize_text(response.read_text(encoding="utf-8-sig")), encoding="utf-8")
    for source in sorted((ROOT / "results_snapshot").rglob("*")):
        if source.is_file() and source.suffix in {".csv", ".json"}:
            dest = output / source.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(existing._sanitize_text(source.read_text(encoding="utf-8")), encoding="utf-8")
    readme = output / "README.md"
    readme.write_text("""# Anonymous reviewer artifact

This bundle includes code, configurations, tests, snapshots and the revised
anonymous manuscript. Traffic must be obtained from its public sources.
Install the project in a Python 3.12 environment with `pip install -e .`.
The historical lock and archived environment records describe different suites;
do not assume the old lock exactly reproduces E6/E7 or the current pilot.

## Rebuild the article and supplement

The source is under manuscript/. The reference PDFs and response are under
publication/. Install XeLaTeX with the TeX Live dependencies required by the
included JTIT class. The table/PDF rebuild uses the included snapshots:

```bash
python tools/build_jtit_closure_package.py --source manuscript --build
```

This rebuild regenerates the two E6/E7 tables, seven sweep/family tables, two
fixed-acquisition timing tables and the historical main comparison from
archived counts/summaries. The remaining historical tables and figures are
included in the canonical source. The 270-run and 120-run snapshots contain
per-run suffix counts, analysis JSON and paired query/verdict ledgers.

To rerun training after preparing the public traffic, use
`TASK_WORKERS=28 bash tools/run_jtit_closure_server.sh` for the 270-run matrix
or set `TASK_MATRIX=cross_source` for the 120-run matrix. A resume requires the
same inputs, source and environment as the plan in its output directory.
The two evaluation captures in the 120-run matrix were previously studied.
Analyst service times remain unmeasured.
""", encoding="utf-8")
    forbidden = re.compile("|".join(existing.FORBIDDEN_PATTERNS), flags=re.I)
    for p in output.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".tex", ".txt", ".csv", ".json", ".md", ".yaml", ".sh"}:
            if forbidden.search(p.read_text(encoding="utf-8", errors="replace")):
                raise ValueError(f"identifying text in {p.relative_to(output)}")
    files = [p for p in sorted(output.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"]
    (output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(output).as_posix()}\n" for p in files), encoding="ascii")
    target = output.with_suffix(".zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(output).as_posix())
    print(f"Audited closure bundle: {target} ({target.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "dist/jtit_closure_anonymous_20261218")
    package(p.parse_args().output)
