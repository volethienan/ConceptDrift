"""Verify a clean JTIT archive rebuild against the bundled publication PDFs."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import zipfile

import pymupdf


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(archive):
    with tempfile.TemporaryDirectory(prefix="jtit-rebuild-") as directory:
        root = Path(directory)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(root)
        manifest = {}
        for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
            checksum, name = line.split("  ", 1)
            manifest[name] = checksum
        names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        if set(manifest) != names - {"SHA256SUMS"}:
            raise ValueError("Archive and checksum manifest list different files")
        for name, checksum in manifest.items():
            if digest(root / name) != checksum:
                raise ValueError(f"Checksum differs: {name}")

        source = root / "manuscript"
        rows = sorted([*source.glob("jtit_*.tex"), *source.glob("timing_*.tex")])
        if len(rows) != 11:
            raise ValueError(f"Expected 11 generated tables, found {len(rows)}")
        expected = {p: p.read_text(encoding="utf-8") for p in rows}
        for path in rows:
            path.unlink()
        subprocess.run([sys.executable, "tools/build_jtit_closure_package.py",
                        "--source", "manuscript", "--build"], cwd=root, check=True)
        for path, original in expected.items():
            if path.read_text(encoding="utf-8") != original:
                raise ValueError(f"Regenerated table rows differ: {path.name}")
        print(f"Verified {len(manifest)} checksums and regenerated {len(rows)} table fragments.")

        for name in ("main_anonymous", "supplement_anonymous"):
            filename = f"JTIT_closure_{name}.pdf"
            with pymupdf.open(root / "publication" / filename) as reference, \
                    pymupdf.open(root / filename) as rebuilt:
                if len(reference) != len(rebuilt):
                    raise ValueError(f"Page count differs: {filename}")
                for i, (old, new) in enumerate(zip(reference, rebuilt), start=1):
                    if old.get_text() != new.get_text() or old.get_pixmap().samples != new.get_pixmap().samples:
                        raise ValueError(f"Rendered content differs: {filename}, page {i}")
                print(f"{filename}: {len(reference)} pages match in extracted text and raster appearance.")
        for log in source.glob("*.log"):
            messages = log.read_text(errors="replace")
            if re.search(r"Overfull \\[hv]box|LaTeX Warning: There were undefined", messages):
                raise ValueError(f"Overflow or unresolved reference: {log.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check(parser.parse_args().archive.resolve())
