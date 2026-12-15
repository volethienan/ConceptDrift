"""Build chronological streams from the corrected CIC-IDS2017 release (Engelen et al., 2021).

Unlike the original MachineLearningCVE files, the improved CICFlowMeter rebuild
carries microsecond flow-start timestamps and flags failed/zero-payload attack
attempts via ``Attempted Category != -1`` (labels suffixed with ``- Attempted``).
Following Engelen et al. (IEEE SPW 2021) and Liu et al. (IEEE CNS 2022), flows
with ``Attempted Category != -1`` are relabelled as benign, all flows across
Monday-Friday are ordered strictly by ``Timestamp`` (ties by day and row), cut
into ``n_windows`` equal-count segments, and ``window_size`` flows are drawn
uniformly without replacement across disjoint ``stream_seeds``. Imputation and
scaling are fitted on the warm-up windows only.

    python tools/build_natural_cic_improved_stream.py --stream-seeds 6001,6002,6003 \
        --source-dir data/CIC-IDS2017-Improved --output-dir prepared_streams_v2/natural
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tools.build_controlled_nf_streams import _sha256, _write_stream  # noqa: E402

PROTOCOL_VERSION = "natural-2.0-cic-improved"
DATASET = "cic-ids2017-improved"
FILES = ("monday.csv", "tuesday.csv", "wednesday.csv", "thursday.csv", "friday.csv")
DEFAULT_SOURCE = Path("data/CIC-IDS2017-Improved")
NON_FEATURES = {
    "id",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Timestamp",
    "Label",
    "Attempted Category",
}
LIMITATIONS = [
    "Flows with Attempted Category != -1 are relabelled benign following Engelen et al. (2021).",
    "Windows are uniform subsamples of equal-count time segments; sessions are not kept together.",
    "Segments have equal numbers of flows, not equal durations; idle gaps are compressed.",
    "No IP address or timestamp is included in the model feature vector.",
]


def _slug(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")
    return cleaned or "benign"


def _scan_file(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    frame = pd.read_csv(path, usecols=["Timestamp", "Label", "Attempted Category"], low_memory=False)
    ts = pd.to_datetime(frame["Timestamp"].astype(str).str.strip(), errors="coerce")
    times_ms = (ts.to_numpy("datetime64[us]").astype(np.int64) // 1000).astype(np.int64)
    attempted = pd.to_numeric(frame["Attempted Category"], errors="coerce").fillna(-1).to_numpy(np.int64) != -1
    raw_label = frame["Label"].astype(str).str.strip()
    is_benign = attempted | (raw_label.str.upper() == "BENIGN") | raw_label.str.endswith("- Attempted")
    subtypes = np.where(is_benign, "benign", [_slug(v) for v in raw_label])
    return times_ms, subtypes.astype("<U48"), int(attempted.sum())


def build(args) -> None:
    seeds = [int(v) for v in args.stream_seeds.split(",") if v.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("stream seeds must be unique and non-empty")
    source = Path(args.source_dir)
    header = list(pd.read_csv(source / FILES[0], nrows=1).columns)
    features = [c for c in header if c not in NON_FEATURES]
    if not features:
        raise ValueError("no feature columns found")

    times_parts, subtype_parts, starts = [], [], [0]
    attempted_relabelled = 0
    for name in FILES:
        f_cols = [c for c in pd.read_csv(source / name, nrows=1).columns if c not in NON_FEATURES]
        if f_cols != features:
            raise ValueError(f"{name}: feature schema mismatch")
        t_ms, sub, n_att = _scan_file(source / name)
        times_parts.append(t_ms)
        subtype_parts.append(sub)
        starts.append(starts[-1] + len(t_ms))
        attempted_relabelled += n_att
        print(f"scan {name} rows={len(t_ms)} attempted_relabelled={n_att}", flush=True)

    times = np.concatenate(times_parts)
    family = np.concatenate(subtype_parts)
    labels = (family != "benign").astype(np.int64)
    valid = times > 0
    valid_rows = np.flatnonzero(valid)
    order = valid_rows[np.lexsort((valid_rows, times[valid_rows]))]

    segments = np.array_split(order, args.n_windows)
    need = args.window_size * len(seeds)
    if min(map(len, segments)) < need:
        raise ValueError(f"a segment has {min(map(len, segments))} rows; {len(seeds)} seeds need {need}")

    sample_seed = int.from_bytes(DATASET.encode(), "little") % (2**32) ^ args.sample_salt
    rng = np.random.default_rng(sample_seed)
    position = np.empty(len(times), dtype=np.int64)
    position[order] = np.arange(len(order))

    chosen = {seed: [] for seed in seeds}
    summary = []
    for index, segment in enumerate(segments):
        picked = rng.choice(segment, size=need, replace=False)
        for slot, seed in enumerate(seeds):
            part = picked[slot * args.window_size : (slot + 1) * args.window_size]
            chosen[seed].append(part[np.argsort(position[part], kind="stable")])
        summary.append(
            {
                "window": index,
                "segment_flows": int(len(segment)),
                "start_ms": int(times[segment[0]]),
                "end_ms": int(times[segment[-1]]),
                "segment_attack_rate": float(labels[segment].mean()),
            }
        )
    chosen = {seed: np.stack(parts) for seed, parts in chosen.items()}

    wanted = np.unique(np.concatenate([v.reshape(-1) for v in chosen.values()]))
    raw = np.empty((len(wanted), len(features)), dtype=np.float64)
    for file_index, name in enumerate(FILES):
        lo, hi = starts[file_index], starts[file_index + 1]
        local = wanted[(wanted >= lo) & (wanted < hi)]
        if len(local):
            df = pd.read_csv(source / name, usecols=features, low_memory=False)
            vals = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
            raw[np.searchsorted(wanted, local)] = vals[local - lo]
        print(f"extract {name}", flush=True)
    source_sha256 = {name: _sha256(source / name) for name in FILES}

    for seed, row_ids in chosen.items():
        values = raw[np.searchsorted(wanted, row_ids)]
        warmup = values[: args.warmup_windows].reshape(-1, values.shape[-1])
        medians = np.nanmedian(np.where(np.isfinite(warmup), warmup, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        imputed = np.where(np.isfinite(values), values, medians)
        scaler = StandardScaler().fit(imputed[: args.warmup_windows].reshape(-1, imputed.shape[-1]))
        scaler.scale_ = np.where(scaler.scale_ > 0, scaler.scale_, 1.0)
        scaled = scaler.transform(imputed.reshape(-1, imputed.shape[-1])).reshape(imputed.shape)
        y = labels[row_ids]
        arrays = {
            "x": scaled.astype(np.float32),
            "y": y,
            "subtypes": family[row_ids].astype("<U48"),
            "source_ids": row_ids.astype(np.int64),
            "timestamps": times[row_ids].astype(np.int64),
            "phases": np.asarray(
                ["warmup" if w < args.warmup_windows else "chronological" for w in range(args.n_windows)],
                dtype="<U24",
            ),
            "feature_names": np.asarray(features, dtype="<U64"),
            "class_names": np.asarray(["Benign", "Attack"], dtype="<U16"),
            "scaler_mean": scaler.mean_.astype(np.float64),
            "scaler_scale": scaler.scale_.astype(np.float64),
            "imputation_median": medians.astype(np.float64),
        }
        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "builder": "tools/build_natural_cic_improved_stream.py",
            "dataset_key": DATASET,
            "dataset_name": "CIC-IDS2017-Improved (Engelen et al., 2021)",
            "source_dir": str(source.resolve()),
            "source_sha256": source_sha256,
            "source_rows": int(len(times)),
            "attempted_rows_relabelled_benign": int(attempted_relabelled),
            "file_order": list(FILES),
            "scenario": "Natural-Chronological",
            "stream_seed": seed,
            "stream_seed_set": seeds,
            "sample_seed": sample_seed,
            "window_size": args.window_size,
            "n_windows": args.n_windows,
            "warmup_windows": args.warmup_windows,
            "feature_count": len(features),
            "attack_rate_per_window": [round(float(v), 6) for v in y.mean(axis=1)],
            "subtype_counts": dict(Counter(arrays["subtypes"].reshape(-1).tolist())),
            "segments": summary,
            "cross_seed_overlap": 0,
            "preprocessing_fit_windows": list(range(args.warmup_windows)),
            "limitations": LIMITATIONS,
        }
        destination = Path(args.output_dir) / DATASET / "Natural-Chronological" / f"stream_seed{seed}.npz"
        _write_stream(destination, arrays, manifest)
        print(f"wrote {destination}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stream-seeds", default="6001,6002,6003")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output-dir", default="prepared_streams_v2/natural")
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--n-windows", type=int, default=36)
    parser.add_argument("--warmup-windows", type=int, default=4)
    parser.add_argument("--sample-salt", type=int, default=20261215)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
