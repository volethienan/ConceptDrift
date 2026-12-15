"""Build chronological CTU-13 botnet streams (Garcia et al., Computers & Security 2014).

Combines the consecutive university network captures of 2011-08-17 (Scenario 9:
10-host Neris botnet conducting C2, spam, HTTP and DNS activity) and 2011-08-18
(Scenario 10: 10-host Rbot botnet launching UDP and ICMP DDoS bursts) ordered
by flow ``StartTime``. Real human university background and normal flows are
labelled benign (0); flows labelled ``Botnet`` are labelled attack (1) with
fine-grained botnet-activity subtypes preserved for burst and family recall
analysis. No IP addresses or timestamps enter the feature vector; imputation
and scaling are fitted on the warm-up windows only.

    python tools/build_natural_ctu13_stream.py --stream-seeds 7001,7002,7003 \
        --source-dir data/CTU-13 --output-dir prepared_streams_v2/natural
"""
from __future__ import annotations

import argparse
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

PROTOCOL_VERSION = "natural-2.0-ctu13"
DATASET = "ctu-13"
FILES = ("capture20110817.binetflow", "capture20110818.binetflow")
DEFAULT_SOURCE = Path("data/CTU-13")
CHUNK = 500_000
FEATURES = [
    "duration",
    "src_port",
    "dst_port",
    "stos",
    "dtos",
    "tot_pkts",
    "tot_bytes",
    "src_bytes",
    "dst_bytes",
    "bytes_per_pkt",
    "src_byte_ratio",
    "pkts_per_sec",
    "bytes_per_sec",
    "dir_fwd",
    "dir_bi",
    "dir_rev",
    "dir_other",
    "proto_tcp",
    "proto_udp",
    "proto_icmp",
    "proto_other",
    "state_s",
    "state_a",
    "state_p",
    "state_r",
    "state_f",
    "state_con",
    "state_int",
    "state_req",
]
LIMITATIONS = [
    "Consecutive CTU-13 university captures of 2011-08-17 (Neris) and 2011-08-18 (Rbot).",
    "Windows are uniform subsamples of equal-count time segments; sessions are not kept together.",
    "Background and normal university traffic are both treated as benign.",
    "No IP address or timestamp is used as a feature; hex ICMP/port codes are parsed numerically.",
]


def _parse_port(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raw = series.astype(str).str.strip()
        hex_mask = numeric.isna() & raw.str.startswith(("0x", "0X"))
        if hex_mask.any():
            parsed = [int(v, 16) if v.lower().startswith("0x") and len(v) > 2 else 0 for v in raw[hex_mask]]
            numeric = numeric.copy()
            numeric.loc[hex_mask] = parsed
    return numeric.fillna(0.0).to_numpy(np.float64)


def _subtype(labels: pd.Series, file_tag: str) -> np.ndarray:
    text = labels.astype(str).str.strip()
    lower = text.str.lower()
    is_bot = lower.str.contains("botnet", na=False)
    out = np.full(len(text), "benign", dtype="<U48")
    if not is_bot.any():
        return out
    family = "neris" if "20110817" in file_tag else "rbot"
    bot_idx = np.flatnonzero(is_bot.to_numpy())
    for idx in bot_idx:
        item = lower.iat[idx]
        if "cc" in item or "irc" in item:
            role = "c2"
        elif "smtp" in item or "spam" in item:
            role = "spam"
        elif "http" in item:
            role = "http"
        elif "dns" in item:
            role = "dns"
        elif "icmp" in item:
            role = "icmp"
        elif "udp" in item:
            role = "udp"
        elif "tcp" in item:
            role = "tcp"
        else:
            role = "other"
        out[idx] = f"{family}_{role}"
    return out


def _features(frame: pd.DataFrame) -> np.ndarray:
    dur = pd.to_numeric(frame["Dur"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(np.float64)
    sport = _parse_port(frame["Sport"])
    dport = _parse_port(frame["Dport"])
    stos = pd.to_numeric(frame["sTos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    dtos = pd.to_numeric(frame["dTos"], errors="coerce").fillna(0.0).to_numpy(np.float64)
    pkts = pd.to_numeric(frame["TotPkts"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(np.float64)
    tot_b = pd.to_numeric(frame["TotBytes"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(np.float64)
    src_b = pd.to_numeric(frame["SrcBytes"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(np.float64)
    dst_b = np.maximum(0.0, tot_b - src_b)
    bpp = np.where(pkts > 0, tot_b / np.maximum(pkts, 1.0), 0.0)
    sbr = np.where(tot_b > 0, np.clip(src_b / np.maximum(tot_b, 1.0), 0.0, 1.0), 0.0)
    safe_dur = np.maximum(dur, 1e-3)
    pps = np.where(dur > 0, pkts / safe_dur, pkts)
    bps = np.where(dur > 0, tot_b / safe_dur, tot_b)

    direction = frame["Dir"].astype(str).str.strip()
    proto = frame["Proto"].astype(str).str.strip().str.lower()
    state = frame["State"].astype(str).str.strip().str.upper()

    return np.column_stack(
        [
            dur,
            sport,
            dport,
            stos,
            dtos,
            pkts,
            tot_b,
            src_b,
            dst_b,
            bpp,
            sbr,
            pps,
            bps,
            (direction == "->").to_numpy(float),
            (direction == "<->").to_numpy(float),
            (direction == "<-").to_numpy(float),
            (~direction.isin(["->", "<->", "<-"])).to_numpy(float),
            (proto == "tcp").to_numpy(float),
            (proto == "udp").to_numpy(float),
            (proto == "icmp").to_numpy(float),
            (~proto.isin(["tcp", "udp", "icmp"])).to_numpy(float),
            state.str.contains("S", na=False).to_numpy(float),
            state.str.contains("A", na=False).to_numpy(float),
            state.str.contains("P", na=False).to_numpy(float),
            state.str.contains("R", na=False).to_numpy(float),
            state.str.contains("F", na=False).to_numpy(float),
            (state == "CON").to_numpy(float),
            (state == "INT").to_numpy(float),
            (state == "REQ").to_numpy(float),
        ]
    )


def _scan(path: Path) -> tuple[np.ndarray, np.ndarray]:
    times, subs = [], []
    for chunk in pd.read_csv(path, usecols=["StartTime", "Label"], chunksize=CHUNK, dtype=str):
        ts = pd.to_datetime(chunk["StartTime"].str.strip(), format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
        ms = (ts.to_numpy("datetime64[us]").astype(np.int64) // 1000).astype(np.int64)
        times.append(ms)
        subs.append(_subtype(chunk["Label"], path.name))
    return np.concatenate(times), np.concatenate(subs)


def build(args) -> None:
    seeds = [int(v) for v in args.stream_seeds.split(",") if v.strip()]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("stream seeds must be unique and non-empty")
    source = Path(args.source_dir)
    times_parts, family_parts, starts = [], [], [0]
    for name in FILES:
        t_ms, sub = _scan(source / name)
        times_parts.append(t_ms)
        family_parts.append(sub)
        starts.append(starts[-1] + len(t_ms))
        print(f"scan {name} rows={len(t_ms)} attacks={int((sub != 'benign').sum())}", flush=True)

    times = np.concatenate(times_parts)
    family = np.concatenate(family_parts)
    labels = (family != "benign").astype(np.int64)
    valid_rows = np.flatnonzero(times > 0)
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
    raw = np.empty((len(wanted), len(FEATURES)), dtype=np.float64)
    for file_index, name in enumerate(FILES):
        offset = starts[file_index]
        for number, chunk in enumerate(pd.read_csv(source / name, chunksize=CHUNK, dtype=str)):
            lo = offset + number * CHUNK
            hi = lo + len(chunk)
            local = wanted[(wanted >= lo) & (wanted < hi)]
            if len(local):
                raw[np.searchsorted(wanted, local)] = _features(chunk.iloc[local - lo])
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
            "feature_names": np.asarray(FEATURES, dtype="<U64"),
            "class_names": np.asarray(["Benign", "Attack"], dtype="<U16"),
            "scaler_mean": scaler.mean_.astype(np.float64),
            "scaler_scale": scaler.scale_.astype(np.float64),
            "imputation_median": medians.astype(np.float64),
        }
        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "builder": "tools/build_natural_ctu13_stream.py",
            "dataset_key": DATASET,
            "dataset_name": "CTU-13 (Scenarios 9-10: Neris and Rbot)",
            "source_dir": str(source.resolve()),
            "source_sha256": source_sha256,
            "source_rows": int(len(times)),
            "file_order": list(FILES),
            "scenario": "Natural-Chronological",
            "stream_seed": seed,
            "stream_seed_set": seeds,
            "sample_seed": sample_seed,
            "window_size": args.window_size,
            "n_windows": args.n_windows,
            "warmup_windows": args.warmup_windows,
            "feature_count": len(FEATURES),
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
    parser.add_argument("--stream-seeds", default="7001,7002,7003")
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output-dir", default="prepared_streams_v2/natural")
    parser.add_argument("--window-size", type=int, default=4096)
    parser.add_argument("--n-windows", type=int, default=36)
    parser.add_argument("--warmup-windows", type=int, default=4)
    parser.add_argument("--sample-salt", type=int, default=20261215)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
