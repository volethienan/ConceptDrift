"""Unit and anti-leakage tests for the JTIT Round-1 major-revision extensions."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dasp_nids import verified_propagation as vp
from dasp_nids.config import load_config
from dasp_nids.data import load_prepared_stream
from dasp_nids.runner import StreamingExperiment
from tests.test_fast_lane import config, recorder


def test_adaptive_k_respects_budget_and_finds_modes():
    rng = np.random.default_rng(7)
    blobs = np.vstack([rng.normal(loc, 0.2, (80, 5)) for loc in (-8.0, -3.0, 2.0, 7.0)])
    k16 = vp.select_adaptive_k(blobs, budget=16, labels_per_test=4, min_cluster=10, seed=1)
    assert 2 <= k16 <= 13
    k4 = vp.select_adaptive_k(blobs, budget=4, labels_per_test=4, min_cluster=10, seed=1)
    assert k4 == 1
    small = rng.normal(0, 1, (25, 4))
    assert vp.select_adaptive_k(small, budget=16, labels_per_test=4, min_cluster=10, seed=1) <= 2


def test_heterogeneous_oracle_spends_weighted_budget_without_leaking():
    y = np.array([0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int64)
    costs = np.array([1, 2, 2, 1, 3, 1, 2, 2], dtype=np.int64)
    oracle = vp.LabelOracle(y, budget=5, costs=costs)
    assert int(oracle.query(1)[0]) == 1 and oracle.spent == 2 and oracle.remaining == 3
    assert int(oracle.query(1)[0]) == 1 and oracle.spent == 2  # repeated query is free
    assert int(oracle.query(4)[0]) == 1 and oracle.spent == 5 and oracle.remaining == 0
    with pytest.raises(vp.LabelBudgetExceeded):
        oracle.query(0)


def test_unaffordable_queries_leave_weighted_budget_and_labels_untouched():
    oracle = vp.LabelOracle(np.array([1, 0, 1]), budget=3, costs=np.array([2, 2, 1]))
    with pytest.raises(vp.LabelBudgetExceeded):
        oracle.query([0, 1])
    assert oracle.spent == 0 and oracle.queried == []
    assert oracle.try_query(0) == 1
    assert oracle.try_query(1) is None
    assert oracle.spent == 2 and oracle.queried == [0]
    np.testing.assert_array_equal(oracle.query([0, 2, 2]), [1, 1, 1])
    assert oracle.spent == 3 and oracle.queried == [0, 2]


def test_purity_leaves_an_unaffordable_certificate_incomplete():
    x = np.ones((12, 1))
    oracle = vp.LabelOracle(np.ones(12), budget=7, costs=np.full(12, 2))
    result = vp.purity_verified_propagation(x, np.arange(12), oracle, np.random.default_rng(1))
    assert oracle.spent == 6
    assert len(result.queried) == 3
    assert result.groups == []
    assert result.diagnostics["records"][0]["outcome"] == "open"


def test_timing_report_uses_only_runs_with_complete_phase_timings(tmp_path):
    from tools.analyze_jtit_revision import _extra_window_diagnostics, timing_report

    pd.DataFrame({
        "warmup": [True, False, False],
        "prediction_decision_seconds": [50, 1, 2],
        "fast_lane_seconds": [50, 2, 3],
        "update_seconds": [50, 1, 3],
        "fast_budget_spent": [0, 16, 17],
    }).to_csv(tmp_path / "windows.csv", index=False)
    with pytest.raises(ValueError, match="out-of-budget"):
        _extra_window_diagnostics(tmp_path, cost_budget=16)
    measured = _extra_window_diagnostics(tmp_path)
    report = timing_report(pd.DataFrame([
        {"dataset": "old", "condition": "purity", "fast_lane_seconds_per_window": 25},
        {"dataset": "new", "condition": "purity"} | measured,
    ]), {})
    assert report["per_condition_seconds"] == [{
        "condition": "purity", "fast_lane_seconds_per_window": 2.5,
        "window_total_seconds_mean": 6.0, "window_total_seconds_p95": 7.8,
        "runs": 1, "datasets": 1,
    }]
    windows = pd.read_csv(tmp_path / "windows.csv").drop(columns="fast_lane_seconds")
    windows.to_csv(tmp_path / "windows.csv", index=False)
    assert _extra_window_diagnostics(tmp_path)["fast_lane_seconds_per_window"] == 0
    windows.assign(fast_lane="purity").to_csv(tmp_path / "windows.csv", index=False)
    assert np.isnan(_extra_window_diagnostics(tmp_path)["window_total_seconds_mean"])


@pytest.mark.parametrize(
    "extra",
    [
        {"baselines.fast_lane_k_rule": "adaptive"},
        {"baselines.fast_lane_subwindow_delay": 0.25},
        {"baselines.fast_lane_subwindow_delay": 0.50, "baselines.fast_lane": "representative"},
        {"baselines.fast_lane_subwindow_delay": 0.50, "baselines.fast_lane": "uniform_knn"},
        {"baselines.fast_lane_cost_model": "complexity", "baselines.fast_lane_high_cost": 2},
        {"baselines.fast_lane_cost_model": "boundary", "baselines.fast_lane_high_cost": 2},
        {
            "baselines.fast_lane_subwindow_delay": 0.50,
            "baselines.fast_lane_cost_model": "boundary",
            "baselines.fast_lane_high_cost": 2,
            "baselines.fast_lane_acceptance": "majority",
            "baselines.fast_lane_label_noise": 0.10,
        },
    ],
)
def test_revision_fast_lane_variants_never_leak_unqueried_labels(tmp_path, extra, monkeypatch):
    fast, bulk, predictions = recorder(monkeypatch)

    def build(name):
        cfg = config(tmp_path, name, "purity", fast=8)
        for key, value in extra.items():
            section, field = key.split(".")
            setattr(getattr(cfg, section), field, value)
        return cfg

    clean_cfg = build("clean")
    windows = StreamingExperiment(clean_cfg).run().windows
    evaluated = windows[~windows.warmup.astype(bool)]
    # Bulk delayed queries never exceed 32 - 8 = 24 even when heterogeneous cost yields < 8 fast labels
    assert set(evaluated.ground_truth_update_labels) <= {24}
    assert evaluated.fast_budget_spent.between(0, 8).all()
    if extra.get("baselines.fast_lane_subwindow_delay", 0.0) > 0:
        tau = extra["baselines.fast_lane_subwindow_delay"]
        window_size = clean_cfg.data.window_size
        cutoff = int(round(tau * window_size))
        suffix_counts = evaluated[[f"suffix_attack_{key}" for key in ("tp", "fn", "fp", "tn")]]
        assert (suffix_counts.sum(axis=1) == window_size - cutoff).all()
        for chosen in fast["clean"].values():
            assert (chosen < cutoff).all(), "sub-window causal lane queried a flow after cutoff"

    original = StreamingExperiment._load_stream

    def corrupted(self):
        stream = original(self)
        out = []
        for window in stream.windows:
            keep = torch.zeros(len(window.y), dtype=torch.bool)
            for source in (fast, bulk):
                if window.index in source["clean"]:
                    keep[torch.from_numpy(np.asarray(source["clean"][window.index]))] = True
            if window.index not in fast["clean"]:
                keep[:] = True
            out.append(dataclasses.replace(window, y=torch.where(keep, window.y, 1 - window.y)))
        return dataclasses.replace(stream, windows=out)

    monkeypatch.setattr(StreamingExperiment, "_load_stream", corrupted)
    StreamingExperiment(build("flipped")).run()
    for index in predictions["clean"]:
        np.testing.assert_array_equal(predictions["clean"][index], predictions["flipped"][index])


@pytest.mark.parametrize("method", ["hat_adapted", "gbdt_adapted", "soul_adapted"])
def test_new_sota_adapters_and_fast_lane_pairing(tmp_path, method):
    cfg = config(tmp_path, f"{method}_run", "purity", fast=8, method=method)
    cfg.data.n_windows = 6
    cfg.data.window_size = 256
    cfg.sota.epochs = 1
    cfg.sota.warmup_epochs = 1
    cfg.sota.gbdt_max_iter = 10
    windows = StreamingExperiment(cfg).run().windows
    evaluated = windows[~windows.warmup.astype(bool)]
    assert set(evaluated.fast_labels) == {8}
    assert set(evaluated.ground_truth_update_labels.dropna()) <= {24}


@pytest.mark.parametrize("method", ["hat_adapted", "gbdt_adapted"])
def test_extra_sota_adapters_never_leak_unqueried_labels(tmp_path, method, monkeypatch):
    queried: dict[str, dict[int, set[int]]] = {}
    orig_lane = StreamingExperiment._fast_lane_adapter
    orig_query = StreamingExperiment._query_indices

    def spy_lane(self, adapter, window, metrics, n_classes):
        out = orig_lane(self, adapter, window, metrics, n_classes)
        run = self.config.output.run_name
        if window.index in self._fast_queries:
            queried.setdefault(run, {}).setdefault(window.index, set()).update(
                int(i) for i in self._fast_queries[window.index]
            )
        return out

    def spy_query(self, window):
        chosen = orig_query(self, window)
        run = self.config.output.run_name
        queried.setdefault(run, {}).setdefault(window.index, set()).update(
            int(i) for i in chosen.tolist()
        )
        return chosen

    def build(name):
        cfg = config(tmp_path, f"{method}_{name}", "purity", fast=8, method=method)
        cfg.data.n_windows = 6
        cfg.data.window_size = 256
        cfg.training.label_delay = 1
        cfg.sota.gbdt_max_iter = 10
        return cfg

    monkeypatch.setattr(StreamingExperiment, "_fast_lane_adapter", spy_lane)
    monkeypatch.setattr(StreamingExperiment, "_query_indices", spy_query)
    clean_key = f"{method}_clean"
    clean = StreamingExperiment(build("clean")).run().windows
    original = StreamingExperiment._load_stream

    def corrupted(self):
        stream = original(self)
        cfg = self.config
        out = []
        for window in stream.windows:
            if window.index < cfg.data.warmup_windows:
                out.append(window)
                continue
            keep = torch.zeros(len(window.y), dtype=torch.bool)
            q_idx = sorted(queried.get(clean_key, {}).get(window.index, set()))
            if q_idx:
                keep[q_idx] = True
            out.append(dataclasses.replace(window, y=torch.where(keep, window.y, 1 - window.y)))
        return dataclasses.replace(stream, windows=out)

    monkeypatch.setattr(StreamingExperiment, "_load_stream", corrupted)
    flipped = StreamingExperiment(build("flipped")).run().windows
    assert list(clean.prediction_digest) == list(flipped.prediction_digest)
    evaluated = ~clean.warmup.astype(bool)
    assert not np.allclose(clean.macro_f1[evaluated], flipped.macro_f1[evaluated])


def test_gbdt_handles_all_benign_warmup(tmp_path):
    """CIC-IDS2017 and CTU-13 start with 100% benign warm-up windows."""
    cfg = config(tmp_path, "gbdt_benign_warm", "purity", fast=8, method="gbdt_adapted")
    cfg.data.n_windows = 6
    cfg.data.window_size = 256
    cfg.sota.gbdt_max_iter = 10
    original = StreamingExperiment._load_stream

    def benign_warmup(self):
        stream = original(self)
        out = [
            dataclasses.replace(w, y=torch.zeros_like(w.y)) if w.index < cfg.data.warmup_windows else w
            for w in stream.windows
        ]
        return dataclasses.replace(stream, windows=out)

    StreamingExperiment._load_stream_orig = original
    cfg_run = StreamingExperiment(cfg)
    cfg_run._load_stream = lambda: benign_warmup(cfg_run)
    res = cfg_run.run()
    assert len(res.windows) == 6


def test_regranulate_window_size_preserves_exact_flows(tmp_path):
    npz_path = tmp_path / "toy_stream.npz"
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, (8, 64, 6)).astype(np.float32)
    y = rng.integers(0, 2, (8, 64), dtype=np.int64)
    sub = np.where(y == 1, "dos", "benign").astype("<U16")
    phases = np.asarray(["warmup", "warmup", *(["chronological"] * 6)], dtype="<U24")
    np.savez_compressed(
        npz_path,
        x=x,
        y=y,
        subtypes=sub,
        phases=phases,
        feature_names=np.asarray([f"f{i}" for i in range(6)]),
        class_names=np.asarray(["Benign", "Attack"]),
    )
    base = load_prepared_stream(npz_path)
    half = load_prepared_stream(npz_path, regranulate_window_size=32)
    double = load_prepared_stream(npz_path, regranulate_window_size=128)
    assert len(half.windows) == 16 and sum(w.phase == "warmup" for w in half.windows) == 4
    assert len(double.windows) == 4 and sum(w.phase == "warmup" for w in double.windows) == 1
    base_eval_y = torch.cat([w.y for w in base.windows if w.phase != "warmup"])
    half_eval_y = torch.cat([w.y for w in half.windows if w.phase != "warmup"])
    double_eval_y = torch.cat([w.y for w in double.windows if w.phase != "warmup"])
    assert torch.equal(base_eval_y, half_eval_y) and torch.equal(base_eval_y, double_eval_y)


def test_jtit_revision_runner_plan_counts():
    from tools.run_jtit_revision import build_jobs, parser

    args = parser().parse_args(["--suite", "all"])
    jobs = build_jobs(args)
    assert len(jobs) > 7000
    assert all(j["suite"] != "e6_latency_cost" for j in jobs)
    assert {j["dataset"] for j in jobs} == {
        "nf-unsw-nb15-v3",
        "nf-cse-cic-ids2018-v3",
        "nf-ton-iot-v3",
        "cic-ids2017",
        "cidds-001",
        "cic-ids2017-improved",
        "ctu-13",
    }


def test_jtit_latency_cost_plan_has_270_matched_runs():
    from tools.run_jtit_revision import build_jobs, parser

    jobs = build_jobs(parser().parse_args(["--suite", "e6_latency_cost"]))
    cells = {
        (job["dataset"], job["stream_seed"], job["model_seed"])
        for job in jobs
    }
    assert len(jobs) == 270 and len(cells) == 45
    assert {job["dataset"] for job in jobs} == {"nf-cse-cic-ids2018-v3", "cidds-001", "ctu-13"}
    expected = {
        (lane, rule, noise)
        for lane, rule in (("representative", "all"), ("purity", "all"), ("purity", "majority"))
        for noise in (0.0, 0.10)
    }
    for dataset, stream_seed, model_seed in cells:
        settings = [
            job["overrides"] for job in jobs
            if (job["dataset"], job["stream_seed"], job["model_seed"]) == (dataset, stream_seed, model_seed)
        ]
        assert len(settings) == 6
        assert {
            (setting["baselines.fast_lane"], setting["baselines.fast_lane_acceptance"],
             setting["baselines.fast_lane_label_noise"])
            for setting in settings
        } == expected
        for setting in settings:
            assert setting["training.label_delay"] == 5
            assert setting["data.regranulate_window_size"] == 4096
            assert setting["baselines.update_label_budget"] == 128
            assert setting["baselines.fast_label_budget"] == 16
            assert setting["baselines.fast_lane_subwindow_delay"] == 0.50
            assert setting["baselines.fast_lane_cost_model"] == "boundary"
            assert setting["baselines.fast_lane_high_cost"] == 2


def test_jtit_latency_control_plan_matches_e6():
    from tools.run_jtit_revision import build_jobs, parser

    def jobs(suite):
        return build_jobs(parser().parse_args(["--suite", suite]))

    def pair(job):
        return job["dataset"], job["stream_seed"], job["model_seed"]

    reference = {
        pair(job): job["overrides"] for job in jobs("e6_latency_cost")
        if job["condition"] == "er+purity@d5_k16_tau50_cost_bound2_noise10"
    }
    controls = jobs("e7_latency_controls")
    assert len(controls) == 90
    for control in controls:
        counterpart = reference[pair(control)]
        settings = control["overrides"]
        if settings["baselines.fast_label_budget"]:
            assert settings == counterpart | {"baselines.fast_lane_suppress_suffix_alarms": True}
        else:
            for key in ("data.regranulate_window_size", "training.label_delay",
                        "baselines.update_label_budget", "baselines.fast_lane_subwindow_delay"):
                assert settings[key] == counterpart[key]
    assert all(job["suite"] != "e7_latency_controls" for job in jobs("all"))


def test_jtit_alarm_toggle_preserves_fast_and_bulk_queries(tmp_path, monkeypatch):
    fast, bulk, predictions = recorder(monkeypatch)
    for name, budget, suppress in (("full", 8, False), ("no_alarms", 8, True), ("delayed", 0, False)):
        cfg = config(tmp_path, name, "purity", fast=budget)
        cfg.baselines.fast_lane_subwindow_delay = 0.5
        cfg.baselines.fast_lane_cost_model = "boundary"
        cfg.baselines.fast_lane_label_noise = 0.10
        cfg.baselines.fast_lane_suppress_suffix_alarms = suppress
        windows = StreamingExperiment(cfg).run().windows
        evaluated = windows[~windows.warmup.astype(bool)]
        cutoff = cfg.data.window_size // 2
        counts = evaluated[[f"suffix_attack_{k}" for k in ("tp", "fn", "fp", "tn")]]
        assert (counts.sum(axis=1) == cutoff).all()
        if suppress:
            assert (evaluated.fast_alarms_added == 0).all()
        if not budget:
            assert set(evaluated.ground_truth_update_labels) == {32}
    for index in fast["full"]:
        np.testing.assert_array_equal(fast["full"][index], fast["no_alarms"][index])
        np.testing.assert_array_equal(bulk["full"][index], bulk["no_alarms"][index])
        np.testing.assert_array_equal(predictions["full"][index][:cutoff], predictions["no_alarms"][index][:cutoff])
