"""Causality, matched acquisition, budget and compatibility for closure pilots."""
import dataclasses
import json

import numpy as np
import pytest
import torch

from dasp_nids import verified_propagation as vp
from dasp_nids.runner import StreamingExperiment
from tests.test_fast_lane import config, recorder


@pytest.mark.parametrize("selector", ["uniform", "cluster_stratified"])
def test_fixed_timing_changes_only_availability(tmp_path, monkeypatch, selector):
    fast, bulk, predictions = recorder(monkeypatch)
    frames = {}
    for delay in (0, 3):
        name = f"delay{delay}"
        cfg = config(tmp_path, name, "fixed_schedule")
        cfg.training.label_delay = 3
        cfg.baselines.fast_lane_training_delay = delay
        cfg.baselines.fast_lane_fixed_selector = selector
        cfg.baselines.fast_lane_subwindow_delay = 0.5
        cfg.baselines.fast_lane_label_noise = 0.1
        frames[name] = StreamingExperiment(cfg).run().windows
        active = frames[name].loc[lambda f: ~f.warmup.astype(bool)]
        assert (active.fast_alarms_added == 0).all()
        assert (active.fast_budget_spent == 8).all()
        if delay:
            assert (active.iloc[:delay].fast_gradient_evaluations == 0).all()
            assert (active.fast_training_available_after_window == active.window + delay).all()
    for index in fast["delay0"]:
        np.testing.assert_array_equal(fast["delay0"][index], fast["delay3"][index])
        np.testing.assert_array_equal(bulk["delay0"][index], bulk["delay3"][index])
    left, right = [f.loc[~f.warmup.astype(bool), "fast_noisy_verdicts"].tolist() for f in frames.values()]
    assert left == right


def test_delayed_fixed_verdicts_cannot_affect_predictions_before_arrival(tmp_path, monkeypatch):
    fast, bulk, predictions = recorder(monkeypatch)
    cfg = config(tmp_path, "clean", "fixed_schedule")
    cfg.training.label_delay = 3
    cfg.baselines.fast_lane_training_delay = 3
    cfg.baselines.fast_lane_subwindow_delay = 0.5
    StreamingExperiment(cfg).run()
    load = StreamingExperiment._load_stream
    first = min(fast["clean"])

    def corrupt(self):
        stream = load(self)
        windows = []
        for w in stream.windows:
            y = w.y.clone()
            if w.index == first:
                y[torch.tensor(fast["clean"][first])] = 1 - y[torch.tensor(fast["clean"][first])]
            windows.append(dataclasses.replace(w, y=y))
        return dataclasses.replace(stream, windows=windows)

    monkeypatch.setattr(StreamingExperiment, "_load_stream", corrupt)
    cfg.output.run_name = "flipped"
    StreamingExperiment(cfg).run()
    for index in range(first, first + 4):
        np.testing.assert_array_equal(predictions["clean"][index], predictions["flipped"][index])


@pytest.mark.parametrize("scheduler", ["largest", "size_stratified"])
def test_exploration_never_overspends_or_certifies_single_draws(scheduler):
    rng = np.random.default_rng(4)
    x = np.vstack([rng.normal(j * 10, 0.1, (n, 3)) for j, n in enumerate([200, 30, 5])])
    y = np.r_[np.zeros(200, dtype=int), np.ones(35, dtype=int)]
    oracle = vp.LabelOracle(y, 16, costs=np.full(len(y), 2))
    result = vp.purity_verified_propagation(
        x, np.arange(len(x)), oracle, np.random.default_rng(5), initial_clusters=3,
        scheduler=scheduler, exploration_cost=4)
    assert oracle.spent <= 16
    assert 0 < result.diagnostics["exploration_spent"] <= 4
    assert len(oracle.queried) == len(set(oracle.queried))
    for record in result.diagnostics["records"]:
        if record["outcome"] == "pass":
            assert len(record["labels"]) == 4 and sum(record["labels"]) == 4


def test_default_purity_and_explicit_legacy_settings_are_identical():
    x = np.random.default_rng(2).normal(size=(100, 4))
    y = (x[:, 0] > 0).astype(int)
    outputs = []
    for extra in ({}, {"scheduler": "largest", "exploration_cost": 0, "max_query_cost": 1}):
        oracle = vp.LabelOracle(y, 16)
        result = vp.purity_verified_propagation(x, np.arange(100), oracle, np.random.default_rng(3), **extra)
        outputs.append((oracle.queried, result.alarms.tolist(), result.diagnostics))
    assert outputs[0][0:2] == outputs[1][0:2]


def test_adaptive_k_accounts_for_declared_maximum_cost():
    x = np.random.default_rng(1).normal(size=(200, 3))
    for cost in (1, 2, 3):
        k = vp.select_adaptive_k(x, 16, labels_per_test=4, max_query_cost=cost)
        assert (k + 3) * cost <= 16


@pytest.mark.parametrize("scheduler,reserve", [("size_stratified", 0), ("largest", 4), ("size_stratified", 4)])
def test_coverage_variants_do_not_read_unqueried_labels(tmp_path, monkeypatch, scheduler, reserve):
    from tests.test_jtit_revision import test_revision_fast_lane_variants_never_leak_unqueried_labels
    # Reuse the established anti-leakage harness with the newly added settings.
    test_revision_fast_lane_variants_never_leak_unqueried_labels(
        tmp_path,
        {"baselines.fast_lane_scheduler": scheduler, "baselines.fast_lane_exploration_cost": reserve},
        monkeypatch)
