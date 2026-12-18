from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [256, 128, 64])
    dropout: float = 0.0
    architecture: str = "sequential"
    n_modules: int = 4
    module_dim: int = 64
    # Modular head width. None keeps the historical hidden_dims[-1] fusion
    # layer; 0 is a linear head on the concatenated module outputs.
    modular_head_dim: int | None = None
    # contiguous: modules see equal contiguous column blocks (historical);
    # semantic: one module per documented feature group (feature_groups.py).
    feature_grouping: str = "contiguous"
    # shared: one head on concatenated module outputs (historical); additive:
    # logits = sum of per-module heads + bias (repairs stay output-local).
    modular_head_type: str = "shared"
    additive_head_dim: int = 16


@dataclass
class DataConfig:
    source: str = "synthetic"
    path: str | None = None
    secondary_path: str | None = None
    scenario: str = "S1"
    window_size: int = 4096
    n_windows: int = 12
    warmup_windows: int = 3
    n_features: int = 32
    label_column: str = "Label"
    subtype_column: str = "Attack"
    task: str = "binary"
    start_row: int = 0
    chunksize: int = 65536
    sort_by_time: bool = False
    time_column: str = "FLOW_START_MILLISECONDS"
    include_partial_window: bool = False
    random_seed: int = 42
    stream_seed: int | None = None
    # prepared_npz only: feature columns removed at load time (shortcut
    # ablation); names absent from a stream's schema are ignored.
    drop_features: list[str] = field(default_factory=list)
    # prepared_npz only: when > 0, reshape the chronological flow sequence into
    # windows of this flow count while keeping identical warm-up and evaluated slices.
    regranulate_window_size: int = 0


@dataclass
class TrainingConfig:
    batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs_per_window: int = 1
    label_delay: int = 1
    device: str = "cpu"
    num_threads: int = 1
    model_seed: int | None = None


@dataclass
class DriftConfig:
    mmd_samples: int = 256
    calibration_windows: int = 3
    kappa: float = 2.5
    z_max: float = 8.0
    severity_threshold: float = 0.25
    emergency_severity_threshold: float = 0.45
    persistence: int = 2
    top_k: int = 2
    kernel_scales: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    cooldown_windows: int = 0


@dataclass
class DASPConfig:
    baseline: str = "full_dasp"
    eta_floor: float = 0.1
    eta_ceiling: float = 2.0
    conflict_weight: float = 1.0
    memory_size: int = 5000
    memory_batch_size: int = 256
    guard_ratio: float = 0.2
    lcb_z: float = 1.645
    refresh_reference_after_commit: bool = True
    utility_forgetting_weight: float = 1.0
    severity_forgetting_floor: float = 0.25
    utility_probe_samples: int = 256
    utility_probe_lr_scale: float = 1.0
    memory_guard_weight: float = 1.0
    severity_memory_guard_floor: float = 0.25
    recent_guard_tolerance: float = 0.02
    recurrence_departure_threshold: float = 0.25
    recurrence_return_threshold: float = 0.05
    recurrence_anchor_strength: float = 0.75
    recurrence_inference_anchor: bool = True
    compute_match_epochs: int = 3
    ewc_lambda: float = 10.0
    ewc_decay: float = 0.9
    # online_ewc_v2 only: windows between Fisher/anchor consolidations.
    ewc_anchor_interval: int = 4
    v7_balanced_replay: bool = False
    v7_replay_size: int = 512
    v7_rehearsal_candidates: bool = True
    v8_balanced_guard: bool = True
    v9_candidate_replay_size: int = 128
    v9_min_candidate_utility: float = 0.0
    v9_global_utility_ratio: float = 0.75
    v9_one_shot_recurrence: bool = True
    v9_recurrence_min_windows: int = 2
    v9_attempt_cooldown: int = 2
    v9_lazy_accept_lcb: float = 0.01
    v10_max_adaptive_layers: int = 2
    v10_min_layer_utility: float = 0.0
    v10_min_active_plasticity: float = 0.25
    v10_classifier_plasticity: float = 1.0
    v10_lazy_accept_lcb: float = 0.01
    v10_class_balanced_guard: bool = True
    v10_attack_guard_tolerance: float = 0.02
    v10_1_max_adaptive_layers: int = 3
    v10_1_new_sample_weight: float = 3.0
    v10_1_full_expansion_severity: float = 0.60
    v10_1_guard_lcb_budget: float = 0.02
    v10_1_attack_guard_extra_budget: float = 0.01
    v10_2_full_expansion_severity: float = 0.25
    v10_2_min_active_plasticity: float = 0.75
    v10_2_adaptation_epochs: int = 3
    v10_2_guard_lcb_budget: float = 0.03
    v10_2_attack_guard_extra_budget: float = 0.02
    v10_3_max_new_sample_weight: float = 6.0
    v11_label_budget: int = 256
    v11_candidate_replay_size: int = 1024
    v11_novelty_weight: float = 1.0
    v11_interference_weight: float = 0.5
    v11_balance_weight: float = 0.5
    v11_redundancy_weight: float = 0.25
    v11_min_per_class: int = 64
    v11_recovery_epochs: int = 6
    v11_focal_gamma: float = 2.0
    v11_effective_number_beta: float = 0.999
    v11_recovery_severity: float = 0.75
    v11_min_guard_attack_recall: float = 0.80
    v12_guard_min_macro_f1: float = 0.80
    v12_guard_min_attack_recall: float = 0.80
    v12_max_adaptive_layers: int = 3
    v13_similarity_replay_size: int = 1024
    v13_refresh_size: int = 64
    v13_refresh_layers: int = 1
    v13_macro_f1_tolerance: float = 0.0
    v13_per_class_recall_tolerance: float = 0.02
    modular_replay_size: int = 512
    modular_new_sample_weight: float = 3.0
    modular_background_plasticity: float = 0.25
    modular_repair_epochs: int = 2
    modular_emergency_epochs: int = 3
    v14_light_current_size: int = 256
    v14_light_replay_size: int = 512
    v14_light_layers: int = 1
    v14_light_epochs: int = 1
    v15_light_replay_size: int = 256
    v16_performance_reference_windows: int = 5
    v16_performance_min_history: int = 4
    v16_macro_f1_drop: float = 0.08
    v16_attack_recall_drop: float = 0.08
    v16_performance_cooldown: int = 2
    v16_max_adaptive_layers: int = 2
    v16_attack_recall_tolerance: float = 0.01
    v16_min_per_class_recall_tolerance: float = 0.01
    v17_adapter_max_rank: int = 8
    v17_adapter_scale: float = 1.0
    v17_input_adapter_dim: int = 16
    v17_fast_input_adapter_plasticity: float = 0.0
    v17_strong_input_adapter_plasticity: float = 1.0
    v17_fast_rank: int = 2
    v17_strong_rank: int = 8
    v17_fast_epochs: int = 1
    v17_strong_epochs: int = 3
    v17_strong_recovery_windows: int = 1
    v17_strong_base_layers: int = 0
    v17_fast_replay_size: int = 256
    v17_strong_replay_size: int = 1024
    v17_refresh_size: int = 256
    v17_new_sample_weight: float = 3.0
    v17_strong_new_sample_weight: float = 3.0
    v17_iwms_temperature: float = 0.10
    v17_iwms_confidence_power: float = 1.0
    v17_iwms_uniform_mix: float = 0.25
    v17_iwms_query_size: int = 512
    v17_macro_f1_tolerance: float = 0.0
    v17_attack_recall_tolerance: float = 0.01
    v17_min_per_class_recall_tolerance: float = 0.01
    v17_recent_mean_tolerance: float = 0.02
    v17_memory_mean_tolerance: float = 0.02
    v17_soft_commit_alphas: tuple[float, ...] = (
        1.0,
        0.5,
        0.25,
        0.125,
        0.0625,
    )
    # v18 keeps the backbone structurally frozen while addressing v17.5's
    # representation, replay self-confirmation, and small-guard bottlenecks.
    v18_modulation_scale: float = 0.5
    v18_fast_modulation_plasticity: float = 0.5
    v18_strong_modulation_plasticity: float = 1.0
    v18_replay_max_uniform_mix: float = 0.75
    v18_replay_js_threshold: float = 0.10
    v18_guard_history_size: int = 512
    v18_query_entropy_weight: float = 0.5
    v18_query_novelty_weight: float = 0.5
    v18_query_disagreement_weight: float = 0.25
    v18_query_global_fraction: float = 0.5
    v18_query_candidate_multiplier: int = 4
    v18_current_guard_fraction: float = 0.25
    v18_current_guard_min_per_class: int = 8
    v18_class_weight_multiplier: float = 2.0
    # Safety revision used only by the explicitly named development
    # ablations.  The published/current ``dasp`` path remains unchanged.
    safe_query_soft_class_fraction: float = 0.5
    safe_replay_uniform_mix: float = 1.0
    safe_guard_min_per_class: int = 4
    safe_accumulator_size: int = 256
    safe_accumulator_min_per_class: int = 8
    safe_strong_base_layers: int = 1
    v3_memory_min_class_quota: int = 256
    v3_query_rare_class_threshold: float = 0.05
    v3_query_rare_soft_fraction: float = 0.75
    v3_query_raw_diversity_fraction: float = 0.25
    v3_backbone_max_layers: int = 2
    v3_backbone_plasticity: float = 0.25
    v3_checkpoint_horizon: int = 5
    v3_checkpoint_min_gain: float = 0.0
    v3_rollback_class_recall_floor: float = 0.10
    v3_fallback_min_per_class: int = 8
    # DASP-v4 development path.  These values are global across datasets:
    # labels enter only after the configured delay, memory remains bounded,
    # and the informative selector operates inside true-label class quotas.
    v4_memory_recent_fraction: float = 0.20
    v4_memory_boundary_fraction: float = 0.50
    v4_memory_diversity_fraction: float = 0.20
    v4_memory_diversity_cap: int = 64
    v4_prior_history_size: int = 512
    v4_logit_adjust_tau: float = 0.50
    v4_logit_prior_smoothing: float = 1.0
    v4_logit_prior_floor: float = 0.05
    # Main DASP fast-path revision. Keeping this value in the resolved config
    # prevents legacy and upgraded runs from being resumed into one matrix.
    fast_revision: str = "event-gated-fused-v1"
    fast_warning_severity: float = 0.075
    fast_input_gate_samples: int = 64
    fast_stable_label_budget: int = 64
    fast_guard_history_size: int = 128
    fast_fast_replay_size: int = 128
    fast_strong_replay_size: int = 256
    fast_fast_epochs: int = 1
    fast_strong_epochs: int = 2
    fast_commit_alphas: tuple[float, ...] = (1.0, 0.5)


@dataclass
class BaselineConfig:
    """Hyperparameters for protocol-aligned external baselines."""

    update_label_budget: int = 256
    # How budget-matched methods choose their update labels; every policy is
    # label-blind (runner.QUERY_POLICIES). uniform is the historical contract.
    query_policy: str = "uniform"
    # Same-window verification (verified_propagation): fast_label_budget of
    # the update_label_budget labels are revealed for the current window right
    # after it is predicted; the rest arrive label_delay windows late. 0 keeps
    # the historical contract. fast_lane: uniform | representative | purity |
    # uniform_knn | hierarchical.
    fast_label_budget: int = 0
    # experience_replay replay draw: uniform (historical) or iwms, the
    # importance-weighted memory sampling of Csaba et al. (NeurIPS 2024): for
    # each of the newest unlabelled samples, replay the labelled memory sample
    # nearest to it in the model's last hidden representation.
    replay_sampling: str = "uniform"
    fast_lane: str = "purity"
    fast_lane_clusters: int = 8
    fast_lane_test_labels: int = 4
    fast_lane_epsilon: float = 0.3
    fast_lane_delta: float = 0.25
    # Also train at once on the fast-lane alarms as attack labels. Off by
    # default: on the development streams it raised FPR (ToN 5% -> 7%).
    fast_lane_pseudo_labels: bool = False
    # 0: alarms go to the verified window itself (incident triage, scored on
    # the flows the analyst did not label). h >= 1: prospective; the verified
    # clusters of window t become (centroid, radius) signatures that alarm
    # model-benign flows of window t + h, and the fast labels train the model
    # at window t + h - 1 (analyst latency of h windows).
    fast_lane_horizon: int = 0
    fast_lane_radius_quantile: float = 0.9
    # Ablations: split mixed clusters (purity); cluster the model-benign flows
    # or all flows; analyst error rate on fast labels.
    fast_lane_split: bool = True
    fast_lane_candidates: str = "benign"
    fast_lane_label_noise: float = 0.0
    # Purity ablations: partition method (kmeans | ward | random), clustering
    # space (log: signed log of the features | raw) and the smallest cluster
    # that may be verified.
    fast_lane_clusterer: str = "kmeans"
    fast_lane_space: str = "log"
    fast_lane_min_cluster: int = 10
    # Analyst error model for fast labels: independent per-flow flips
    # (fast_lane_label_noise), or correlated: whole look-alike groups
    # mislabelled ("group") or whole attack subtypes missed ("subtype"),
    # each with probability fast_lane_label_noise.
    fast_lane_noise_model: str = "independent"
    # Purity: stop after this many certified clusters per window (0 = no cap).
    fast_lane_max_certified: int = 0
    # purity lane: first draw of a cluster uniform (part of the certificate) or the
    # most suspicious member by model score (outside it); mixed clusters split by
    # k-means or by their drawn labels (nearest drawn member)
    fast_lane_screen: str = "uniform"
    fast_lane_split_rule: str = "kmeans"
    # certificate memory: signatures of clusters raised in window t alarm matching
    # model-benign flows of the next `fast_lane_memory` windows without new labels;
    # with memory_check each signature spends one uniform draw per window and is
    # renewed (one window at a time) only while that draw is attack
    fast_lane_memory: int = 0
    fast_lane_memory_check: bool = False
    # purity lane acceptance rule: "all" draws attack (the certificate) or a strict
    # attack majority of the draws (ablation: majority-label rule, no guarantee)
    fast_lane_acceptance: str = "all"
    # fast_lane=self_train: uniform fast labels plus self-training on the
    # model's confident predictions of the current window (pseudo-labels).
    fast_lane_selftrain_threshold: float = 0.95
    fast_lane_selftrain_cap: int = 256
    # fast_lane=anomaly: label-free Isolation Forest on labelled benign memory
    fast_lane_anomaly_alpha: float = 0.01
    # Cluster-count selection rule: "fixed" uses fast_lane_clusters; "adaptive"
    # chooses K_t per window without labels via budget-bounded Kneedle elbow.
    fast_lane_k_rule: str = "fixed"
    # Causal intra-window verification turnaround fraction tau in (0, 1):
    # Fast queries are restricted to the prefix. With the fast lane disabled,
    # this also selects the same suffix for scoring delayed-only controls.
    fast_lane_subwindow_delay: float = 0.0
    fast_lane_suppress_suffix_alarms: bool = False
    # Analyst query cost model: "uniform" (1 unit/flow), "complexity" (stealth/app
    # attacks cost fast_lane_high_cost units), or "boundary" (ambiguous flows near
    # model threshold cost fast_lane_high_cost units).
    fast_lane_cost_model: str = "uniform"
    fast_lane_high_cost: int = 2
    # Explicit post-review pilots. Defaults retain the historical lane.
    fast_lane_scheduler: str = "largest"
    fast_lane_exploration_cost: int = 0
    fast_lane_cost_aware_k: bool = False
    # fixed_schedule is a feature-only acquisition experiment, not adaptive purity.
    fast_lane_fixed_selector: str = "uniform"
    fast_lane_training_delay: int = 0
    ssf_label_budget: int = 256
    ssf_new_sample_weight: float = 3.0
    ssf_lwf_lambda: float = 0.5
    ssf_drift_p_value: float = 0.05
    ssf_mask_steps: int = 25
    ssf_mask_bins: int = 10
    ssf_allow_pseudo_labels: bool = False
    repshield_pca_threshold: float = 0.15
    repshield_subspace_energy: float = 0.95
    repshield_replay_ratio: float = 0.5
    cdda_hidden_dim: int = 32
    cdda_attention_heads: int = 4
    cdda_error_z: float = 2.0
    cdda_warning_patience: int = 3
    cdda_min_error_increase: float = 0.01
    # cdda_md_v2 only: windows used to re-estimate the threshold after a drift.
    cdda_recalibration_windows: int = 3
    periodic_ft_interval: int = 4

@dataclass
class RevisionConfig:
    enabled: bool = False
    protocol_version: str = "1.1"
    dataset_key: str | None = None
    label_budget: int = 512
    repair_candidate_size: int = 384
    gate_size: int = 128
    optimization_size: int = 128
    replay_size: int = 512
    fixed_modules: list[str] = field(
        default_factory=lambda: ["module_1", "module_2", "module_3"]
    )
    routing_namespace: str = "revision-routing-primary-v1"
    representation_plasticity: float = 1.0
    classifier_plasticity: float = 1.0
    change_tolerance: float = 1e-12
    performance_gate_enabled: bool = True
    common_label_exposure_baselines: bool = False
    feature_permutation_seed: int | None = None
    feature_permutation_namespace: str = "revision-feature-order-v1"
    event_matched_diagnostics: bool = False
    event_matched_controls: list[str] = field(
        default_factory=lambda: ["A2", "A3", "A4", "A5", "A6", "A9"]
    )


@dataclass
class OutputConfig:
    directory: str = "outputs"
    save_checkpoints: bool = False
    run_name: str | None = None


@dataclass
class OriginalReviewConfig:
    """Corrections to original modular_dasp and explicitly optional experiments.

    Defaults preserve its architecture, memory, native routing/plasticities,
    replay, weighting, background updates and original label-access protocol.
    """
    enabled: bool = True
    gate_policy: str = "supported_classes"
    routing: str = "native"
    routing_k: int | None = None
    replay_enabled: bool = True
    weighting_enabled: bool = True
    performance_gate_enabled: bool = True
    balanced_selection: bool = True
    label_mode: str = "original"
    event_schedule: str | None = None
    # The historical helper actually used 1.0, despite YAML eta_ceiling=2.
    effective_eta_ceiling: float = 1.0
    verify_locality: bool = True


@dataclass
class DaspV2Config:
    """DASP-v2 (modular_dasp_v2). Pre-registration section 4, components C1-C3.

    Every component has a switch for ablation. All decisions use only the
    labels queried under the common label-blind budget and labels that
    arrived in earlier windows.
    """
    # Label contract: label-blind uniform query of baselines.update_label_budget,
    # split into training and gate roles.
    gate_fraction: float = 0.25
    # C1: evidence gate. A class is assessed only with >= gate_min_support
    # labels; health is certified when the Wilson lower bound of its recall
    # is >= gate_threshold. gate_policy: wilson | point | off.
    gate_policy: str = "wilson"
    gate_min_support: int = 20
    gate_threshold: float = 0.80
    gate_z: float = 1.96
    # Gate labels from the most recent windows pooled with the current ones.
    gate_buffer_windows: int = 2
    # C2: routing for repairs. utility | native | all | classifier.
    routing: str = "utility"
    routing_top_k: int = 2
    utility_probe_epochs: int = 1
    utility_min_gain: float = 0.0
    # Updates without drift or gate degradation: classifier | native | all | none.
    background: str = "classifier"
    background_plasticity: float = 0.25
    repair_epochs: int = 2
    # C3: logit-adjusted loss (Menon et al., ICLR 2021); 0 disables.
    logit_adjustment_tau: float = 1.0
    # Prior used by the logit-adjusted loss: memory (arrived labels) or batch
    # (weighted class frequencies of the training batch, as in Menon et al.;
    # with tau=1 the raw logits then target a uniform-prior classifier).
    logit_adjustment_prior: str = "memory"
    # Label-shift correction at prediction time: none | em (Saerens et al.,
    # 2002) | acc (adjusted classify-and-count / hard BBSE). The target prior
    # is estimated from unlabeled windows; logits += prior_strength * log prior.
    prior_correction: str = "none"
    prior_strength: float = 1.0
    # previous: estimate from the preceding window (causal for per-flow
    # decisions); current: from the window being predicted (batch-transductive).
    prior_source: str = "previous"
    prior_clip: float = 0.001
    # Inference-time quarantine: a module whose current representation is far
    # (robust z >= quarantine_z) from its trusted reference is replaced by its
    # reference mean when predicting, until a labeled repair refreshes it.
    # Blockwise heads: whether the shared head core (fusion bias, LayerNorm)
    # keeps adapting after warm-up; module blocks follow their modules.
    head_core_update: bool = False
    # Class-conditional drift attribution: per feature group and class, MMD of
    # the current window (classes from the model's own predictions) against
    # warm-up references; combined with the representation z of the drift
    # monitor. none | pseudo | labels (queried delayed labels, majority-safe).
    attribution: str = "none"
    attribution_min_class: int = 64
    attribution_repr_weight: float = 1.0
    quarantine: bool = False
    quarantine_z: float = 6.0
    quarantine_samples: int = 512
    replay_enabled: bool = True
    # False draws replay uniformly from memory instead of class-balanced.
    balanced_replay: bool = True
    new_sample_weight: float = 3.0
    # After the gate decision, also train on the gate labels (already acquired).
    train_on_gate: bool = False
    verify_locality: bool = True
    # Routed recalibration. Before predicting, the attributed feature group is
    # mapped back to its warm-up class-conditional median/IQR when the shift
    # is explained by such a recalibration (residual z < realign_z); delayed
    # labels revert maps that raise the labelled loss.
    # none | attributed | random (same trigger, random group) | global (every
    # group, every window, no attribution or acceptance test).
    realign: str = "none"
    realign_z: float = 20.0
    # A group must trigger in this many consecutive windows, unless its z is
    # at least realign_fast_factor * realign_z (a fault, not window noise).
    realign_persistence: int = 2
    realign_fast_factor: float = 5.0
    # Re-estimate active maps every window; recalibrate only features whose
    # change exceeds twice the warm-up window-to-window change.
    realign_refresh: bool = True
    realign_feature_mask: bool = True
    # A measurement change moves every class the same way: accept a map only
    # if it returns each class with enough members to that class's warm-up
    # medians (a new attack family moves the attack class alone).
    realign_class_check: bool = True
    realign_class_tolerance: float = 0.5
    realign_accept: bool = True
    realign_validate: bool = True
    realign_margin: float = 0.0


@dataclass
class SotaConfig:
    """Budget-matched adaptations of published baselines (sota_adapters.py).

    Learning rate and weight decay come from ``training``; buffers are sized by
    ``dasp.memory_size`` so every replaying method gets the same memory.
    """

    warmup_epochs: int = 4
    epochs: int = 1
    # Recent queried label sets kept to calibrate decision thresholds.
    calibration_windows: int = 8
    # AOC-IDS (Zhang et al., INFOCOM 2024): CRC temperature, pseudo-label flips.
    aoc_temperature: float = 0.02
    aoc_flip_fraction: float = 0.2
    # CND-IDS (Fuhrman et al., DAC 2025).
    cnd_latent_dim: int = 30
    cnd_threshold: str = "quantile"  # quantile | labelled_f1
    cnd_quantile: float = 0.95
    cnd_margin: float = 2.0
    cnd_lwf_strength: float = 0.1
    cnd_reg_strength: float = 0.1
    cnd_max_teachers: int = 5
    cnd_cluster_options: list[int] = field(default_factory=lambda: [100, 300, 500, 1000, 2000])
    # SOUL (Amalapuram et al., 2024).
    soul_alpha: float = 9.0
    soul_memory_batch_fraction: float = 0.2
    soul_minority_allocation: float = 0.3
    soul_gpm_threshold: float = 0.95
    soul_gpm_hidden_threshold: float = 0.99
    soul_gpm_samples: int = 1000
    # Adaptive Random Forest (Gomes et al., 2017; River).
    arf_n_models: int = 10
    arf_lambda: float = 6.0
    arf_grace_period: int = 50
    arf_max_features: str = "sqrt"
    arf_leaf_prediction: str = "nba"  # mc (majority class) | nb | nba
    # Hoeffding Adaptive Tree (Bifet & Gavalda, 2009; River).
    hat_grace_period: int = 50
    hat_leaf_prediction: str = "nba"
    # Sliding-window / bounded-replay HistGradientBoosting (tabular GBDT NIDS).
    gbdt_max_iter: int = 50
    gbdt_max_leaf_nodes: int = 31
    gbdt_learning_rate: float = 0.1


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    dasp: DASPConfig = field(default_factory=DASPConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    revision: RevisionConfig = field(default_factory=RevisionConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    original_review: OriginalReviewConfig = field(default_factory=OriginalReviewConfig)
    dasp_v2: DaspV2Config = field(default_factory=DaspV2Config)
    sota: SotaConfig = field(default_factory=SotaConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _construct(cls: type, raw: dict[str, Any] | None):
    return cls(**(raw or {}))


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return ExperimentConfig(
        model=_construct(ModelConfig, raw.get("model")),
        data=_construct(DataConfig, raw.get("data")),
        training=_construct(TrainingConfig, raw.get("training")),
        drift=_construct(DriftConfig, raw.get("drift")),
        dasp=_construct(DASPConfig, raw.get("dasp")),
        baselines=_construct(BaselineConfig, raw.get("baselines")),
        revision=_construct(RevisionConfig, raw.get("revision")),
        output=_construct(OutputConfig, raw.get("output")),
        original_review=_construct(OriginalReviewConfig, raw.get("original_review")),
        dasp_v2=_construct(DaspV2Config, raw.get("dasp_v2")),
        sota=_construct(SotaConfig, raw.get("sota")),
    )
