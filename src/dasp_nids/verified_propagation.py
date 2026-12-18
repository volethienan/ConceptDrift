"""Same-window incident verification under label delay.

Bulk labels arrive ``label_delay`` windows late, but an analyst can verify a
few flows of the current window at once (the fast lane). Attack bursts are
homogeneous, so one verified flow can stand for a whole group of flows. The
functions here spend a fast-label budget on the flows the model currently
calls benign and return the flows to raise as attack in the same window.

Every function reads labels only through ``LabelOracle``, which records each
query and enforces the budget; no other label of the window is reachable.

* ``purity_verified_propagation``: clusters are verified with ``r`` labels
  drawn uniformly at random from the cluster. An attack verdict is spread to
  the whole cluster only when the one-sided Clopper-Pearson lower bound on
  its attack fraction is at least ``1 - epsilon`` (level ``delta``); a
  cluster with mixed labels is split and its children are verified with
  fresh draws. A cluster with benign share above ``epsilon`` passes this
  individual test with probability at most ``delta`` under its assumptions.
* ``representative_propagation``: one label per cluster, nearest to the
  centroid, spread without a purity test (the pilot "alarm-then-verify").
* ``uniform_knn_propagation``: uniform fast labels; each candidate takes the
  label of its nearest verified flow.
* ``hierarchical_sampling``: Dasgupta and Hsu (ICML 2008) on a Ward tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.stats import beta
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier


class LabelBudgetExceeded(RuntimeError):
    pass


class LabelOracle:
    """Reveals labels of single flows, records each query, enforces a budget.

    ``noise`` models analyst mistakes: each flow's revealed label is flipped
    with that probability (fixed per flow, so a repeated query agrees).
    ``costs`` models heterogeneous verification effort (default 1 unit per flow);
    costs are read only for queried flows, so no unqueried flow's cost is touched.
    """

    def __init__(self, labels: np.ndarray, budget: int, noise: float = 0.0,
                 rng: np.random.Generator | None = None,
                 costs: np.ndarray | None = None):
        labels = np.asarray(labels).astype(np.int64)
        if noise > 0:
            flips = (rng or np.random.default_rng(0)).random(len(labels)) < noise
            labels = np.where(flips, 1 - labels, labels)
        self._labels = labels
        self._costs = None if costs is None else np.maximum(1, np.asarray(costs, dtype=np.int64))
        self.budget = int(budget)
        self.queried: list[int] = []
        self.spent: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.budget - self.spent)

    def query(self, indices) -> np.ndarray:
        indices = np.atleast_1d(np.asarray(indices, dtype=np.int64))
        seen = self._seen
        fresh = []
        for raw in indices:
            idx = int(raw)
            if idx not in seen:
                fresh.append(idx)
                seen.add(idx)
        cost = len(fresh) if self._costs is None else int(self._costs[fresh].sum())
        if cost > self.remaining:
            raise LabelBudgetExceeded(f"query costs {cost}, {self.remaining} left")
        self.queried.extend(fresh)
        self.spent += cost
        return self._labels[indices].astype(np.int64)

    def try_query(self, index: int, *, reserve: int = 0) -> int | None:
        """Return a single verdict, or None if it cannot be paid for."""
        cost = 0 if index in self._seen else (1 if self._costs is None else int(self._costs[index]))
        if reserve < 0:
            raise ValueError("reserve must be nonnegative")
        if cost > self.remaining - reserve:
            return None
        try:
            return int(self.query(index)[0])
        except LabelBudgetExceeded:
            return None

    @property
    def _seen(self) -> set[int]:
        return set(self.queried)


COMPLEX_SUBTYPE_KEYWORDS = (
    "brute", "patator", "ftp", "ssh", "web", "sql", "xss", "slow",
    "infiltration", "backdoor", "exploit", "shellcode", "worm", "fuzzer",
    "analysis", "heartbleed", "bot", "c2", "spam", "http",
)


def verification_costs(subtypes: np.ndarray | None, attack_score: np.ndarray | None,
                       n_flows: int, model: str = "uniform", high_cost: int = 2) -> np.ndarray | None:
    """Per-flow analyst verification cost (None for uniform unit cost)."""
    if model == "uniform":
        return None
    high = max(1, int(high_cost))
    if model == "boundary":
        if attack_score is None or len(attack_score) != n_flows:
            return np.ones(n_flows, dtype=np.int64)
        ambiguous = np.abs(np.asarray(attack_score, dtype=float) - 0.5) < 0.25
        return np.where(ambiguous, high, 1).astype(np.int64)
    if model == "complexity":
        if subtypes is None or len(subtypes) != n_flows:
            return np.ones(n_flows, dtype=np.int64)
        names = np.char.lower(np.asarray(subtypes, dtype=str))
        hard = np.zeros(n_flows, dtype=bool)
        for kw in COMPLEX_SUBTYPE_KEYWORDS:
            hard |= np.char.find(names, kw) >= 0
        return np.where(hard, high, 1).astype(np.int64)
    raise ValueError(f"unknown verification cost model {model!r}")


def select_adaptive_k(z: np.ndarray, budget: int, labels_per_test: int = 4,
                      min_cluster: int = 10, seed: int = 0,
                      max_query_cost: int = 1) -> int:
    """Choose initial cluster count K_t without labels via budget-bounded Kneedle elbow.

    Feasibility requires K_t + (r - 1) <= k so even the last screened cluster
    can still complete r confirmation draws, and K_t <= |C_t| / (2 * min_cluster).
    Within [2, K_max], Kneedle picks the elbow of k-means inertia on a <=512-flow
    subsample of z.
    """
    if max_query_cost < 1:
        raise ValueError("max_query_cost must be positive")
    n = len(z)
    capacity = int(budget) // int(max_query_cost)
    k_max = min(16, max(1, capacity - int(labels_per_test) + 1), max(1, n // max(2 * int(min_cluster), 1)))
    if k_max <= 2:
        return max(1, k_max)
    rng = np.random.default_rng(seed)
    sub = z[rng.choice(n, 512, replace=False)] if n > 512 else z
    n_unique = len(np.unique(sub, axis=0))
    k_max = min(k_max, n_unique)
    if k_max <= 2:
        return max(1, k_max)
    options = sorted({k for k in (2, 3, 4, 6, 8, 10, 12, 16) if 2 <= k <= k_max} | {2, k_max})
    if len(options) < 3:
        return int(options[-1])
    inertias = np.asarray(
        [KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=30, random_state=seed).fit(sub).inertia_
         for k in options],
        dtype=float,
    )
    span_y = inertias[0] - inertias[-1]
    if span_y <= 1e-12:
        return int(options[0])
    xn = (np.asarray(options, dtype=float) - options[0]) / (options[-1] - options[0])
    yn = (inertias - inertias[-1]) / span_y
    chord = 1.0 - xn
    gap = chord - yn
    best = int(np.argmax(gap))
    return int(options[best]) if gap[best] > 0 else int(options[len(options) // 2])


@dataclass
class Verification:
    """Fast-lane outcome for one window."""

    queried: np.ndarray
    alarms: np.ndarray  # flows raised as attack (queried attacks included)
    pseudo_indices: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    pseudo_labels: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))
    diagnostics: dict = field(default_factory=dict)
    # groups of flows alarmed as one verified unit (certified clusters)
    groups: list = field(default_factory=list)


def group_signatures(z: np.ndarray, groups: list, quantile: float = 0.9) -> list[tuple[np.ndarray, float]]:
    """(centroid, radius) of each alarmed group in cluster space; the radius is
    the ``quantile`` of member distances to the centroid."""
    out = []
    for members in groups:
        if not len(members):
            continue
        centroid = z[members].mean(axis=0)
        radius = float(np.quantile(np.linalg.norm(z[members] - centroid, axis=1), quantile))
        out.append((centroid, radius))
    return out


def match_signatures(z: np.ndarray, candidates: np.ndarray, signatures: list) -> np.ndarray:
    """Candidates inside the radius of any signature (verified on an earlier window)."""
    if not len(candidates) or not signatures:
        return np.empty(0, np.int64)
    inside = np.zeros(len(candidates), dtype=bool)
    for centroid, radius in signatures:
        inside |= np.linalg.norm(z[candidates] - centroid, axis=1) <= radius
    return candidates[inside].astype(np.int64)


class AnomalyAlarm:
    """Label-free baseline: Isolation Forest fitted once on reference benign
    flows (labels already revealed); alarms candidates scoring above the
    ``1 - alpha`` quantile of the reference scores."""

    def __init__(self, reference: np.ndarray, alpha: float = 0.01, seed: int = 0):
        from sklearn.ensemble import IsolationForest

        z = cluster_space(reference)
        self.forest = IsolationForest(n_estimators=100, random_state=seed).fit(z)
        self.threshold = float(np.quantile(-self.forest.score_samples(z), 1 - alpha))

    def alarms(self, x: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        if not len(candidates):
            return np.empty(0, np.int64)
        score = -self.forest.score_samples(cluster_space(x[candidates]))
        return candidates[score > self.threshold].astype(np.int64)


NOISE_MODELS = ("independent", "group", "subtype")


def correlated_labels(labels: np.ndarray, x: np.ndarray, subtypes: np.ndarray | None, model: str,
                      eta: float, rng: np.random.Generator, groups: int = 32) -> np.ndarray:
    """Analyst labels under correlated errors (the oracle then adds no noise).

    ``group``: the window is split into ``groups`` look-alike groups (k-means
    on the clustering space, seeded by the oracle, not by any fast lane) and
    every flow of a group is mislabelled when the analyst misjudges that
    group, with probability ``eta`` per group. ``subtype``: the analyst fails
    to recognise an attack subtype, with probability ``eta`` per subtype
    present, and labels all of its flows benign (benign flows stay correct).
    """
    labels = np.asarray(labels).astype(np.int64).copy()
    if model == "group":
        assignment = _kmeans(cluster_space(x), groups, int(rng.integers(2**31)))
        for g in np.unique(assignment):
            if rng.random() < eta:
                members = assignment == g
                labels[members] = 1 - labels[members]
        return labels
    if model == "subtype":
        if subtypes is None:
            raise ValueError("subtype noise needs attack subtypes")
        names = np.asarray(subtypes).astype(str)
        # iterate over every subtype name of the window (not only attack ones), so the
        # draws do not depend on labels of flows nobody queried
        for name in sorted(set(names.tolist())):
            if rng.random() < eta:
                labels[(names == name) & (labels == 1)] = 0
        return labels
    raise ValueError(f"unknown correlated noise model {model}")


def ilab_queries(x: np.ndarray, candidates: np.ndarray, attack_score: np.ndarray, oracle: LabelOracle,
                 rng: np.random.Generator, *, budget: int, clusters: int) -> Verification:
    """ILAB-style query selection (Beaugnon et al. 2017), no propagation.

    Half of the budget goes to the flows closest to the decision threshold
    (uncertainty sampling); the other half to rare-category detection: the
    model-benign candidates are clustered and, in each cluster, the member
    farthest from its centroid (the most atypical one) is queried. Only the
    queried flows are known; queried attacks are raised as alarms.
    """
    uncertain_budget = budget // 2
    order = np.argsort(np.abs(np.asarray(attack_score, dtype=float) - 0.5), kind="stable")
    if oracle._costs is None:
        oracle.query(order[:uncertain_budget])
    else:
        for idx in order[:uncertain_budget]:
            if oracle.remaining <= 0:
                break
            oracle.try_query(int(idx))
    rare_budget = budget - len(oracle.queried)
    if rare_budget > 0 and len(candidates) >= 2:
        z = cluster_space(x[candidates])
        assignment = _kmeans(z, min(clusters, rare_budget), int(rng.integers(2**31)))
        for c in np.unique(assignment):
            if oracle.remaining <= 0:
                break
            inside = np.flatnonzero(assignment == c)
            centre = z[inside].mean(axis=0)
            pick = candidates[inside[np.argmax(((z[inside] - centre) ** 2).sum(axis=1))]]
            if int(pick) not in oracle._seen:
                oracle.try_query(int(pick))
    queried = np.asarray(oracle.queried, dtype=np.int64)
    attacks = queried[oracle.query(queried) == 1] if len(queried) else queried
    return Verification(queried, attacks.astype(np.int64))


def cluster_space(x: np.ndarray) -> np.ndarray:
    """Signed log scale: the z-scored flow features are heavy tailed."""
    return np.sign(x) * np.log1p(np.abs(x))


def clopper_pearson_lower(successes: int, trials: int, delta: float) -> float:
    if trials == 0 or successes == 0:
        return 0.0
    return float(beta.ppf(delta, successes, trials - successes + 1))


def novelty_candidates(reference: np.ndarray, x: np.ndarray, model_benign: np.ndarray,
                       alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Model-benign flows that a reference-benign-vs-now classifier flags (cross-fitted).

    ``reference`` holds flows of earlier windows whose labels have arrived and
    are benign. The threshold is the ``1 - alpha`` quantile of held-out
    reference scores, so no label of the current window is used.
    """
    order = rng.permutation(len(reference))
    fit, calibration = reference[order[: len(order) // 2]], reference[order[len(order) // 2:]]
    halves = np.array_split(rng.permutation(len(x)), 2)
    score, calibration_scores = np.zeros(len(x)), []
    for train_half, score_half in ((halves[0], halves[1]), (halves[1], halves[0])):
        features = np.concatenate([fit, x[train_half]])
        target = np.r_[np.zeros(len(fit)), np.ones(len(train_half))]
        weight = np.where(target == 1, len(fit) / len(train_half), 1.0)
        classifier = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, random_state=0)
        classifier.fit(features, target, sample_weight=weight)
        score[score_half] = classifier.predict_proba(x[score_half])[:, 1]
        calibration_scores.append(classifier.predict_proba(calibration)[:, 1])
    threshold = np.quantile(np.mean(calibration_scores, axis=0), 1 - alpha)
    return np.flatnonzero((score > threshold) & model_benign)


def _kmeans(z: np.ndarray, k: int, seed: int) -> np.ndarray:
    k = max(1, min(k, len(np.unique(z, axis=0))))
    if k == 1:
        return np.zeros(len(z), dtype=np.int64)
    return KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(z)


CLUSTERERS = ("kmeans", "ward", "random")


def _partition(z: np.ndarray, k: int, seed: int, method: str = "kmeans") -> np.ndarray:
    """Split ``z`` into at most ``k`` groups: k-means (default), Ward
    agglomeration, or a random partition (ablation: no feature structure)."""
    if method == "kmeans":
        return _kmeans(z, k, seed)
    if method == "ward":
        k = max(1, min(k, len(np.unique(z, axis=0))))
        if k == 1:
            return np.zeros(len(z), dtype=np.int64)
        from sklearn.cluster import AgglomerativeClustering
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(z).astype(np.int64)
    if method == "random":
        k = max(1, min(k, len(z)))
        return np.random.default_rng(seed).integers(0, k, size=len(z)).astype(np.int64)
    raise ValueError(f"unknown clusterer {method}; expected one of {CLUSTERERS}")


def feature_space(x: np.ndarray, space: str = "log") -> np.ndarray:
    """Clustering space: signed log (default) or the raw z-scored features."""
    if space == "log":
        return cluster_space(x)
    if space == "raw":
        return np.asarray(x, dtype=float)
    raise ValueError(f"unknown cluster space {space}")


def fixed_query_schedule(x: np.ndarray, budget: int, seed: int,
                         selector: str = "uniform", clusters: int = 8) -> np.ndarray:
    """Label- and model-blind ordered acquisition IDs for timing-only controls.

    Inputs must contain only the already available prefix. Cluster-stratified
    acquisition cycles through feature clusters, taking uniform draws within each.
    This intentionally has no label-dependent stopping or model-benign filter.
    """
    rng = np.random.default_rng(seed)
    count = min(max(0, int(budget)), len(x))
    if selector == "uniform":
        return rng.choice(len(x), count, replace=False).astype(np.int64)
    if selector != "cluster_stratified":
        raise ValueError(f"unknown fixed selector {selector!r}")
    if not count:
        return np.empty(0, dtype=np.int64)
    groups = _partition(feature_space(x, "log"), min(clusters, len(x)), seed, "kmeans")
    pools = [list(rng.permutation(np.flatnonzero(groups == c))) for c in np.unique(groups)]
    order = rng.permutation(len(pools))
    selected = []
    while len(selected) < count:
        for i in order:
            if pools[i] and len(selected) < count:
                selected.append(pools[i].pop())
    return np.asarray(selected, dtype=np.int64)


def purity_verified_propagation(x: np.ndarray, candidates: np.ndarray, oracle: LabelOracle,
                                rng: np.random.Generator, *, initial_clusters: int = 8,
                                labels_per_test: int = 4, epsilon: float = 0.3,
                                delta: float = 0.25, min_cluster: int = 10,
                                split_mixed: bool = True, clusterer: str = "kmeans",
                                space: str = "log", max_certified: int = 0,
                                screen: str = "uniform", split_rule: str = "kmeans",
                                attack_score: np.ndarray | None = None,
                                acceptance: str = "all",
                                k_rule: str = "fixed", scheduler: str = "largest",
                                exploration_cost: int = 0,
                                max_query_cost: int = 1) -> Verification:
    """Screen clusters of ``candidates`` with one random label, confirm attack ones, spread certified attacks.

    Each cluster draws members uniformly at random without replacement, one
    label at a time. A benign first draw drops the cluster (screening, largest
    clusters first). A cluster whose draws so far are all attack is confirmed
    before any new cluster is screened; once ``labels_per_test`` draws are all
    attack and the Clopper-Pearson lower bound on its attack fraction is at
    least ``1 - epsilon`` (level ``delta``), the whole cluster is alarmed. A
    cluster that shows both labels is split in two (k-means on the members not
    yet drawn) and the children start afresh. Certification needs all of a
    cluster's draws to be attack, so a cluster whose benign fraction exceeds
    ``epsilon`` passes with probability at most ``(1 - epsilon) ** labels_per_test``.

    ``diagnostics["records"]`` lists every cluster that entered the queue with
    its members, the labels drawn and its outcome (``pass``; ``benign``: first
    draw benign; ``mixed``: both labels drawn, split or dropped; ``small``;
    ``open``: the budget ran out first), so the certificate can be audited
    against ground truth outside this function.

    ``screen="suspicion"`` separates detection from certification: the first
    draw of a cluster is its member with the highest model attack score, and
    it does not count towards the certificate, which then needs
    ``labels_per_test`` further uniform draws, all attack. The bound is
    unchanged because only uniform draws enter it. ``split_rule="guided"``
    splits a mixed cluster by its drawn labels: every undrawn member joins
    the side (attack or benign) of its nearest drawn member. Children are
    formed before any of their own members is drawn, so the bound still
    holds for each child conditionally on its membership.

    ``acceptance="majority"`` is an ablation of the acceptance rule on the same
    clusters: after an attack screening draw the cluster always receives all
    ``labels_per_test`` draws and is raised when a strict majority of them are
    attack (the symmetric, majority-label rule of hierarchical sampling, without
    its confidence bound); otherwise it is split like a mixed cluster. It gives
    no one-sided guarantee.
    """
    if acceptance not in ("all", "majority"):
        raise ValueError(f"unknown acceptance rule {acceptance}")
    if scheduler not in {"largest", "size_stratified"}:
        raise ValueError(f"unknown scheduler {scheduler!r}")
    if not 0 <= exploration_cost < oracle.budget:
        raise ValueError("exploration_cost must be in [0, budget)")
    reserve = min(int(exploration_cost), oracle.remaining)
    if clopper_pearson_lower(labels_per_test, labels_per_test, delta) < 1 - epsilon:
        raise ValueError("labels_per_test all-attack draws cannot reach 1 - epsilon at level delta")
    if screen not in ("uniform", "suspicion") or split_rule not in ("kmeans", "guided"):
        raise ValueError(f"unknown screen {screen} or split rule {split_rule}")
    if screen == "suspicion" and attack_score is None:
        raise ValueError("suspicion screening needs the model attack scores")
    z = feature_space(x, space)
    queue: list[dict] = []
    records: list[dict] = []
    # draws that count towards the certificate (the suspicion screen does not)
    need = labels_per_test + (1 if screen == "suspicion" else 0)

    def close(cluster: dict, outcome: str) -> None:
        queue[:] = [c for c in queue if c is not cluster]
        records.append({"members": cluster["members"], "labels": list(cluster["labels"]), "outcome": outcome})

    def split(cluster: dict) -> list[np.ndarray]:
        rest = np.setdiff1d(cluster["members"], cluster["drawn"])
        if not split_mixed or len(rest) < 2 * min_cluster:
            return []
        if split_rule == "guided":
            drawn = np.asarray(cluster["drawn"], dtype=np.int64)
            labels = np.asarray(cluster["labels"])
            nearest = np.argmin(((z[rest][:, None, :] - z[drawn][None, :, :]) ** 2).sum(-1), axis=1)
            side = labels[nearest]
        else:
            side = _partition(z[rest], 2, int(rng.integers(2**31)), clusterer)
        return [rest[side == c] for c in np.unique(side)]

    if k_rule not in ("fixed", "adaptive"):
        raise ValueError(f"unknown k_rule {k_rule!r}")
    chosen_k = int(initial_clusters)
    if len(candidates) >= min_cluster:
        if k_rule == "adaptive":
            chosen_k = select_adaptive_k(
                z[candidates], oracle.remaining - reserve, labels_per_test=need,
                min_cluster=min_cluster, seed=int(rng.integers(2**31)),
                max_query_cost=max_query_cost)
        assignment = _partition(z[candidates], chosen_k, int(rng.integers(2**31)), clusterer)
        queue = [{"members": candidates[assignment == c], "drawn": [], "labels": []}
                 for c in np.unique(assignment)]
    # Exploration ranks feature-cluster size only. It never uses true subtype.
    exploration_order = []
    if reserve:
        for cluster in sorted(queue, key=lambda c: len(c["members"])):
            exploration_order.extend(rng.permutation(cluster["members"]).tolist())
    certified, tests = [], []
    stratum_turn = 0
    while queue and oracle.remaining > reserve:
        if max_certified and len(certified) >= max_certified:
            break  # volume-matched control: stop once max_certified clusters are raised
        confirming = [c for c in queue if c["labels"]]
        if confirming or scheduler == "largest":
            cluster = max(confirming or queue, key=lambda c: len(c["members"]))
        else:
            small = [c for c in queue if len(c["members"]) < 50]
            large = [c for c in queue if len(c["members"]) >= 50]
            pool = (small if stratum_turn % 2 == 0 else large) or queue
            cluster = max(pool, key=lambda c: len(c["members"]))
            stratum_turn += 1
        undrawn = np.setdiff1d(cluster["members"], cluster["drawn"])
        if len(cluster["members"]) < min_cluster or not len(undrawn):
            close(cluster, "small")
            continue
        if screen == "suspicion" and not cluster["labels"]:
            draw = int(undrawn[np.argmax(np.asarray(attack_score)[undrawn])])
        else:
            draw = int(rng.choice(undrawn))
        label = oracle.try_query(draw, reserve=reserve)
        if label is None:
            # Leave this test incomplete. Redrawing from affordable members
            # would make the certification sample depend on verification cost.
            close(cluster, "open")
            continue
        cluster["drawn"].append(draw)
        cluster["labels"].append(label)
        attacks, n = sum(cluster["labels"]), len(cluster["labels"])
        if acceptance == "majority" and attacks and n == need and 2 * attacks <= n:
            close(cluster, "mixed")  # no strict attack majority after all draws
            queue.extend({"members": part, "drawn": [], "labels": []} for part in split(cluster))
        elif acceptance == "majority" and attacks and n == need:
            close(cluster, "pass")
            tests.append({"size": int(len(cluster["members"])), "lower": clopper_pearson_lower(attacks, n, delta)})
            certified.append(cluster["members"])
        elif attacks == 0:
            close(cluster, "benign")
        elif acceptance == "majority":
            continue  # keep drawing until the vote is complete
        elif attacks < n:
            close(cluster, "mixed")
            queue.extend({"members": part, "drawn": [], "labels": []} for part in split(cluster))
        elif n == need:
            close(cluster, "pass")
            lower = clopper_pearson_lower(attacks, n, delta)
            tests.append({"size": int(len(cluster["members"])), "lower": lower})
            certified.append(cluster["members"])
    for cluster in list(queue):
        close(cluster, "open")
    exploration_spent, exploration_queries = 0, 0
    for draw in exploration_order:
        if exploration_spent >= reserve:
            break
        if draw in oracle._seen:
            continue
        before = oracle.spent
        answer = oracle.try_query(int(draw), reserve=max(0, oracle.remaining - (reserve - exploration_spent)))
        if answer is not None:
            exploration_queries += 1
            exploration_spent += oracle.spent - before
    queried = np.asarray(oracle.queried, dtype=np.int64)
    queried_attacks = queried[oracle.query(queried) == 1] if len(queried) else queried
    alarms = np.unique(np.concatenate([*certified, queried_attacks])) if certified or len(queried_attacks) else np.empty(0, np.int64)
    propagated = np.concatenate(certified) if certified else np.empty(0, np.int64)
    return Verification(queried, alarms.astype(np.int64), propagated.astype(np.int64),
                        np.ones(len(propagated), dtype=np.int64),
                        diagnostics={"tests": tests, "certified_clusters": len(certified),
                                     "propagated": int(sum(map(len, certified))),
                                     "initial_clusters_used": int(chosen_k),
                                     "exploration_spent": exploration_spent,
                                     "exploration_queries": exploration_queries,
                                     "scheduler": scheduler,
                                     "records": records},
                        groups=list(certified))


def representative_propagation(x: np.ndarray, candidates: np.ndarray, oracle: LabelOracle,
                               rng: np.random.Generator, *, clusters: int = 16) -> Verification:
    """One label per k-means cluster (member nearest the centroid); verdict spread unchecked."""
    if len(candidates) < 2 * clusters:
        return Verification(np.empty(0, np.int64), np.empty(0, np.int64))
    z = cluster_space(x[candidates])
    model = KMeans(n_clusters=clusters, n_init=3, random_state=int(rng.integers(2**31))).fit(z)
    alarms, pseudo_i, pseudo_y = [], [], []
    for c in range(clusters):
        inside = model.labels_ == c
        if not inside.any() or oracle.remaining < 1:
            continue
        rep = candidates[inside][np.argmin(((z[inside] - model.cluster_centers_[c]) ** 2).sum(1))]
        verdict = oracle.try_query(int(rep))
        if verdict is None:
            continue
        pseudo_i.append(candidates[inside]); pseudo_y.append(np.full(inside.sum(), verdict))
        if verdict:
            alarms.append(candidates[inside])
    queried = np.asarray(oracle.queried, dtype=np.int64)
    return Verification(queried, np.unique(np.concatenate(alarms)) if alarms else np.empty(0, np.int64),
                        np.concatenate(pseudo_i) if pseudo_i else np.empty(0, np.int64),
                        np.concatenate(pseudo_y) if pseudo_y else np.empty(0, np.int64),
                        groups=list(alarms))


def uniform_knn_propagation(x: np.ndarray, candidates: np.ndarray, oracle: LabelOracle,
                            rng: np.random.Generator, *, budget: int) -> Verification:
    """Uniform fast labels over the window; each candidate takes its nearest verified flow's label."""
    if oracle._costs is None:
        queried = rng.choice(len(x), size=min(budget, len(x), oracle.remaining), replace=False)
        labels = oracle.query(queried)
    else:
        pool = rng.permutation(len(x))
        picked = []
        for idx in pool:
            if oracle.remaining <= 0:
                break
            if oracle.try_query(int(idx)) is not None:
                picked.append(int(idx))
        queried = np.asarray(picked, dtype=np.int64)
        labels = oracle.query(queried) if len(queried) else np.empty(0, np.int64)
    if not len(candidates) or not len(labels) or not labels.any():
        return Verification(queried, queried[labels == 1] if len(labels) else queried)
    z = cluster_space(x)
    nearest = np.argmin(((z[candidates][:, None, :] - z[queried][None, :, :]) ** 2).sum(-1), axis=1)
    alarms = np.union1d(candidates[labels[nearest] == 1], queried[labels == 1])
    return Verification(queried, alarms.astype(np.int64))


def hierarchical_sampling(x: np.ndarray, candidates: np.ndarray, oracle: LabelOracle,
                          rng: np.random.Generator, *, budget: int, beta_admissible: float = 2.0,
                          max_points: int = 4096) -> Verification:
    """Dasgupta & Hsu (2008): sample from a pruning of a Ward tree and refine it.

    Each query draws a node of the current pruning with probability
    proportional to its size, then a uniform random point under it; the
    label counts every node on the path from the drawn node to the point.
    A node is replaced by its children when both children carry an
    admissible label and their weighted error bound is lower. Points take
    the label of their pruning node; only attack labels raise alarms.
    """
    if len(candidates) < 4:
        return Verification(np.empty(0, np.int64), np.empty(0, np.int64))
    points = candidates if len(candidates) <= max_points else rng.choice(candidates, max_points, replace=False)
    n = len(points)
    tree = linkage(cluster_space(x[points]), method="ward")
    children = {n + i: (int(a), int(b)) for i, (a, b, _, _) in enumerate(tree)}
    leaves: dict[int, np.ndarray] = {i: np.array([i]) for i in range(n)}
    for node in range(n, 2 * n - 1):
        a, b = children[node]
        leaves[node] = np.concatenate([leaves[a], leaves[b]])
    parent = {child: node for node, pair in children.items() for child in pair}
    root = 2 * n - 2
    counts = {node: np.zeros(2) for node in leaves}

    def bounds(node: int) -> tuple[np.ndarray, np.ndarray]:
        total = counts[node].sum()
        if total == 0:
            return np.zeros(2), np.ones(2)
        p = counts[node] / total
        width = np.sqrt(1.0 / total)  # DH08 uses p +- c/sqrt(n)
        return np.clip(p - width, 0, 1), np.clip(p + width, 0, 1)

    def admissible(node: int) -> int | None:
        lower, upper = bounds(node)
        for label in (0, 1):
            if lower[label] > beta_admissible * upper[1 - label] - 1:
                return label
        return None

    def error(node: int) -> float:
        label = admissible(node)
        return 1.0 if label is None else 1.0 - counts[node][label] / max(1.0, counts[node].sum())

    pruning = [root]
    sampled = 0
    while sampled < budget and oracle.remaining > 0:
        weights = np.array([len(leaves[v]) for v in pruning], dtype=float)
        node = pruning[rng.choice(len(pruning), p=weights / weights.sum())]
        point = int(rng.choice(leaves[node]))
        sampled += 1
        label = oracle.try_query(int(points[point]))
        if label is None:
            break  # keep the pruning based on the original sampling distribution
        walk = point
        while True:
            counts[walk][label] += 1
            if walk == node:
                break
            walk = parent[walk]
        changed = True
        while changed:
            changed = False
            for v in list(pruning):
                if v not in children:
                    continue
                a, b = children[v]
                if admissible(a) is None or admissible(b) is None:
                    continue
                split_error = (len(leaves[a]) * error(a) + len(leaves[b]) * error(b)) / len(leaves[v])
                if split_error < error(v):
                    pruning.remove(v); pruning.extend([a, b]); changed = True
    alarms = []
    for v in pruning:
        label = admissible(v)
        if label is None and counts[v].sum():
            label = int(np.argmax(counts[v]))
        if label == 1:
            alarms.append(points[leaves[v]])
    queried = np.asarray(oracle.queried, dtype=np.int64)
    queried_attacks = queried[oracle.query(queried) == 1] if len(queried) else queried
    pieces = [*alarms, queried_attacks]
    return Verification(queried, np.unique(np.concatenate(pieces)).astype(np.int64))
