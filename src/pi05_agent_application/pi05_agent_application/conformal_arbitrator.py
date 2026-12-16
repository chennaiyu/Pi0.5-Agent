from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np


class FailureAttribution(str, Enum):
    """Dominant failure source diagnosed when conformal risk bound is exceeded."""

    NONE = "NONE"
    PERCEPTION_SHIFT = "PERCEPTION_SHIFT"
    TRAJECTORY_INSTABILITY = "TRAJECTORY_INSTABILITY"
    TOPOLOGY_OR_3D_MISMATCH = "TOPOLOGY_OR_3D_MISMATCH"
    CONTACT_OR_PROPRIO_FAULT = "CONTACT_OR_PROPRIO_FAULT"


class RecoveryAction(str, Enum):
    """Minimal-intervention recovery action routed from failure attribution."""

    CONTINUE_SYSTEM1 = "CONTINUE_SYSTEM1"
    ACTIVE_VIEWPOINT_OR_VLM = "ACTIVE_VIEWPOINT_OR_VLM"
    BACKTRACK_AND_RESET_VLA = "BACKTRACK_AND_RESET_VLA"
    INVALIDATE_MEMORY_AND_REPLAN = "INVALIDATE_MEMORY_AND_REPLAN"
    COMPLIANT_RELEASE_AND_REGRASP = "COMPLIANT_RELEASE_AND_REGRASP"


@dataclass(frozen=True)
class NonconformitySignal:
    """Decomposable 4-modality telemetry sampled at each System 1 execution step."""

    visual_drift: float = 0.0
    action_variance: float = 0.0
    residual_3d: float = 0.0
    proprio_residual: float = 0.0


@dataclass(frozen=True)
class ExpectedPostState:
    """Predictive-coding 3D expectation for a skill before execution."""

    expected_pose: tuple[float, float, float] | None = None
    expected_present: bool = True
    expected_holding: bool = False
    position_scale_m: float = 0.25


def compute_3d_residual(
    expected: ExpectedPostState,
    *,
    observed_pose: tuple[float, float, float] | None,
    observed_present: bool,
    observed_holding: bool,
) -> float:
    """Compute dimensionless predictive-coding 3D residual between expected and observed state."""
    residual = 0.0
    if expected.expected_holding != observed_holding:
        residual += 1.5
    if expected.expected_present != observed_present:
        residual += 1.5
    if expected.expected_pose is not None and observed_pose is not None:
        dx = expected.expected_pose[0] - observed_pose[0]
        dy = expected.expected_pose[1] - observed_pose[1]
        dz = expected.expected_pose[2] - observed_pose[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        residual += dist / max(expected.position_scale_m, 1e-3)
    return round(residual, 4)


def compute_proprio_residual(
    commanded_delta: Sequence[float],
    observed_delta: Sequence[float],
    *,
    gripper_cmd: float | None = None,
    gripper_obs: float | None = None,
    pos_scale: float = 0.05,
    gripper_scale: float = 0.25,
) -> float:
    """Compute dimensionless proprioceptive/contact tracking residual (zero extra tactile hardware).

    Captures jammed drawers, collisions, and grasp slips by comparing commanded EE/joint deltas
    against actual encoder feedback plus optional gripper aperture mismatch.
    """
    n_dims = min(3, len(commanded_delta), len(observed_delta))
    sq_err = sum((float(commanded_delta[i]) - float(observed_delta[i])) ** 2 for i in range(n_dims))
    residual = math.sqrt(sq_err) / max(pos_scale, 1e-4)
    if gripper_cmd is not None and gripper_obs is not None:
        residual += abs(float(gripper_cmd) - float(gripper_obs)) / max(gripper_scale, 1e-4)
    return round(residual, 4)


@dataclass(frozen=True)
class ArbitrationDecision:
    """Arbitrator output deciding whether to let System 1 continue or interrupt for System 2."""

    should_interrupt: bool
    score: float
    threshold: float
    p_value: float
    martingale_wealth: float
    attribution: FailureAttribution
    recommended_recovery: RecoveryAction
    normalized_components: tuple[float, float, float, float]
    effective_alpha: float = 0.05


class DecisionCriticalScorer:
    """Lightweight (<1K params) decision-criticality-weighted 4-modality nonconformity scorer.

    Inspired by DiVeR (arXiv:2610.04933): learns strictly positive modality weights on normalized
    ``(visual_drift, action_variance, residual_3d, proprio_residual)``, upweighting contact and
    high-dispersion decision-critical states while preserving per-modality attribution.
    """

    def __init__(
        self,
        *,
        weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        criticality_gamma: float = 2.0,
        l2_reg: float = 1e-2,
    ) -> None:
        self._weights = weights
        self._gamma = criticality_gamma
        self._l2_reg = l2_reg
        self._is_fitted = False

    @property
    def weights(self) -> tuple[float, float, float, float]:
        return self._weights

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(
        self,
        nominal_normalized: Sequence[tuple[float, float, float, float]],
        failure_normalized: Sequence[tuple[float, float, float, float]],
        *,
        criticality_hints: Sequence[float] | None = None,
    ) -> tuple[float, float, float, float]:
        """Fit non-negative 4-modality weights via decision-criticality-weighted ridge regression."""
        if not nominal_normalized or not failure_normalized:
            raise ValueError("Both nominal and failure samples are required to fit scorer")

        xs_list = list(nominal_normalized) + list(failure_normalized)
        ys_list = [0.0] * len(nominal_normalized) + [1.0] * len(failure_normalized)

        x_mat = np.asarray(xs_list, dtype=np.float64)
        y_vec = np.asarray(ys_list, dtype=np.float64)

        # Upweight decision-critical states (high action dispersion or contact/proprioceptive load)
        if criticality_hints is not None and len(criticality_hints) == len(xs_list):
            crit = np.asarray(criticality_hints, dtype=np.float64)
        else:
            crit = np.clip(x_mat[:, 1] + 0.5 * x_mat[:, 3], 0.0, 5.0)
        sample_w = 1.0 + self._gamma * np.maximum(crit, 0.0)

        xw = x_mat * sample_w[:, None]
        lhs = xw.T @ x_mat + self._l2_reg * np.eye(4, dtype=np.float64)
        rhs = xw.T @ y_vec
        raw_w = np.linalg.solve(lhs, rhs)

        # Enforce strictly positive floor so all 4 modalities remain monitorable, mean weight = 1.0
        clipped = np.maximum(raw_w, 0.15)
        scaled = clipped * (4.0 / float(np.sum(clipped)))
        self._weights = (
            round(float(scaled[0]), 4),
            round(float(scaled[1]), 4),
            round(float(scaled[2]), 4),
            round(float(scaled[3]), 4),
        )
        self._is_fitted = True
        return self._weights

    def score_components(
        self, norm_comp: tuple[float, float, float, float]
    ) -> tuple[float, tuple[float, float, float, float]]:
        """Return total nonconformity score and weighted per-modality contributions."""
        wv, wa, wr, wp = self._weights
        cv = wv * norm_comp[0]
        ca = wa * norm_comp[1]
        cr = wr * norm_comp[2]
        cp = wp * norm_comp[3]
        return cv + ca + cr + cp, (round(cv, 4), round(ca, 4), round(cr, 4), round(cp, 4))


class ConformalArbitrator:
    """Distribution-free dual-system arbitrator supporting Split, E-Value Martingale, and ACI modes.

    - ``mode="split"``: triggers interrupt when ``S_t > q_hat_alpha``. With ``calibrate_episodes``,
      ``q_hat_alpha`` is calibrated on trajectory-level supremum scores ``max_t S_t``, preserving
      strict finite-sample coverage ``P(exists t: S_t > q_hat_alpha) <= alpha`` even under strong
      intra-episode Markov temporal correlation.
    - ``mode="martingale"``: Vovk-Shafer power calibrator ``e_t = kappa * p_t^(kappa - 1)``,
      accumulating ``M_t = M_{t-1} * e_t`` with Ville's inequality ``P(exists t: M_t >= 1/alpha) <= alpha``.
    - ``mode="aci"``: Adaptive Conformal Inference (Gibbs & Candes) dynamically updating
      ``alpha_{t+1} = clip(alpha_t + gamma * (alpha - err_t), alpha_min, alpha_max)`` to maintain
      long-run miscoverage control under non-stationary temporal distribution shift.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        mode: str = "martingale",
        aggregation: str = "sum",
        weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        scorer: DecisionCriticalScorer | None = None,
        kappa: float = 0.5,
        aci_gamma: float = 0.05,
        alpha_bounds: tuple[float, float] = (0.005, 0.50),
        min_consecutive: int = 1,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1)")
        if mode not in {"split", "martingale", "aci"}:
            raise ValueError("mode must be 'split', 'martingale', or 'aci'")
        if aggregation not in {"sum", "max_normalized", "bonferroni"}:
            raise ValueError("aggregation must be 'sum', 'max_normalized', or 'bonferroni'")
        if not 0.0 < kappa < 1.0:
            raise ValueError("kappa must lie strictly in (0, 1)")
        if aci_gamma <= 0.0:
            raise ValueError("aci_gamma must be positive")
        if min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1")

        self._alpha = alpha
        self._alpha_t = alpha
        self._aci_gamma = aci_gamma
        self._alpha_min, self._alpha_max = alpha_bounds
        self._mode = mode
        self._aggregation = aggregation
        self._min_consecutive = min_consecutive
        self._consecutive_hits = 0
        self._scorer = scorer or DecisionCriticalScorer(weights=weights)
        self._kappa = kappa

        self._centers: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._scales: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
        self._modality_envelopes: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
        self._cal_scores: tuple[float, ...] = ()
        self._quantile_threshold: float = 3.0
        self._wealth: float = 1.0
        self._episode_calibrated: bool = False
        self._group_arbitrators: dict[str, ConformalArbitrator] = {}

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def effective_alpha(self) -> float:
        return self._alpha_t if self._mode == "aci" else self._alpha

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def scorer(self) -> DecisionCriticalScorer:
        return self._scorer

    @property
    def quantile_threshold(self) -> float:
        return self._quantile_threshold

    @property
    def martingale_wealth(self) -> float:
        return self._wealth

    @property
    def is_calibrated(self) -> bool:
        return len(self._cal_scores) > 0

    @property
    def is_episode_calibrated(self) -> bool:
        return self._episode_calibrated

    @property
    def mondrian_groups(self) -> tuple[str, ...]:
        """Return calibrated Mondrian group identifiers (empty if pooled-only)."""
        return tuple(sorted(self._group_arbitrators.keys()))

    def reset_episode(self) -> None:
        """Reset online martingale wealth and persistence counter at the start of each trajectory."""
        self._wealth = 1.0
        self._consecutive_hits = 0
        for sub in self._group_arbitrators.values():
            sub.reset_episode()

    def reset_aci(self) -> None:
        """Reset Adaptive Conformal Inference level alpha_t back to nominal target alpha."""
        self._alpha_t = self._alpha
        for sub in self._group_arbitrators.values():
            sub.reset_aci()

    def calibrate(self, nominal_signals: Sequence[NonconformitySignal]) -> float:
        """Calibrate normalization scales and step-level conformal quantile on nominal rollouts."""
        if len(nominal_signals) < 5:
            raise ValueError("Need at least 5 nominal calibration signals")

        self._fit_normalization(nominal_signals)
        scores = sorted(self._score(sig)[0] for sig in nominal_signals)
        self._cal_scores = tuple(scores)
        self._quantile_threshold = self._quantile_for_alpha(self._alpha)
        self._episode_calibrated = False
        self.reset_episode()
        self.reset_aci()
        return self._quantile_threshold

    def calibrate_episodes(
        self,
        nominal_episodes: Sequence[Sequence[NonconformitySignal]],
        *,
        min_episodes: int = 5,
    ) -> float:
        """Calibrate on trajectory-level supremum scores (max_t S_t) to handle temporal correlation.

        Restores strict exchangeability across episodes even when states inside each episode
        are strongly Markov-correlated, guaranteeing P(exists t: S_t > q_hat) <= alpha.
        """
        non_empty = [ep for ep in nominal_episodes if len(ep) > 0]
        if len(non_empty) < min_episodes:
            raise ValueError(f"Need at least {min_episodes} non-empty nominal calibration episodes")

        flat = [sig for ep in non_empty for sig in ep]
        self._fit_normalization(flat)
        self._fit_modality_envelopes(non_empty)
        ep_max_scores = sorted(self._episode_sustained_score(ep) for ep in non_empty)
        self._cal_scores = tuple(ep_max_scores)
        self._quantile_threshold = (
            1.0 if self._aggregation == "bonferroni" else self._quantile_for_alpha(self._alpha)
        )
        self._episode_calibrated = True
        self._group_arbitrators.clear()
        self.reset_episode()
        self.reset_aci()
        return self._quantile_threshold

    def calibrate_mondrian_episodes(
        self,
        grouped_nominal_episodes: Mapping[str, Sequence[Sequence[NonconformitySignal]]],
        *,
        min_group_episodes: int = 3,
    ) -> dict[str, float]:
        """Mondrian (group-conditioned) trajectory-level conformal calibration.

        Calibrates an independent conformal quantile per task/contact stratum so heterogeneous
        high-contact tasks never inflate the threshold of low-contact tasks, while keeping a
        pooled global fallback for unseen or under-sampled groups:
            P(FA | G = g) <= alpha   for every calibrated stratum g.
        """
        pooled = [
            ep
            for eps in grouped_nominal_episodes.values()
            for ep in eps
            if len(ep) > 0
        ]
        if len(pooled) < 5:
            raise ValueError("Need at least 5 total non-empty episodes for Mondrian calibration")

        global_q = self.calibrate_episodes(pooled)
        thresholds: dict[str, float] = {"__global__": global_q}
        for group_id, eps in grouped_nominal_episodes.items():
            valid = [ep for ep in eps if len(ep) > 0]
            if len(valid) < min_group_episodes:
                continue
            sub = ConformalArbitrator(
                alpha=self._alpha,
                mode=self._mode,
                aggregation=self._aggregation,
                weights=self._scorer.weights,
                kappa=self._kappa,
                aci_gamma=self._aci_gamma,
                alpha_bounds=(self._alpha_min, self._alpha_max),
                min_consecutive=self._min_consecutive,
            )
            thresholds[group_id] = sub.calibrate_episodes(valid, min_episodes=min_group_episodes)
            self._group_arbitrators[group_id] = sub
        return thresholds

    def fit_scorer_and_calibrate(
        self,
        *,
        train_nominal: Sequence[NonconformitySignal],
        train_failures: Sequence[NonconformitySignal],
        calibration_nominal: Sequence[NonconformitySignal],
        criticality_hints: Sequence[float] | None = None,
    ) -> float:
        """Fit decision-critical scorer on train split, then calibrate strictly on held-out split."""
        if len(train_nominal) < 5 or len(calibration_nominal) < 5:
            raise ValueError("Need at least 5 samples in both train_nominal and calibration_nominal")

        self._fit_normalization(train_nominal)
        norm_nom = [self._normalize(s) for s in train_nominal]
        norm_fail = [self._normalize(s) for s in train_failures]
        self._scorer.fit(norm_nom, norm_fail, criticality_hints=criticality_hints)

        scores = sorted(self._score(sig)[0] for sig in calibration_nominal)
        self._cal_scores = tuple(scores)
        self._quantile_threshold = self._quantile_for_alpha(self._alpha)
        self._episode_calibrated = False
        self.reset_episode()
        self.reset_aci()
        return self._quantile_threshold

    def fit_scorer_and_calibrate_episodes(
        self,
        *,
        train_nominal_episodes: Sequence[Sequence[NonconformitySignal]],
        train_failures: Sequence[NonconformitySignal],
        calibration_nominal_episodes: Sequence[Sequence[NonconformitySignal]],
        criticality_hints: Sequence[float] | None = None,
    ) -> float:
        """Zero-leakage learned scorer fit + trajectory-level supremum conformal calibration."""
        train_flat = [sig for ep in train_nominal_episodes for sig in ep]
        cal_non_empty = [ep for ep in calibration_nominal_episodes if len(ep) > 0]
        if len(train_flat) < 5 or len(cal_non_empty) < 5:
            raise ValueError("Need at least 5 training signals and 5 held-out calibration episodes")

        self._fit_normalization(train_flat)
        norm_nom = [self._normalize(s) for s in train_flat]
        norm_fail = [self._normalize(s) for s in train_failures]
        self._scorer.fit(norm_nom, norm_fail, criticality_hints=criticality_hints)

        self._fit_modality_envelopes(cal_non_empty)
        ep_max_scores = sorted(self._episode_sustained_score(ep) for ep in cal_non_empty)
        self._cal_scores = tuple(ep_max_scores)
        self._quantile_threshold = (
            1.0 if self._aggregation == "bonferroni" else self._quantile_for_alpha(self._alpha)
        )
        self._episode_calibrated = True
        self.reset_episode()
        self.reset_aci()
        return self._quantile_threshold

    def observe_aci_feedback(self, *, miscovered: bool) -> float:
        """Apply one Adaptive Conformal Inference step: alpha_{t+1} = alpha_t + gamma*(alpha - err_t)."""
        err = 1.0 if miscovered else 0.0
        updated = self._alpha_t + self._aci_gamma * (self._alpha - err)
        self._alpha_t = max(self._alpha_min, min(self._alpha_max, updated))
        return round(self._alpha_t, 5)

    def step(
        self,
        signal: NonconformitySignal,
        *,
        auto_aci_update: bool = True,
        group: str | None = None,
    ) -> ArbitrationDecision:
        """Evaluate one live telemetry sample and decide whether System 2 (RUA) must intervene."""
        if group is not None and group in self._group_arbitrators:
            return self._group_arbitrators[group].step(
                signal, auto_aci_update=auto_aci_update
            )
        total_score, norm_comp = self._score(signal)
        p_val = self._conformal_p_value(total_score)

        e_val = self._kappa * (max(p_val, 1e-9) ** (self._kappa - 1.0))
        self._wealth = min(1e9, self._wealth * e_val)

        eff_alpha = self._alpha
        if self._mode == "split":
            threshold = self._quantile_threshold
            raw_triggered = total_score > threshold
        elif self._mode == "aci":
            eff_alpha = self._alpha_t
            threshold = self._quantile_for_alpha(eff_alpha)
            raw_triggered = total_score > threshold
            if auto_aci_update:
                self.observe_aci_feedback(miscovered=raw_triggered)
        else:
            threshold = 1.0 / self._alpha
            raw_triggered = self._wealth >= threshold

        if raw_triggered:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0
        triggered = self._consecutive_hits >= self._min_consecutive

        if not triggered:
            return ArbitrationDecision(
                should_interrupt=False,
                score=round(total_score, 4),
                threshold=round(threshold, 4),
                p_value=round(p_val, 4),
                martingale_wealth=round(self._wealth, 4),
                attribution=FailureAttribution.NONE,
                recommended_recovery=RecoveryAction.CONTINUE_SYSTEM1,
                normalized_components=norm_comp,
                effective_alpha=round(eff_alpha, 5),
            )

        attribution, recovery = self._attribute(norm_comp)
        return ArbitrationDecision(
            should_interrupt=True,
            score=round(total_score, 4),
            threshold=round(threshold, 4),
            p_value=round(p_val, 4),
            martingale_wealth=round(self._wealth, 4),
            attribution=attribution,
            recommended_recovery=recovery,
            normalized_components=norm_comp,
            effective_alpha=round(eff_alpha, 5),
        )

    def _fit_normalization(self, signals: Sequence[NonconformitySignal]) -> None:
        vis_vals = [s.visual_drift for s in signals]
        act_vals = [s.action_variance for s in signals]
        res_vals = [s.residual_3d for s in signals]
        prop_vals = [s.proprio_residual for s in signals]
        self._centers = (
            self._median(vis_vals),
            self._median(act_vals),
            self._median(res_vals),
            self._median(prop_vals),
        )
        scale_floor = 0.005 if self._aggregation == "bonferroni" else 1e-3
        self._scales = (
            self._robust_scale(vis_vals, self._centers[0], floor=scale_floor),
            self._robust_scale(act_vals, self._centers[1], floor=scale_floor),
            self._robust_scale(res_vals, self._centers[2], floor=scale_floor),
            self._robust_scale(prop_vals, self._centers[3], floor=scale_floor),
        )

    def _quantile_for_alpha(self, alpha: float) -> float:
        if not self._cal_scores:
            return self._quantile_threshold
        n = len(self._cal_scores)
        rank = math.ceil((n + 1) * (1.0 - alpha))
        idx = min(n - 1, max(0, rank - 1))
        return self._cal_scores[idx]

    def _normalize(self, signal: NonconformitySignal) -> tuple[float, float, float, float]:
        nv = max(0.0, (signal.visual_drift - self._centers[0]) / self._scales[0])
        na = max(0.0, (signal.action_variance - self._centers[1]) / self._scales[1])
        nr = max(0.0, (signal.residual_3d - self._centers[2]) / self._scales[2])
        np_res = max(0.0, (signal.proprio_residual - self._centers[3]) / self._scales[3])
        return (nv, na, nr, np_res)

    def _sustained_window_max(self, values: Sequence[float]) -> float:
        """Return max_t min(v[t-m+1..t]), the exact event statistic for m-step persistence."""
        if not values:
            return 0.0
        m = self._min_consecutive
        if m <= 1 or len(values) < m:
            return max(values)
        return max(min(values[i - m + 1 : i + 1]) for i in range(m - 1, len(values)))

    def _episode_sustained_score(self, episode: Sequence[NonconformitySignal]) -> float:
        """Compute exact finite-sample trajectory supremum aligned with min_consecutive."""
        step_scores = [self._score(sig)[0] for sig in episode]
        return self._sustained_window_max(step_scores)

    def _fit_modality_envelopes(
        self, nominal_episodes: Sequence[Sequence[NonconformitySignal]]
    ) -> None:
        """Compute per-modality nominal sustained-envelope or Bonferroni conformal quantiles."""
        if self._aggregation == "sum":
            self._modality_envelopes = (1.0, 1.0, 1.0, 1.0)
            return
        per_mod_max: list[list[float]] = [[], [], [], []]
        for ep in nominal_episodes:
            comp_list = [self._scorer.score_components(self._normalize(s))[1] for s in ep]
            for k in range(4):
                per_mod_max[k].append(self._sustained_window_max([c[k] for c in comp_list]))

        if self._aggregation == "bonferroni":
            n = len(nominal_episodes)
            k_active = max(1, sum(1 for vals in per_mod_max if max(vals, default=0.0) > 0.05))
            alpha_k = min(0.5, self._alpha / float(k_active))
            rank = math.ceil((n + 1) * (1.0 - alpha_k))
            idx = min(n - 1, max(0, rank - 1))
            envelopes = [max(sorted(per_mod_max[k])[idx], 1.0) for k in range(4)]
            self._modality_envelopes = (envelopes[0], envelopes[1], envelopes[2], envelopes[3])
            return

        envelopes = []
        for k in range(4):
            ordered = sorted(per_mod_max[k])
            idx = min(len(ordered) - 1, max(0, math.ceil(0.85 * len(ordered)) - 1))
            envelopes.append(max(ordered[idx], 0.5))
        self._modality_envelopes = (envelopes[0], envelopes[1], envelopes[2], envelopes[3])

    def _score(
        self, signal: NonconformitySignal
    ) -> tuple[float, tuple[float, float, float, float]]:
        norm = self._normalize(signal)
        total, weighted = self._scorer.score_components(norm)
        if self._aggregation in {"max_normalized", "bonferroni"}:
            scaled = (
                round(weighted[0] / self._modality_envelopes[0], 4),
                round(weighted[1] / self._modality_envelopes[1], 4),
                round(weighted[2] / self._modality_envelopes[2], 4),
                round(weighted[3] / self._modality_envelopes[3], 4),
            )
            return max(scaled), scaled
        return total, weighted

    def _conformal_p_value(self, score: float) -> float:
        if not self._cal_scores:
            return 1.0 if score <= self._quantile_threshold else 0.01
        n = len(self._cal_scores)
        count_ge = sum(1 for c in self._cal_scores if c >= score)
        return (1.0 + count_ge) / (n + 1.0)

    @staticmethod
    def _attribute(
        norm_comp: tuple[float, float, float, float],
    ) -> tuple[FailureAttribution, RecoveryAction]:
        nv, na, nr, np_res = norm_comp
        best = max(nv, na, nr, np_res)
        if np_res >= best:
            return (
                FailureAttribution.CONTACT_OR_PROPRIO_FAULT,
                RecoveryAction.COMPLIANT_RELEASE_AND_REGRASP,
            )
        if nr >= best:
            return (
                FailureAttribution.TOPOLOGY_OR_3D_MISMATCH,
                RecoveryAction.INVALIDATE_MEMORY_AND_REPLAN,
            )
        if na >= best:
            return (
                FailureAttribution.TRAJECTORY_INSTABILITY,
                RecoveryAction.BACKTRACK_AND_RESET_VLA,
            )
        return (
            FailureAttribution.PERCEPTION_SHIFT,
            RecoveryAction.ACTIVE_VIEWPOINT_OR_VLM,
        )

    @staticmethod
    def _median(values: Sequence[float]) -> float:
        ordered = sorted(values)
        mid = len(ordered) // 2
        if len(ordered) % 2 == 1:
            return ordered[mid]
        return 0.5 * (ordered[mid - 1] + ordered[mid])

    @staticmethod
    def _robust_scale(values: Sequence[float], center: float, *, floor: float = 1e-3) -> float:
        abs_dev = sorted(abs(v - center) for v in values)
        mad = abs_dev[len(abs_dev) // 2]
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
        std = math.sqrt(var)
        return max(1.4826 * mad, std, floor)
