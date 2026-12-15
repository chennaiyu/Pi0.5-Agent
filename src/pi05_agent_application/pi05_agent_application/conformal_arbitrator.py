from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np


class FailureAttribution(str, Enum):
    """Dominant failure source diagnosed when conformal risk bound is exceeded."""

    NONE = "NONE"
    PERCEPTION_SHIFT = "PERCEPTION_SHIFT"
    TRAJECTORY_INSTABILITY = "TRAJECTORY_INSTABILITY"
    TOPOLOGY_OR_3D_MISMATCH = "TOPOLOGY_OR_3D_MISMATCH"


class RecoveryAction(str, Enum):
    """Minimal-intervention recovery action routed from failure attribution."""

    CONTINUE_SYSTEM1 = "CONTINUE_SYSTEM1"
    ACTIVE_VIEWPOINT_OR_VLM = "ACTIVE_VIEWPOINT_OR_VLM"
    BACKTRACK_AND_RESET_VLA = "BACKTRACK_AND_RESET_VLA"
    INVALIDATE_MEMORY_AND_REPLAN = "INVALIDATE_MEMORY_AND_REPLAN"


@dataclass(frozen=True)
class NonconformitySignal:
    """Decomposable multimodal telemetry sampled at each System 1 execution step."""

    visual_drift: float = 0.0
    action_variance: float = 0.0
    residual_3d: float = 0.0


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
    normalized_components: tuple[float, float, float]


class DecisionCriticalScorer:
    """Lightweight (<1K params) decision-criticality-weighted nonconformity scorer (DiVeR-inspired).

    Learns non-negative modality weights on normalized (visual_drift, action_variance, residual_3d)
    plus an interaction term, upweighting contact/high-dispersion decision-critical states while
    preserving per-modality attribution for downstream recovery routing.
    """

    def __init__(
        self,
        *,
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        criticality_gamma: float = 2.0,
        l2_reg: float = 1e-2,
    ) -> None:
        self._weights = weights
        self._gamma = criticality_gamma
        self._l2_reg = l2_reg
        self._is_fitted = False

    @property
    def weights(self) -> tuple[float, float, float]:
        return self._weights

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def fit(
        self,
        nominal_normalized: Sequence[tuple[float, float, float]],
        failure_normalized: Sequence[tuple[float, float, float]],
        *,
        criticality_hints: Sequence[float] | None = None,
    ) -> tuple[float, float, float]:
        """Fit non-negative modality weights via decision-criticality-weighted ridge regression."""
        if not nominal_normalized or not failure_normalized:
            raise ValueError("Both nominal and failure samples are required to fit scorer")

        xs_list = list(nominal_normalized) + list(failure_normalized)
        ys_list = [0.0] * len(nominal_normalized) + [1.0] * len(failure_normalized)

        x_mat = np.asarray(xs_list, dtype=np.float64)
        y_vec = np.asarray(ys_list, dtype=np.float64)

        # Upweight decision-critical states (high action dispersion or explicit contact criticality)
        if criticality_hints is not None and len(criticality_hints) == len(xs_list):
            crit = np.asarray(criticality_hints, dtype=np.float64)
        else:
            crit = np.clip(x_mat[:, 1], 0.0, 5.0)
        sample_w = 1.0 + self._gamma * np.maximum(crit, 0.0)

        xw = x_mat * sample_w[:, None]
        lhs = xw.T @ x_mat + self._l2_reg * np.eye(3, dtype=np.float64)
        rhs = xw.T @ y_vec
        raw_w = np.linalg.solve(lhs, rhs)

        # Enforce strictly positive floor so every modality remains monitorable, normalized to mean=1
        clipped = np.maximum(raw_w, 0.15)
        scaled = clipped * (3.0 / float(np.sum(clipped)))
        self._weights = (
            round(float(scaled[0]), 4),
            round(float(scaled[1]), 4),
            round(float(scaled[2]), 4),
        )
        self._is_fitted = True
        return self._weights

    def score_components(
        self, norm_comp: tuple[float, float, float]
    ) -> tuple[float, tuple[float, float, float]]:
        """Return total nonconformity score and weighted per-modality contributions."""
        wv, wa, wr = self._weights
        cv = wv * norm_comp[0]
        ca = wa * norm_comp[1]
        cr = wr * norm_comp[2]
        return cv + ca + cr, (round(cv, 4), round(ca, 4), round(cr, 4))


class ConformalArbitrator:
    """Distribution-free dual-system arbitrator via Split Conformal or E-Value Power Martingale.

    - In ``mode="split"``: triggers interrupt when ``S_t > q_hat_alpha``, satisfying
      ``P(S_test <= q_hat_alpha) >= 1 - alpha`` under exchangeability.
    - In ``mode="martingale"``: maps smoothed conformal p-values through a Vovk-Shafer power
      calibrator ``e_t = kappa * p_t^(kappa - 1)`` (with ``E[e_t] <= 1``) and accumulates
      ``M_t = M_{t-1} * e_t``. By Ville's inequality, ``P(exists t >= 1: M_t >= 1/alpha) <= alpha``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        mode: str = "martingale",
        weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
        scorer: DecisionCriticalScorer | None = None,
        kappa: float = 0.5,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1)")
        if mode not in {"split", "martingale"}:
            raise ValueError("mode must be 'split' or 'martingale'")
        if not 0.0 < kappa < 1.0:
            raise ValueError("kappa must lie strictly in (0, 1)")

        self._alpha = alpha
        self._mode = mode
        self._scorer = scorer or DecisionCriticalScorer(weights=weights)
        self._kappa = kappa

        # Learned calibration statistics (initialized to safe defaults until calibrate() is called)
        self._centers: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._cal_scores: tuple[float, ...] = ()
        self._quantile_threshold: float = 3.0
        self._wealth: float = 1.0

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def quantile_threshold(self) -> float:
        return self._quantile_threshold

    @property
    def martingale_wealth(self) -> float:
        return self._wealth

    @property
    def is_calibrated(self) -> bool:
        return len(self._cal_scores) > 0

    def reset_episode(self) -> None:
        """Reset online martingale wealth to 1.0 at the start of each trajectory."""
        self._wealth = 1.0

    def calibrate(self, nominal_signals: Sequence[NonconformitySignal]) -> float:
        """Calibrate normalization scales and finite-sample conformal quantile on nominal rollouts."""
        if len(nominal_signals) < 5:
            raise ValueError("Need at least 5 nominal calibration signals")

        vis_vals = [s.visual_drift for s in nominal_signals]
        act_vals = [s.action_variance for s in nominal_signals]
        res_vals = [s.residual_3d for s in nominal_signals]

        self._centers = (
            self._median(vis_vals),
            self._median(act_vals),
            self._median(res_vals),
        )
        self._scales = (
            self._robust_scale(vis_vals, self._centers[0]),
            self._robust_scale(act_vals, self._centers[1]),
            self._robust_scale(res_vals, self._centers[2]),
        )

        scores = sorted(self._score(sig)[0] for sig in nominal_signals)
        self._cal_scores = tuple(scores)

        n = len(scores)
        rank = math.ceil((n + 1) * (1.0 - self._alpha))
        idx = min(n - 1, max(0, rank - 1))
        self._quantile_threshold = scores[idx]
        self.reset_episode()
        return self._quantile_threshold

    def step(self, signal: NonconformitySignal) -> ArbitrationDecision:
        """Evaluate one live telemetry sample and decide whether System 2 (RUA) must intervene."""
        total_score, norm_comp = self._score(signal)
        p_val = self._conformal_p_value(total_score)

        # Vovk-Shafer power betting factor e_t = kappa * p_t^(kappa - 1)
        e_val = self._kappa * (max(p_val, 1e-9) ** (self._kappa - 1.0))
        self._wealth = min(1e9, self._wealth * e_val)

        if self._mode == "split":
            threshold = self._quantile_threshold
            triggered = total_score > threshold
        else:
            threshold = 1.0 / self._alpha
            triggered = self._wealth >= threshold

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
        )

    @property
    def scorer(self) -> DecisionCriticalScorer:
        return self._scorer

    def fit_scorer_and_calibrate(
        self,
        *,
        train_nominal: Sequence[NonconformitySignal],
        train_failures: Sequence[NonconformitySignal],
        calibration_nominal: Sequence[NonconformitySignal],
        criticality_hints: Sequence[float] | None = None,
    ) -> float:
        """Fit decision-critical scorer on train split, then calibrate strictly on held-out nominal split."""
        if len(train_nominal) < 5 or len(calibration_nominal) < 5:
            raise ValueError("Need at least 5 samples in both train_nominal and calibration_nominal")

        # Estimate normalization stats from train_nominal only (zero calibration leakage!)
        vis_vals = [s.visual_drift for s in train_nominal]
        act_vals = [s.action_variance for s in train_nominal]
        res_vals = [s.residual_3d for s in train_nominal]
        self._centers = (
            self._median(vis_vals),
            self._median(act_vals),
            self._median(res_vals),
        )
        self._scales = (
            self._robust_scale(vis_vals, self._centers[0]),
            self._robust_scale(act_vals, self._centers[1]),
            self._robust_scale(res_vals, self._centers[2]),
        )

        norm_nom = [self._normalize(s) for s in train_nominal]
        norm_fail = [self._normalize(s) for s in train_failures]
        self._scorer.fit(norm_nom, norm_fail, criticality_hints=criticality_hints)

        # Calibrate conformal quantile on strictly held-out nominal split to preserve finite-sample guarantee!
        scores = sorted(self._score(sig)[0] for sig in calibration_nominal)
        self._cal_scores = tuple(scores)
        n = len(scores)
        rank = math.ceil((n + 1) * (1.0 - self._alpha))
        idx = min(n - 1, max(0, rank - 1))
        self._quantile_threshold = scores[idx]
        self.reset_episode()
        return self._quantile_threshold

    def _normalize(self, signal: NonconformitySignal) -> tuple[float, float, float]:
        nv = max(0.0, (signal.visual_drift - self._centers[0]) / self._scales[0])
        na = max(0.0, (signal.action_variance - self._centers[1]) / self._scales[1])
        nr = max(0.0, (signal.residual_3d - self._centers[2]) / self._scales[2])
        return (nv, na, nr)

    def _score(
        self, signal: NonconformitySignal
    ) -> tuple[float, tuple[float, float, float]]:
        norm = self._normalize(signal)
        return self._scorer.score_components(norm)

    def _conformal_p_value(self, score: float) -> float:
        if not self._cal_scores:
            return 1.0 if score <= self._quantile_threshold else 0.01
        n = len(self._cal_scores)
        count_ge = sum(1 for c in self._cal_scores if c >= score)
        return (1.0 + count_ge) / (n + 1.0)

    @staticmethod
    def _attribute(
        norm_comp: tuple[float, float, float],
    ) -> tuple[FailureAttribution, RecoveryAction]:
        nv, na, nr = norm_comp
        if nr >= nv and nr >= na:
            return (
                FailureAttribution.TOPOLOGY_OR_3D_MISMATCH,
                RecoveryAction.INVALIDATE_MEMORY_AND_REPLAN,
            )
        if na >= nv:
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
    def _robust_scale(values: Sequence[float], center: float) -> float:
        abs_dev = sorted(abs(v - center) for v in values)
        mad = abs_dev[len(abs_dev) // 2]
        # Fallback to std if MAD is zero (e.g. near-constant calibration signal)
        if mad > 1e-6:
            return 1.4826 * mad
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
        std = math.sqrt(var)
        return max(std, 0.05)
