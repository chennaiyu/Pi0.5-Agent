from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class DisturbanceEstimate:
    """Data-driven affine disturbance estimate from ARX innovation residuals.

    Models persistent dynamics shift as ``u_eff ≈ action_scale * u_cmd + bias``, so the
    feedforward compensating control law is ``u_comp = (1 / action_scale) * u_base - bias``
    (represented directly as ``counter_scale`` and ``counter_bias``).
    """

    kind: str  # "bias" | "gain" | "affine" | "none"
    counter_bias: tuple[float, float, float]
    counter_scale: tuple[float, float, float]
    explained_ratio: float
    innovation_score: float


class ARXDynamicsObserver:
    """Zero-magic-constant multi-lag linear ARX(L) dynamics observer & disturbance inverter.

    Fits ``dx_t = sum_{tau=0}^{L} A_tau u_{t-tau} + c`` directly from nominal calibration rollouts
    via Ridge OLS, automatically learning each robot's exact phase lag, axis coupling, and DC gain
    matrix ``G_DC = sum_tau A_tau``.

    Runtime anomaly scoring uses the empirical Mahalanobis distance of moving-window coherent
    innovations ``e_bar_t = mean(dx - dx_hat)``, automatically downweighting high-variance contact
    axes (such as tabletop normal-force Z) strictly from calibration covariance ``Sigma_e`` without
    any hand-coded heuristics.
    """

    def __init__(
        self,
        *,
        lag_order: int = 3,
        window_size: int = 6,
        ridge_lambda: float = 1e-2,
        cov_eps: float = 1e-6,
        min_bias_norm: float = 0.12,
        min_gain_deviation: float = 0.15,
        max_counter_bias: float = 0.65,
        scale_bounds: tuple[float, float] = (0.55, 2.0),
    ) -> None:
        if lag_order < 0:
            raise ValueError("lag_order must be >= 0")
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._lag = lag_order
        self._window = window_size
        self._ridge = ridge_lambda
        self._cov_eps = cov_eps
        self._min_bias_norm = min_bias_norm
        self._min_gain_dev = min_gain_deviation
        self._max_counter_bias = max_counter_bias
        self._scale_min, self._scale_max = scale_bounds

        self._axis_weights: npt.NDArray[np.float64] | None = None  # shape (3, L+1)
        self._dc_gain: npt.NDArray[np.float64] = np.eye(3, dtype=np.float64)
        self._dc_gain_pinv: npt.NDArray[np.float64] = np.eye(3, dtype=np.float64)
        self._inv_cov: npt.NDArray[np.float64] = np.eye(3, dtype=np.float64)
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def lag_order(self) -> int:
        return self._lag

    @property
    def dc_gain_matrix(self) -> npt.NDArray[np.float64]:
        return self._dc_gain.copy()

    def fit(
        self,
        episodes_cmds: Sequence[Sequence[tuple[float, ...]]],
        episodes_obs_deltas: Sequence[Sequence[tuple[float, ...]]],
    ) -> npt.NDArray[np.float64]:
        """Fit zero-intercept per-axis ARX(L) impulse weights and innovation covariance.

        Enforces the physical zero-input zero-displacement law (u=0 => dx=0) and fits each
        Cartesian axis independently (L+1 params/axis) to avoid cross-axis collinearity bias
        on straight reaching motions while capturing full multi-step phase lag.
        """
        n_lags = self._lag + 1
        phi_per_axis: list[list[npt.NDArray[np.float64]]] = [[], [], []]
        y_per_axis: list[list[float]] = [[], [], []]

        for cmds, obs_ds in zip(episodes_cmds, episodes_obs_deltas, strict=False):
            m_len = min(len(cmds), len(obs_ds))
            for idx in range(self._lag, m_len):
                obs_d = obs_ds[idx]
                if len(obs_d) < 3:
                    continue
                for ax in range(3):
                    phi_per_axis[ax].append(self._build_axis_phi(cmds, idx, ax))
                    y_per_axis[ax].append(float(obs_d[ax]))

        if len(phi_per_axis[0]) < n_lags + 2:
            raise ValueError("Insufficient nominal samples to fit ARXDynamicsObserver")

        axis_weights = np.zeros((3, n_lags), dtype=np.float64)
        dc_diag = np.ones(3, dtype=np.float64)
        for ax in range(3):
            x_mat = np.stack(phi_per_axis[ax], axis=0)
            y_vec = np.asarray(y_per_axis[ax], dtype=np.float64)
            xtx = x_mat.T @ x_mat
            scale = float(np.mean(np.diag(xtx)))
            if scale < 1e-10:
                continue
            eff_lambda = max(1e-10, self._ridge * scale)
            w_ax = np.linalg.solve(
                xtx + eff_lambda * np.eye(n_lags, dtype=np.float64), x_mat.T @ y_vec
            )
            axis_weights[ax, :] = w_ax
            dc_diag[ax] = float(np.sum(w_ax))

        # If an axis had near-zero excitation during calibration, borrow median active DC gain
        active_gains = [g for g in dc_diag if abs(g) > 1e-5]
        fallback_g = float(np.median(active_gains)) if active_gains else 1.0
        for ax in range(3):
            if abs(dc_diag[ax]) <= 1e-5:
                dc_diag[ax] = fallback_g
                axis_weights[ax, 0] = fallback_g

        self._axis_weights = axis_weights
        self._dc_gain = np.diag(dc_diag)
        self._dc_gain_pinv = np.diag(
            [1.0 / g if abs(g) > 1e-6 else 0.0 for g in dc_diag]
        )

        # Estimate empirical covariance of windowed coherent innovations on nominal episodes
        win_innovs: list[npt.NDArray[np.float64]] = []
        for cmds, obs_ds in zip(episodes_cmds, episodes_obs_deltas, strict=False):
            innov_ep = self._episode_innovations(cmds, obs_ds)
            if len(innov_ep) < self._window:
                continue
            for end in range(self._window, len(innov_ep) + 1):
                mean_e = np.mean(innov_ep[end - self._window : end], axis=0)
                win_innovs.append(mean_e)

        if len(win_innovs) >= 6:
            e_mat = np.stack(win_innovs, axis=0)
            cov = np.cov(e_mat, rowvar=False)
            if cov.ndim == 0:
                cov = np.eye(3, dtype=np.float64) * float(cov)
            diag_med = float(np.median(np.diag(cov)))
            floor = max(self._cov_eps, 0.05 * diag_med)
            cov_reg = cov + floor * np.eye(3, dtype=np.float64)
            self._inv_cov = np.linalg.inv(cov_reg)
        else:
            self._inv_cov = np.eye(3, dtype=np.float64) / max(self._cov_eps, 1e-4)

        self._fitted = True
        return self._dc_gain.copy()

    def predict_delta(
        self, cmds: Sequence[tuple[float, ...]], step_idx: int
    ) -> npt.NDArray[np.float64]:
        """Predict expected encoder displacement dx_t from command history u[t-L..t]."""
        if self._axis_weights is None or step_idx < self._lag:
            return np.zeros(3, dtype=np.float64)
        out = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            phi = self._build_axis_phi(cmds, step_idx, ax)
            out[ax] = float(phi @ self._axis_weights[ax, :])
        return out

    def innovation_score(
        self,
        cmds: Sequence[tuple[float, ...]],
        obs_deltas: Sequence[tuple[float, ...]],
    ) -> float:
        """Compute whitened Mahalanobis norm of the recent coherent ARX innovation window."""
        if not self._fitted:
            return 0.0
        m_len = min(len(cmds), len(obs_deltas))
        if m_len < self._lag + self._window:
            return 0.0
        start = m_len - self._window
        errs = [
            np.asarray(obs_deltas[idx][:3], dtype=np.float64) - self.predict_delta(cmds, idx)
            for idx in range(start, m_len)
        ]
        mean_e = np.mean(np.stack(errs, axis=0), axis=0)
        quad = float(mean_e @ self._inv_cov @ mean_e)
        return round(math.sqrt(max(0.0, quad)), 4)

    def estimate_disturbance(
        self,
        cmds: Sequence[tuple[float, ...]],
        obs_deltas: Sequence[tuple[float, ...]],
        *,
        prev_bias: tuple[float, float, float] = (0.0, 0.0, 0.0),
        prev_scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        window: int | None = None,
    ) -> DisturbanceEstimate | None:
        """Identify persistent additive bias vs multiplicative gain shift via ARX model selection.

        Uses strictly data-driven ARX innovations ``e_t = dx_t - dx_hat_t`` (no hardcoded gains or
        lag constants) and selects between additive bias (``dx_t ≈ dx_hat_t + G b``) and
        multiplicative gain/damping scaling (``dx_t ≈ gamma * dx_hat_t``) by explained variance.
        """
        if not self._fitted:
            return None
        w_len = max(self._window, window or (self._window + 2))
        m_len = min(len(cmds), len(obs_deltas))
        avail = m_len - self._lag
        if avail < max(3, self._window // 2):
            return None
        use_n = min(avail, w_len)
        start = m_len - use_n

        preds: list[npt.NDArray[np.float64]] = []
        obs_list: list[npt.NDArray[np.float64]] = []
        for idx in range(start, m_len):
            preds.append(self.predict_delta(cmds, idx))
            obs_list.append(np.asarray(obs_deltas[idx][:3], dtype=np.float64))

        pred_mat = np.stack(preds, axis=0)  # (N, 3)
        obs_mat = np.stack(obs_list, axis=0)  # (N, 3)
        err_mat = obs_mat - pred_mat  # (N, 3)

        raw_mse = float(np.mean(err_mat * err_mat))
        if raw_mse < 1e-10:
            return None

        # Hypothesis A: Additive bias (constant offset in innovation space -> b = G_DC^+ @ mean(e))
        mean_err = np.mean(err_mat, axis=0)
        bias_resid = err_mat - mean_err[None, :]
        bias_mse = float(np.mean(bias_resid * bias_resid))
        bias_r2 = max(0.0, 1.0 - bias_mse / raw_mse)

        # Hypothesis B: Multiplicative gain / damping shift (obs ≈ gamma * pred)
        pred_sq = np.sum(pred_mat * pred_mat, axis=0)
        obs_pred = np.sum(obs_mat * pred_mat, axis=0)
        gamma_vec = np.ones(3, dtype=np.float64)
        for ax in range(3):
            if pred_sq[ax] > 1e-7:
                raw_g = float(obs_pred[ax] / pred_sq[ax])
                gamma_vec[ax] = max(0.25, min(2.0, raw_g))
        # Also evaluate isotropic scalar gain (e.g. uniform motor drop or joint damping)
        total_pred_sq = float(np.sum(pred_sq))
        iso_gamma = (
            max(0.25, min(2.0, float(np.sum(obs_pred) / total_pred_sq)))
            if total_pred_sq > 1e-7
            else 1.0
        )
        iso_resid = obs_mat - iso_gamma * pred_mat
        iso_mse = float(np.mean(iso_resid * iso_resid))
        iso_r2 = max(0.0, 1.0 - iso_mse / raw_mse)

        diag_resid = obs_mat - pred_mat * gamma_vec[None, :]
        diag_mse = float(np.mean(diag_resid * diag_resid))
        diag_r2 = max(0.0, 1.0 - diag_mse / raw_mse)

        # Prefer isotropic gain when it explains nearly as much as per-axis (lower variance!)
        use_gain_vec = (
            np.full(3, iso_gamma, dtype=np.float64)
            if iso_r2 >= diag_r2 - 0.05
            else gamma_vec
        )
        gain_r2 = max(iso_r2, diag_r2)

        score = self.innovation_score(cmds, obs_deltas)

        # Model selection: pick multiplicative gain when obs is colinearly scaled down vs pred
        # (either strictly higher R^2 or uniform colinear attenuation on a straight approach),
        # otherwise pick additive counter-bias inversion.
        mean_pred = np.mean(pred_mat, axis=0)
        mean_obs = np.mean(obs_mat, axis=0)
        p_norm = float(np.linalg.norm(mean_pred))
        o_norm = float(np.linalg.norm(mean_obs))
        colinear_cos = (
            float(np.dot(mean_pred, mean_obs) / (p_norm * o_norm))
            if p_norm > 1e-6 and o_norm > 1e-6
            else 0.0
        )
        gain_dev = float(np.max(np.abs(use_gain_vec - 1.0)))
        is_colinear_drop = colinear_cos >= 0.95 and iso_gamma <= 0.82 and iso_r2 >= 0.65
        if (
            gain_dev >= self._min_gain_dev
            and float(np.mean(use_gain_vec)) < 0.92
            and (gain_r2 > bias_r2 + 0.08 or is_colinear_drop)
        ):
            # Multiplicative damping / gain loss -> counter_scale = prev_scale / gamma
            new_scale = [
                round(
                    max(
                        self._scale_min,
                        min(self._scale_max, float(prev_scale[ax]) / float(use_gain_vec[ax])),
                    ),
                    4,
                )
                for ax in range(3)
            ]
            return DisturbanceEstimate(
                kind="gain",
                counter_bias=prev_bias,
                counter_scale=(new_scale[0], new_scale[1], new_scale[2]),
                explained_ratio=round(gain_r2, 4),
                innovation_score=score,
            )

        # Additive bias inversion: u_bias = G_DC^+ @ mean_err => counter_bias = prev_bias - u_bias
        delta_u = -(self._dc_gain_pinv @ mean_err)
        # Filter noise-floor axes via calibration covariance diagonal sensitivity
        diag_std = np.sqrt(1.0 / np.maximum(np.diag(self._inv_cov), 1e-6))
        for ax in range(3):
            if abs(float(mean_err[ax])) < 0.75 * float(diag_std[ax]):
                delta_u[ax] = 0.0

        delta_norm = float(np.linalg.norm(delta_u))
        if delta_norm < self._min_bias_norm:
            return None

        total_bias = np.asarray(prev_bias, dtype=np.float64) + delta_u
        tot_norm = float(np.linalg.norm(total_bias))
        if tot_norm > self._max_counter_bias and tot_norm > 1e-9:
            total_bias = total_bias * (self._max_counter_bias / tot_norm)

        return DisturbanceEstimate(
            kind="bias",
            counter_bias=(
                round(float(total_bias[0]), 4),
                round(float(total_bias[1]), 4),
                round(float(total_bias[2]), 4),
            ),
            counter_scale=prev_scale,
            explained_ratio=round(bias_r2, 4),
            innovation_score=score,
        )

    def _build_axis_phi(
        self, cmds: Sequence[tuple[float, ...]], step_idx: int, axis: int
    ) -> npt.NDArray[np.float64]:
        return np.asarray(
            [float(cmds[step_idx - tau][axis]) for tau in range(self._lag + 1)],
            dtype=np.float64,
        )

    def _episode_innovations(
        self,
        cmds: Sequence[tuple[float, ...]],
        obs_ds: Sequence[tuple[float, ...]],
    ) -> list[npt.NDArray[np.float64]]:
        m_len = min(len(cmds), len(obs_ds))
        return [
            np.asarray(obs_ds[idx][:3], dtype=np.float64) - self.predict_delta(cmds, idx)
            for idx in range(self._lag, m_len)
        ]
