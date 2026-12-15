from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class RecoveryDemo:
    """Distilled System 2 recovery correction pairing state context with target action delta."""

    context_key: str
    feature: tuple[float, ...]
    action_delta: tuple[float, ...]


class ResidualActionAdapter:
    """Lightweight fast-weight residual adapter distilling System 2 recoveries into System 1.

    Output follows ``a_t = a_base + beta * clip(W @ [feat, 1], max_delta_norm)``.
    For unseen contexts (zero distilled recoveries), ``beta = 0.0`` so the frozen VLA policy
    suffers zero degradation or catastrophic forgetting.
    """

    def __init__(
        self,
        *,
        action_dim: int = 7,
        l2_reg: float = 0.05,
        max_delta_norm: float = 0.15,
        ramp_samples: int = 3,
    ) -> None:
        self._action_dim = action_dim
        self._l2_reg = l2_reg
        self._max_delta_norm = max_delta_norm
        self._ramp_samples = max(1, ramp_samples)
        self._demos: dict[str, list[RecoveryDemo]] = {}
        self._weights: dict[str, npt.NDArray[np.float64]] = {}

    def demo_count(self, context_key: str | None = None) -> int:
        if context_key is not None:
            return len(self._demos.get(context_key.strip().lower(), []))
        return sum(len(v) for v in self._demos.values())

    def gate_beta(self, context_key: str) -> float:
        """Smoothly ramp residual gate beta from 0.0 (unseen) to 1.0 as recoveries accumulate."""
        count = self.demo_count(context_key)
        if count == 0:
            return 0.0
        return min(1.0, count / float(self._ramp_samples))

    def record_recovery(self, demo: RecoveryDemo) -> int:
        """Ingest one System 2 recovery demo and update fast ridge weights in milliseconds."""
        key = demo.context_key.strip().lower() or "default"
        if len(demo.action_delta) != self._action_dim:
            raise ValueError(
                f"Expected action_delta dim {self._action_dim}, got {len(demo.action_delta)}"
            )
        bucket = self._demos.setdefault(key, [])
        bucket.append(demo)
        self._refit_context(key)
        return len(bucket)

    def predict_delta(
        self,
        context_key: str,
        feature: Sequence[float],
    ) -> tuple[float, ...]:
        """Predict bounded residual delta; returns zeros for unseen contexts (beta = 0)."""
        key = context_key.strip().lower() or "default"
        beta = self.gate_beta(key)
        w_mat = self._weights.get(key)
        if beta <= 0.0 or w_mat is None:
            return (0.0,) * self._action_dim

        feat_dim = w_mat.shape[0] - 1
        x_aug = self._pad_and_augment(feature, feat_dim)
        raw_delta = x_aug @ w_mat  # shape: (action_dim,)

        # Bound spatial/rotational residual norm (exclude binary gripper slot at index -1)
        motion = raw_delta[:-1]
        norm = float(np.linalg.norm(motion))
        if norm > self._max_delta_norm and norm > 1e-9:
            raw_delta[:-1] = motion * (self._max_delta_norm / norm)

        gated = beta * raw_delta
        return tuple(round(float(v), 5) for v in gated)

    def apply_to_chunk(
        self,
        context_key: str,
        feature: Sequence[float],
        base_chunk: Sequence[Sequence[float]],
    ) -> tuple[tuple[float, ...], ...]:
        """Add bounded residual delta to every step of a frozen VLA action chunk."""
        delta = self.predict_delta(context_key, feature)
        if all(abs(d) < 1e-9 for d in delta):
            return tuple(tuple(float(x) for x in row) for row in base_chunk)
        corrected: list[tuple[float, ...]] = []
        for row in base_chunk:
            out_row = tuple(
                round(float(v) + (delta[i] if i < len(delta) else 0.0), 5)
                for i, v in enumerate(row)
            )
            corrected.append(out_row)
        return tuple(corrected)

    def _refit_context(self, key: str) -> None:
        bucket = self._demos[key]
        feat_dim = max(len(d.feature) for d in bucket)
        x_rows = [self._pad_and_augment(d.feature, feat_dim) for d in bucket]
        y_rows = [np.asarray(d.action_delta, dtype=np.float64) for d in bucket]
        x_mat = np.stack(x_rows, axis=0)
        y_mat = np.stack(y_rows, axis=0)

        reg = self._l2_reg * np.eye(feat_dim + 1, dtype=np.float64)
        self._weights[key] = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)

    @staticmethod
    def _pad_and_augment(feature: Sequence[float], feat_dim: int) -> npt.NDArray[np.float64]:
        vec = np.zeros(feat_dim + 1, dtype=np.float64)
        for idx in range(min(len(feature), feat_dim)):
            vec[idx] = float(feature[idx])
        vec[-1] = 1.0  # Bias term
        return vec
