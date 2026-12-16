from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


class STACConsistencyDetector:
    """Statistical Temporal Action Consistency (STAC) runtime failure detector baseline.

    Measures temporal discrepancy between overlapping action chunks predicted at consecutive
    replanning steps (following Sentinel / STAC), calibrated with split-conformal trajectory
    supremum quantiles on nominal rollouts for an apples-to-apples comparison against
    Mondrian ARX conformal arbitration.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        motion_dims: int = 6,
        min_consecutive: int = 1,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly in (0, 1)")
        if motion_dims < 1:
            raise ValueError("motion_dims must be >= 1")
        if min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1")

        self._alpha = alpha
        self._motion_dims = motion_dims
        self._min_consecutive = min_consecutive
        self._cal_scores: tuple[float, ...] = ()
        self._threshold: float = 0.50

        self._prev_step: int | None = None
        self._prev_chunk: np.ndarray | None = None
        self._last_score: float = 0.0
        self._consecutive_hits: int = 0

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def is_calibrated(self) -> bool:
        return len(self._cal_scores) > 0

    def reset_episode(self) -> None:
        """Reset online chunk memory and persistence counter at episode start."""
        self._prev_step = None
        self._prev_chunk = None
        self._last_score = 0.0
        self._consecutive_hits = 0

    def observe_chunk(
        self,
        step_index: int,
        action_chunk: Sequence[Sequence[float]],
    ) -> float:
        """Compute temporal action consistency discrepancy against the previous predicted chunk.

        If ``step_index`` matches the previous chunk's timestamp (same chunk still executing),
        returns the last computed STAC score without overwriting chunk history.
        """
        if not action_chunk:
            return self._last_score
        arr = np.asarray(action_chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            return self._last_score

        if self._prev_chunk is None or self._prev_step is None:
            self._prev_step = step_index
            self._prev_chunk = arr
            self._last_score = 0.0
            return 0.0

        delta = step_index - self._prev_step
        if delta <= 0:
            return self._last_score

        d = min(self._motion_dims, arr.shape[1], self._prev_chunk.shape[1])
        overlap = min(self._prev_chunk.shape[0] - delta, arr.shape[0])
        if overlap > 0:
            prev_seg = self._prev_chunk[delta : delta + overlap, :d]
            curr_seg = arr[:overlap, :d]
            dists = np.linalg.norm(prev_seg - curr_seg, axis=1)
            score = float(np.mean(dists))
        else:
            # Non-overlapping consecutive chunks: compare boundary continuity
            score = float(np.linalg.norm(self._prev_chunk[-1, :d] - arr[0, :d]))

        self._prev_step = step_index
        self._prev_chunk = arr
        self._last_score = round(score, 6)
        return self._last_score

    def calibrate_episodes(
        self,
        nominal_episode_scores: Sequence[Sequence[float]],
        *,
        min_episodes: int = 3,
    ) -> float:
        """Calibrate trajectory-level split conformal STAC threshold on nominal rollouts."""
        non_empty = [ep for ep in nominal_episode_scores if len(ep) > 0]
        if len(non_empty) < min_episodes:
            raise ValueError(f"Need at least {min_episodes} nominal episodes to calibrate STAC")

        ep_max = sorted(self._sustained_window_max(ep) for ep in non_empty)
        self._cal_scores = tuple(ep_max)
        n = len(ep_max)
        rank = math.ceil((n + 1) * (1.0 - self._alpha))
        idx = min(n - 1, max(0, rank - 1))
        self._threshold = round(max(ep_max[idx], 1e-4), 6)
        self.reset_episode()
        return self._threshold

    def step_check(self, stac_score: float) -> bool:
        """Update persistence counter and return True if STAC triggers an alarm."""
        if stac_score > self._threshold:
            self._consecutive_hits += 1
        else:
            self._consecutive_hits = 0
        return self._consecutive_hits >= self._min_consecutive

    def _sustained_window_max(self, values: Sequence[float]) -> float:
        if not values:
            return 0.0
        m = self._min_consecutive
        if m <= 1 or len(values) < m:
            return max(values)
        return max(min(values[i - m + 1 : i + 1]) for i in range(m - 1, len(values)))
