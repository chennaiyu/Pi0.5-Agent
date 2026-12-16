from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

_STOPWORDS = frozenset({"a", "an", "the", "to", "on", "in", "at", "of", "for", "with", "please"})
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def encode_context_text(text: str, *, dim: int = 64) -> npt.NDArray[np.float64]:
    """Fast deterministic bag-of-tokens + bigram hashed embedding for zero-dependency semantic gating."""
    vec = np.zeros(dim, dtype=np.float64)
    tokens = [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]
    if not tokens:
        return vec
    grams: list[str] = list(tokens)
    for idx in range(len(tokens) - 1):
        grams.append(f"{tokens[idx]}_{tokens[idx + 1]}")
    for item in grams:
        digest = hashlib.blake2b(item.encode("utf-8"), digest_size=4).digest()
        bucket = int.from_bytes(digest[:2], "little") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        weight = 1.25 if "_" not in item else 0.75
        vec[bucket] += sign * weight
    norm = float(np.linalg.norm(vec))
    if norm > 1e-9:
        vec /= norm
    return vec


@dataclass(frozen=True)
class RecoveryDemo:
    """Distilled System 2 recovery correction pairing state context with affine action shift."""

    context_key: str
    feature: tuple[float, ...]
    action_delta: tuple[float, ...]
    context_embedding: tuple[float, ...] = ()
    action_scale: tuple[float, ...] = ()


class ResidualActionAdapter:
    """Lightweight fast-weight residual adapter with semantic prototype gating & safe rollback.

    Output follows ``a_t = a_base + beta(z) * clip(W_k @ [feat, 1], max_delta_norm)``, where:
    - ``beta(z) = sim_gate(z) * sample_gate(N_k) * trust_k``;
    - ``sim_gate(z) = 0`` whenever ``max_k cos(z, proto_k) < similarity_threshold`` (zero forgetting
      on unrelated tasks, smooth transfer across paraphrased/similar instructions);
    - ``trust_k`` automatically damps/rolls back to ``0.0`` via ``record_outcome(improved=False)``
      if residual actuation worsens conformal score (Safe Self-Evolution).
    """

    def __init__(
        self,
        *,
        action_dim: int = 7,
        l2_reg: float = 0.05,
        max_delta_norm: float = 0.15,
        ramp_samples: int = 3,
        similarity_threshold: float = 0.55,
        rollback_decay: float = 0.25,
    ) -> None:
        self._action_dim = action_dim
        self._l2_reg = l2_reg
        self._max_delta_norm = max_delta_norm
        self._ramp_samples = max(1, ramp_samples)
        self._sim_threshold = max(0.0, min(0.99, similarity_threshold))
        self._rollback_decay = max(0.0, min(0.95, rollback_decay))

        self._demos: dict[str, list[RecoveryDemo]] = {}
        self._weights: dict[str, npt.NDArray[np.float64]] = {}
        self._scales: dict[str, npt.NDArray[np.float64]] = {}
        self._prototypes: dict[str, npt.NDArray[np.float64]] = {}
        self._trust: dict[str, float] = {}

    def demo_count(self, context_key: str | None = None) -> int:
        if context_key is not None:
            return len(self._demos.get(context_key.strip().lower(), []))
        return sum(len(v) for v in self._demos.values())

    def context_trust(self, context_key: str) -> float:
        return self._trust.get(context_key.strip().lower(), 1.0)

    def match_context(
        self,
        context_key: str,
        context_embedding: Sequence[float] = (),
    ) -> tuple[str | None, float]:
        """Return (best_matching_context_key, cosine_similarity) above similarity_threshold."""
        if not self._prototypes:
            return None, 0.0

        norm_key = context_key.strip().lower()
        if norm_key in self._weights and not context_embedding:
            return norm_key, 1.0

        query_vec = self._resolve_embedding(context_key, context_embedding)
        q_norm = float(np.linalg.norm(query_vec))
        if q_norm <= 1e-9:
            return (norm_key, 1.0) if norm_key in self._weights else (None, 0.0)

        best_key: str | None = None
        best_sim = -1.0
        for key, proto in self._prototypes.items():
            if proto.shape != query_vec.shape:
                continue
            sim = float(np.dot(query_vec, proto))
            if sim > best_sim:
                best_sim = sim
                best_key = key

        if best_key is None or best_sim < self._sim_threshold:
            return None, max(0.0, round(best_sim, 4))
        return best_key, round(min(1.0, best_sim), 4)

    def gate_beta(
        self,
        context_key: str,
        context_embedding: Sequence[float] = (),
    ) -> float:
        """Compute smooth semantic + sample + trust gate beta in [0.0, 1.0]."""
        matched_key, sim = self.match_context(context_key, context_embedding)
        if matched_key is None:
            return 0.0
        count = len(self._demos.get(matched_key, []))
        if count == 0:
            return 0.0
        trust = self._trust.get(matched_key, 1.0)
        if trust <= 0.0:
            return 0.0

        sample_gate = min(1.0, count / float(self._ramp_samples))
        if matched_key == context_key.strip().lower() and sim >= 0.999:
            sim_gate = 1.0
        else:
            sim_gate = max(0.0, (sim - self._sim_threshold) / max(1e-6, 1.0 - self._sim_threshold))
        return round(min(1.0, sample_gate * sim_gate * trust), 4)

    def record_recovery(self, demo: RecoveryDemo) -> int:
        """Ingest one System 2 recovery demo, update fast ridge weights and semantic prototype."""
        key = demo.context_key.strip().lower() or "default"
        if len(demo.action_delta) != self._action_dim:
            raise ValueError(
                f"Expected action_delta dim {self._action_dim}, got {len(demo.action_delta)}"
            )
        bucket = self._demos.setdefault(key, [])
        bucket.append(demo)
        # Fresh verified System 2 recovery restores partial trust if previously rolled back
        self._trust[key] = max(self._trust.get(key, 1.0), 0.5) if key in self._trust else 1.0
        self._refit_context(key)
        return len(bucket)

    def record_outcome(
        self,
        context_key: str,
        *,
        improved: bool,
        context_embedding: Sequence[float] = (),
    ) -> float:
        """Conformal safety feedback: reward beneficial residuals or roll back harmful ones."""
        matched_key, _ = self.match_context(context_key, context_embedding)
        target = matched_key or context_key.strip().lower()
        if target not in self._weights:
            return 0.0
        current = self._trust.get(target, 1.0)
        if improved:
            updated = min(1.0, current + 0.15)
        else:
            updated = current * self._rollback_decay
            if updated < 0.15:
                updated = 0.0
        self._trust[target] = round(updated, 4)
        return self._trust[target]

    def rollback_context(self, context_key: str) -> None:
        """Immediately zero out residual gate for a context to guarantee zero VLA degradation."""
        key = context_key.strip().lower()
        if key in self._weights:
            self._trust[key] = 0.0

    def predict_delta(
        self,
        context_key: str,
        feature: Sequence[float],
        context_embedding: Sequence[float] = (),
    ) -> tuple[float, ...]:
        """Predict bounded residual delta; returns zeros for unrelated or rolled-back contexts."""
        matched_key, _ = self.match_context(context_key, context_embedding)
        if matched_key is None:
            return (0.0,) * self._action_dim
        beta = self.gate_beta(context_key, context_embedding)
        w_mat = self._weights.get(matched_key)
        if beta <= 0.0 or w_mat is None:
            return (0.0,) * self._action_dim

        feat_dim = w_mat.shape[0] - 1
        x_aug = self._pad_and_augment(feature, feat_dim)
        raw_delta = x_aug @ w_mat

        motion = raw_delta[:-1]
        norm = float(np.linalg.norm(motion))
        if norm > self._max_delta_norm and norm > 1e-9:
            raw_delta[:-1] = motion * (self._max_delta_norm / norm)

        gated = beta * raw_delta
        return tuple(round(float(v), 5) for v in gated)

    def predict_scale(
        self,
        context_key: str,
        context_embedding: Sequence[float] = (),
    ) -> tuple[float, ...]:
        """Predict bounded per-axis multiplicative gain compensation (1.0 when inactive/rolled back)."""
        ones = (1.0,) * self._action_dim
        matched_key, _ = self.match_context(context_key, context_embedding)
        if matched_key is None:
            return ones
        beta = self.gate_beta(context_key, context_embedding)
        s_vec = self._scales.get(matched_key)
        if beta <= 0.0 or s_vec is None:
            return ones
        blended = 1.0 + beta * (s_vec - 1.0)
        return tuple(round(float(v), 5) for v in blended)

    def apply_to_chunk(
        self,
        context_key: str,
        feature: Sequence[float],
        base_chunk: Sequence[Sequence[float]],
        context_embedding: Sequence[float] = (),
    ) -> tuple[tuple[float, ...], ...]:
        """Apply bounded affine adaptation ``s * a_base + delta`` to every step of a VLA chunk."""
        delta = self.predict_delta(context_key, feature, context_embedding)
        scale = self.predict_scale(context_key, context_embedding)
        no_delta = all(abs(d) < 1e-9 for d in delta)
        no_scale = all(abs(s - 1.0) < 1e-9 for s in scale)
        if no_delta and no_scale:
            return tuple(tuple(float(x) for x in row) for row in base_chunk)
        corrected: list[tuple[float, ...]] = []
        for row in base_chunk:
            out_row = tuple(
                round(
                    float(v) * (scale[i] if i < len(scale) else 1.0)
                    + (delta[i] if i < len(delta) else 0.0),
                    5,
                )
                for i, v in enumerate(row)
            )
            corrected.append(out_row)
        return tuple(corrected)

    def _refit_context(self, key: str) -> None:
        bucket = self._demos[key]
        feat_dim = max(len(d.feature) for d in bucket)
        y_rows = [np.asarray(d.action_delta, dtype=np.float64) for d in bucket]
        y_mat = np.stack(y_rows, axis=0)

        if len(bucket) < 4:
            # Few-shot regime (<4 recoveries): use the latest refined closed-loop integral estimate
            # as a spatially-invariant constant bias head so online convergence is exact with zero lag.
            w_mat = np.zeros((feat_dim + 1, self._action_dim), dtype=np.float64)
            w_mat[-1, :] = y_mat[-1]
            self._weights[key] = w_mat
        else:
            x_rows = [self._pad_and_augment(d.feature, feat_dim) for d in bucket]
            x_mat = np.stack(x_rows, axis=0)
            reg = self._l2_reg * np.eye(feat_dim + 1, dtype=np.float64)
            self._weights[key] = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)

        # Update multiplicative gain compensation (motion dims only, gripper strictly 1.0)
        scale_rows: list[npt.NDArray[np.float64]] = []
        for d in bucket:
            s_arr = np.ones(self._action_dim, dtype=np.float64)
            if d.action_scale:
                motion_n = min(len(d.action_scale), max(0, self._action_dim - 1))
                for idx in range(motion_n):
                    s_arr[idx] = max(0.55, min(2.0, float(d.action_scale[idx])))
            scale_rows.append(s_arr)
        self._scales[key] = scale_rows[-1]

        # Update normalized semantic prototype for similarity gating
        embeds = [self._resolve_embedding(d.context_key, d.context_embedding) for d in bucket]
        target_dim = embeds[-1].shape[0]
        compat = [e for e in embeds if e.shape[0] == target_dim]
        proto = np.mean(np.stack(compat, axis=0), axis=0)
        p_norm = float(np.linalg.norm(proto))
        if p_norm > 1e-9:
            proto /= p_norm
        self._prototypes[key] = proto

    @staticmethod
    def _resolve_embedding(
        context_key: str,
        context_embedding: Sequence[float],
    ) -> npt.NDArray[np.float64]:
        if context_embedding:
            vec = np.asarray(context_embedding, dtype=np.float64)
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 1e-9 else vec
        return encode_context_text(context_key)

    @staticmethod
    def _pad_and_augment(feature: Sequence[float], feat_dim: int) -> npt.NDArray[np.float64]:
        vec = np.zeros(feat_dim + 1, dtype=np.float64)
        for idx in range(min(len(feature), feat_dim)):
            vec[idx] = float(feature[idx])
        vec[-1] = 1.0
        return vec
