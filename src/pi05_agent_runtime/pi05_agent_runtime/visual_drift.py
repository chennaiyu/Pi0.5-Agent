from __future__ import annotations

import base64
import io
from typing import Protocol

import numpy as np
import numpy.typing as npt


class VisualFeatureEncoder(Protocol):
    """Pluggable visual encoder (default SpatialPatch CPU encoder, or DINOv2/SigLIP on GPU)."""

    def encode(self, rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]: ...


class SpatialPatchVisualEncoder:
    """Sub-millisecond CPU spatial-grid RGB + edge-energy descriptor for visual drift monitoring.

    Divides an RGB frame into ``grid_size x grid_size`` cells, computes per-cell RGB mean, std,
    and horizontal/vertical gradient magnitudes, then L2-normalizes the descriptor. Sensitive to
    occlusion, camera displacement, and lighting shifts with zero GPU overhead.
    """

    def __init__(self, *, grid_size: int = 4) -> None:
        self._grid = max(1, grid_size)

    def encode(self, rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        arr = np.asarray(rgb, dtype=np.float64) / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        h, w, _ = arr.shape
        gh = max(1, h // self._grid)
        gw = max(1, w // self._grid)

        feats: list[float] = []
        for r in range(self._grid):
            r0 = r * gh
            r1 = h if r == self._grid - 1 else (r + 1) * gh
            for c in range(self._grid):
                c0 = c * gw
                c1 = w if c == self._grid - 1 else (c + 1) * gw
                patch = arr[r0:r1, c0:c1, :3]
                if patch.size == 0:
                    feats.extend([0.0] * 8)
                    continue
                mean_rgb = patch.mean(axis=(0, 1))
                std_rgb = patch.std(axis=(0, 1))
                gray = patch.mean(axis=2)
                gx = float(np.abs(np.diff(gray, axis=1)).mean()) if gray.shape[1] > 1 else 0.0
                gy = float(np.abs(np.diff(gray, axis=0)).mean()) if gray.shape[0] > 1 else 0.0
                feats.extend(
                    [
                        float(mean_rgb[0]),
                        float(mean_rgb[1]),
                        float(mean_rgb[2]),
                        float(std_rgb[0]),
                        float(std_rgb[1]),
                        float(std_rgb[2]),
                        gx,
                        gy,
                    ]
                )

        vec = np.asarray(feats, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-9 else vec


class VisualDriftEstimator:
    """Computes cosine representation drift between live frames and nominal reference frames."""

    def __init__(
        self,
        *,
        encoder: VisualFeatureEncoder | None = None,
        ema_alpha: float = 0.0,
    ) -> None:
        self._encoder: VisualFeatureEncoder = encoder or SpatialPatchVisualEncoder()
        self._ema_alpha = max(0.0, min(1.0, ema_alpha))
        self._reference: npt.NDArray[np.float64] | None = None

    @property
    def has_reference(self) -> bool:
        return self._reference is not None

    def reset(self) -> None:
        self._reference = None

    def set_reference(self, rgb: npt.NDArray[np.uint8]) -> None:
        self._reference = self._encoder.encode(rgb)

    def compute_drift(self, rgb: npt.NDArray[np.uint8]) -> float:
        """Return cosine distance ``1 - cos(f_live, f_ref)`` in [0.0, 2.0]."""
        feat = self._encoder.encode(rgb)
        if self._reference is None:
            self._reference = feat
            return 0.0
        cos_sim = float(np.clip(np.dot(feat, self._reference), -1.0, 1.0))
        drift = max(0.0, 1.0 - cos_sim)
        if self._ema_alpha > 0.0:
            blended = (1.0 - self._ema_alpha) * self._reference + self._ema_alpha * feat
            norm = float(np.linalg.norm(blended))
            if norm > 1e-9:
                self._reference = blended / norm
        return round(drift, 5)

    def compute_drift_from_b64(self, image_b64: str) -> float | None:
        """Decode base64 JPEG/PNG frame and compute cosine feature drift; None if empty/invalid."""
        if not image_b64:
            return None
        try:
            from PIL import Image

            raw = base64.b64decode(image_b64)
            with Image.open(io.BytesIO(raw)) as img:
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            return self.compute_drift(rgb)
        except (ImportError, ValueError, OSError):
            return None


class DINOv2VisualEncoder:
    """Optional GPU frozen DINOv2 visual encoder for high-precision representation drift (~2ms on 4090).

    Lazily loads ``facebook/dinov2-small`` via ``transformers`` on the target device; falls back
    gracefully to ``SpatialPatchVisualEncoder`` if ``torch``/``transformers`` is unavailable.
    """

    def __init__(
        self,
        *,
        model_id: str = "facebook/dinov2-small",
        device: str = "cuda",
        fallback: VisualFeatureEncoder | None = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._fallback: VisualFeatureEncoder = fallback or SpatialPatchVisualEncoder()
        self._processor: object | None = None
        self._model: object | None = None
        self._unavailable = False

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._unavailable:
            return False
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel

            dev = self._device if (self._device == "cpu" or torch.cuda.is_available()) else "cpu"
            self._device = dev
            self._processor = AutoImageProcessor.from_pretrained(self._model_id)
            model = AutoModel.from_pretrained(self._model_id)
            model.eval()
            model.to(dev)
            self._model = model
        except (ImportError, OSError, RuntimeError, ValueError):
            self._unavailable = True
            return False
        return True

    def encode(self, rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
        if not self._ensure_loaded():
            return self._fallback.encode(rgb)
        import torch
        from PIL import Image

        processor: object = self._processor
        model: object = self._model
        if processor is None or model is None:
            return self._fallback.encode(rgb)

        pil_img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
        inputs = processor(images=pil_img, return_tensors="pt")  # type: ignore[operator]
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)  # type: ignore[operator]
            cls_tok = outputs.last_hidden_state[:, 0, :].squeeze(0).detach().float().cpu().numpy()
        vec = np.asarray(cls_tok, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-9 else vec
