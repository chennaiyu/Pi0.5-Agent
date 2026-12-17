from __future__ import annotations

import base64
import io
import json
import random
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

import numpy as np

from .dashboard import TelemetryStore, render_dashboard_html
from .protocol import (
    ModelMetadata,
    RecoveryDistillRequest,
    ResidualFeedbackRequest,
    VLAActionRequest,
    VLAActionResponse,
)
from .residual_adapter import RecoveryDemo, ResidualActionAdapter
from .visual_drift import VisualDriftEstimator


class VLAPolicyBackend(Protocol):
    """Server-side pluggable inference backend (Stub, SmolVLA, pi0.5, OpenVLA, ACT)."""

    @property
    def metadata(self) -> ModelMetadata: ...

    def predict(self, request: VLAActionRequest) -> VLAActionResponse: ...


class StubVLAPolicyBackend:
    """Deterministic lightweight VLA backend with controllable multi-sample uncertainty telemetry."""

    def __init__(
        self,
        *,
        action_horizon: int = 8,
        base_noise_std: float = 0.015,
        visual_drift: float = 0.02,
    ) -> None:
        self._meta = ModelMetadata(
            backend="stub_vla",
            model_name="deterministic-action-chunk-v2",
            device="cpu",
            action_horizon=action_horizon,
            action_dim=7,
        )
        self.base_noise_std = base_noise_std
        self.visual_drift = visual_drift

    @property
    def metadata(self) -> ModelMetadata:
        return self._meta

    def predict(self, request: VLAActionRequest) -> VLAActionResponse:
        t0 = time.perf_counter()
        if not request.instruction.strip():
            return VLAActionResponse(
                ok=False,
                error="empty instruction",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata=self._meta.to_dict(),
            )

        tx, ty, tz = request.target_pose_map or (0.3, 0.0, 0.75)
        if request.target_pose_map is not None and len(request.proprioception) >= 3:
            cx, cy, cz = (
                float(request.proprioception[0]),
                float(request.proprioception[1]),
                float(request.proprioception[2]),
            )
        else:
            cx, cy, cz = 0.0, 0.0, 0.8
        n = self._meta.action_horizon
        base_chunk = [
            [
                (tx - cx) / n,
                (ty - cy) / n,
                (tz - cz) / n,
                0.0,
                0.0,
                0.0,
                1.0 if idx >= n - 2 else 0.0,
            ]
            for idx in range(n)
        ]

        rng = random.Random(request.seed if request.seed is not None else 42)
        m = max(1, request.num_samples)
        if m == 1:
            mean_chunk = tuple(tuple(round(v, 4) for v in row) for row in base_chunk)
            action_var = round(self.base_noise_std ** 2, 6)
        else:
            samples: list[list[list[float]]] = []
            for _ in range(m):
                sample = [
                    [
                        val + (rng.gauss(0.0, self.base_noise_std) if col < 6 else 0.0)
                        for col, val in enumerate(row)
                    ]
                    for row in base_chunk
                ]
                samples.append(sample)
            mean_rows = [
                [sum(samples[s][r][c] for s in range(m)) / m for c in range(7)]
                for r in range(n)
            ]
            sq_diffs = [
                (samples[s][r][c] - mean_rows[r][c]) ** 2
                for s in range(m)
                for r in range(n)
                for c in range(6)
            ]
            action_var = round(sum(sq_diffs) / max(1, len(sq_diffs)), 6)
            mean_chunk = tuple(tuple(round(v, 4) for v in row) for row in mean_rows)

        conf = round(max(0.1, min(0.99, 0.96 - 1.5 * action_var - 0.4 * self.visual_drift)), 3)
        return VLAActionResponse(
            ok=True,
            action_chunk=mean_chunk,
            confidence=conf,
            action_variance=action_var,
            visual_drift=round(self.visual_drift, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={**self._meta.to_dict(), "num_samples": m},
        )


class LeRobotVLAPolicyBackend:
    """GPU inference backend for Hugging Face LeRobot policies (SmolVLA / pi0 / pi0.5 / ACT).

    Supports both LeRobot v0.3+ (``lerobot.policies.*``) and legacy (``lerobot.common.policies.*``)
    module layouts, dynamically aligns image/state input keys from ``policy.config.input_features``,
    and estimates multi-sample ``action_variance`` across ``request.num_samples`` rollouts.
    """

    def __init__(
        self,
        *,
        model_id: str = "lerobot/smolvla_base",
        device: str = "cuda",
        policy_type: str = "auto",
        dtype: str = "bfloat16",
        action_horizon: int = 16,
        action_dim: int = 7,
        image_size: int = 256,
        eager_load: bool = False,
        policy_override: Any = None,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._policy_type = policy_type.lower()
        self._dtype = dtype.lower()
        self._image_size = image_size
        self._meta = ModelMetadata(
            backend="lerobot",
            model_name=model_id,
            device=device,
            action_horizon=action_horizon,
            action_dim=action_dim,
        )
        self._policy: Any = policy_override
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._load_error: str = ""
        if eager_load and self._policy is None:
            self.load()

    @property
    def metadata(self) -> ModelMetadata:
        return self._meta

    @property
    def is_loaded(self) -> bool:
        return self._policy is not None

    def load(self) -> bool:
        """Load pretrained LeRobot policy onto target device; returns True on success."""
        if self._policy is not None:
            return True
        try:
            import torch

            policy_cls = self._resolve_policy_class()
            dev = self._device if (self._device == "cpu" or torch.cuda.is_available()) else "cpu"
            load_source = self._prepare_compatible_checkpoint_dir(policy_cls)
            policy = policy_cls.from_pretrained(load_source)
            policy.eval()
            policy.to(dev)
            self._policy = policy
            self._device = dev
            self._init_pre_post_processors(policy, load_source, dev)
            self._sync_metadata_from_policy(policy, dev)
            self._load_error = ""
        except (ImportError, ModuleNotFoundError) as exc:
            self._load_error = (
                f"torch/lerobot not installed ({exc}); install on GPU host or run --backend stub"
            )
            return False
        except (OSError, RuntimeError, ValueError, AttributeError) as exc:
            self._load_error = f"failed to load LeRobot checkpoint '{self._model_id}': {exc}"
            return False
        return True

    def predict(self, request: VLAActionRequest) -> VLAActionResponse:
        t0 = time.perf_counter()
        if not request.instruction.strip():
            return VLAActionResponse(
                ok=False,
                error="empty instruction",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata=self._meta.to_dict(),
            )

        if self._policy is None and not self.load():
            return VLAActionResponse(
                ok=False,
                error=self._load_error or f"failed to initialize {self._model_id}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata=self._meta.to_dict(),
            )

        try:
            chunks = self._sample_policy_chunks(request)
        except (AssertionError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return VLAActionResponse(
                ok=False,
                error=f"LeRobot inference failed: {exc}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata=self._meta.to_dict(),
            )

        # Preserve crisp single-mode sample 0 for execution (averaging multimodal flow-matching
        # chunks blurs grasp trajectories & discrete gripper commands), while using all M samples
        # to quantify action_variance uncertainty.
        mean_arr = np.mean(chunks, axis=0)
        if chunks.shape[0] > 1:
            motion_dims = min(6, chunks.shape[2])
            diffs = chunks[:, :, :motion_dims] - mean_arr[None, :, :motion_dims]
            action_var = round(float(np.mean(diffs * diffs)), 6)
        else:
            action_var = 0.0

        exec_arr = chunks[0]
        exec_chunk = tuple(tuple(round(float(v), 4) for v in row) for row in exec_arr)
        conf = round(max(0.1, min(0.99, 0.96 - 1.5 * action_var)), 3)
        return VLAActionResponse(
            ok=True,
            action_chunk=exec_chunk,
            confidence=conf,
            action_variance=action_var,
            visual_drift=0.0,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata={
                **self._meta.to_dict(),
                "num_samples": int(chunks.shape[0]),
                "policy_type": self._policy_type,
            },
        )

    def _resolve_policy_class(self) -> Any:
        import importlib

        kind = self._policy_type
        if kind == "auto":
            low = self._model_id.lower()
            if "smolvla" in low:
                kind = "smolvla"
            elif "pi05" in low or "pi0.5" in low or "pi_05" in low:
                kind = "pi05"
            elif "pi0" in low:
                kind = "pi0"
            elif "act" in low:
                kind = "act"
            else:
                kind = "smolvla"
            self._policy_type = kind

        candidates: dict[str, tuple[tuple[str, str], ...]] = {
            "smolvla": (
                ("lerobot.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
                ("lerobot.common.policies.smolvla.modeling_smolvla", "SmolVLAPolicy"),
            ),
            "pi05": (
                ("lerobot.policies.pi05.modeling_pi05", "PI05Policy"),
                ("lerobot.policies.pi05", "PI05Policy"),
                ("lerobot.common.policies.pi05.modeling_pi05", "PI05Policy"),
            ),
            "pi0": (
                ("lerobot.policies.pi0.modeling_pi0", "PI0Policy"),
                ("lerobot.common.policies.pi0.modeling_pi0", "PI0Policy"),
            ),
            "act": (
                ("lerobot.policies.act.modeling_act", "ACTPolicy"),
                ("lerobot.common.policies.act.modeling_act", "ACTPolicy"),
            ),
        }
        last_err: Exception | None = None
        for mod_name, cls_name in candidates.get(kind, ()):
            try:
                mod = importlib.import_module(mod_name)
                return getattr(mod, cls_name)
            except (ImportError, AttributeError) as exc:
                last_err = exc
                continue

        # Generic factory fallback across LeRobot versions
        for factory_mod in ("lerobot.policies.factory", "lerobot.common.policies.factory"):
            try:
                mod = importlib.import_module(factory_mod)
                return mod.get_policy_class(kind)
            except (ImportError, AttributeError, ValueError) as exc:
                last_err = exc
                continue
        raise ImportError(
            f"Could not resolve LeRobot policy class for policy_type='{kind}': {last_err}"
        )

    def _prepare_compatible_checkpoint_dir(self, policy_cls: Any) -> str:
        """Filter unknown v0.4+ config.json fields (e.g. use_peft/rtc_config) for LeRobot v0.3."""
        import tempfile
        from dataclasses import fields
        from pathlib import Path

        local_dir = Path(self._model_id)
        if not local_dir.is_dir():
            try:
                from huggingface_hub import snapshot_download

                local_dir = Path(snapshot_download(self._model_id, local_files_only=True))
            except (ImportError, OSError, ValueError, RuntimeError):
                return self._model_id

        cfg_path = local_dir / "config.json"
        cfg_cls = getattr(policy_cls, "config_class", None)
        if not cfg_path.exists() or cfg_cls is None:
            return str(local_dir)

        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                return str(local_dir)
            valid_fields = {f.name for f in fields(cfg_cls)} | {"type"}
            unknown = [k for k in raw_cfg if k not in valid_fields]
            if not unknown:
                return str(local_dir)

            cleaned = {k: v for k, v in raw_cfg.items() if k in valid_fields}
            compat_dir = Path(tempfile.mkdtemp(prefix="pi05_lerobot_compat_"))
            (compat_dir / "config.json").write_text(
                json.dumps(cleaned, indent=2), encoding="utf-8"
            )
            for item in local_dir.iterdir():
                if item.name == "config.json":
                    continue
                target = compat_dir / item.name
                try:
                    target.symlink_to(item.resolve())
                except OSError:
                    continue
            return str(compat_dir)
        except (OSError, ValueError, TypeError):
            return str(local_dir)

    def _init_pre_post_processors(self, policy: Any, load_source: str, device: str) -> None:
        """Attach official LeRobot v0.4+ pre/post-processors (required by PI05Policy)."""
        cfg = getattr(policy, "config", None)
        if cfg is None:
            return
        try:
            from lerobot.policies.factory import make_pre_post_processors
        except ImportError:
            return
        try:
            pre, post = make_pre_post_processors(
                cfg,
                pretrained_path=load_source,
                preprocessor_overrides={"device_processor": {"device": str(device)}},
            )
            self._preprocessor = pre
            self._postprocessor = post
        except (TypeError, ValueError, OSError, RuntimeError, AttributeError):
            try:
                pre, post = make_pre_post_processors(cfg, load_source)
                self._preprocessor = pre
                self._postprocessor = post
            except (TypeError, ValueError, OSError, RuntimeError, AttributeError):
                self._preprocessor = None
                self._postprocessor = None

    def _sync_metadata_from_policy(self, policy: Any, device: str) -> None:
        self._load_processor_normalization_stats(policy, device)
        self._sanitize_normalization_stats(policy)
        cfg = getattr(policy, "config", None)
        raw_horizon = int(
            getattr(cfg, "n_action_steps", None)
            or getattr(cfg, "chunk_size", None)
            or self._meta.action_horizon
        )
        horizon = min(raw_horizon, self._meta.action_horizon)
        act_dim = self._meta.action_dim
        out_feats = getattr(cfg, "output_features", None)
        if isinstance(out_feats, dict) and "action" in out_feats:
            shape = getattr(out_feats["action"], "shape", None)
            if shape and len(shape) > 0:
                act_dim = max(self._meta.action_dim, int(shape[-1]))
        self._meta = ModelMetadata(
            backend="lerobot",
            model_name=self._model_id,
            device=device,
            action_horizon=horizon,
            action_dim=act_dim,
        )

    def _load_processor_normalization_stats(self, policy: Any, device: str) -> None:
        """Load LeRobot v0.4+ processor safetensors stats into v0.3 Normalize/Unnormalize buffers."""
        try:
            from pathlib import Path

            import torch
            from huggingface_hub import snapshot_download
            from safetensors.torch import load_file
        except ImportError:
            return

        local_dir = Path(self._model_id)
        if not local_dir.is_dir():
            try:
                local_dir = Path(snapshot_download(self._model_id, local_files_only=True))
            except (OSError, ValueError, RuntimeError):
                return

        stats: dict[str, Any] = {}
        for st_path in sorted(local_dir.glob("*processor*.safetensors")):
            try:
                stats.update(load_file(str(st_path)))
            except (OSError, ValueError, RuntimeError):
                continue
        if not stats:
            return

        # Map LeRobot stat keys (e.g. "observation.state.mean", "action.std") onto policy buffers/params
        for attr in ("normalize_inputs", "normalize_targets", "unnormalize_outputs"):
            mod = getattr(policy, attr, None)
            if mod is None:
                continue
            tensors: list[tuple[str, Any]] = []
            if hasattr(mod, "named_buffers"):
                tensors.extend(mod.named_buffers())
            if hasattr(mod, "named_parameters"):
                tensors.extend(mod.named_parameters())
            for name, buf in tensors:
                if not isinstance(buf, torch.Tensor) or not buf.is_floating_point():
                    continue
                stat_val = self._match_stat_tensor(name, stats)
                if stat_val is not None and tuple(stat_val.shape) == tuple(buf.shape):
                    buf.data.copy_(stat_val.to(device=device, dtype=buf.dtype))

    @staticmethod
    def _match_stat_tensor(buffer_name: str, stats: dict[str, Any]) -> Any | None:
        # e.g. "buffer_observation_state.mean" -> key="observation.state", field="mean"
        parts = buffer_name.split(".")
        if len(parts) < 2:
            return None
        field = parts[-1]
        prefix = parts[0].removeprefix("buffer_")
        candidates = (
            f"{prefix}.{field}",
            f"{prefix.replace('_', '.')}.{field}",
            f"{prefix.replace('_', '.', 1)}.{field}",
        )
        for cand in candidates:
            if cand in stats:
                return stats[cand]
        return None

    @staticmethod
    def _sanitize_normalization_stats(policy: Any) -> None:
        """Fill non-finite (inf/nan) normalization buffers/params on base checkpoints with identity stats."""
        try:
            import torch
        except ImportError:
            return
        for attr in ("normalize_inputs", "normalize_targets", "unnormalize_outputs"):
            mod = getattr(policy, attr, None)
            if mod is None:
                continue
            tensors: list[tuple[str, Any]] = []
            if hasattr(mod, "named_buffers"):
                tensors.extend(mod.named_buffers())
            if hasattr(mod, "named_parameters"):
                tensors.extend(mod.named_parameters())
            for name, buf in tensors:
                if not isinstance(buf, torch.Tensor) or not buf.is_floating_point():
                    continue
                if torch.isfinite(buf).all():
                    continue
                low = name.lower()
                if "std" in low or "max" in low:
                    fill = 1.0
                elif "min" in low:
                    fill = -1.0
                else:
                    fill = 0.0
                buf.data = torch.where(
                    torch.isfinite(buf.data), buf.data, torch.full_like(buf.data, fill)
                )

    def _sample_policy_chunks(self, request: VLAActionRequest) -> np.ndarray:
        rgb = self._decode_rgb(request.image_b64)
        wrist_rgb = (
            self._decode_rgb(request.wrist_image_b64) if request.wrist_image_b64 else rgb
        )
        m = max(1, request.num_samples)

        try:
            import torch
        except ImportError:
            torch = None

        samples: list[np.ndarray] = []
        rng = np.random.default_rng(request.seed if request.seed is not None else 42)
        for sample_idx in range(m):
            batch = self._build_batch(
                request=request,
                rgb=rgb,
                wrist_rgb=wrist_rgb,
                torch_mod=torch,
                jitter_std=0.002 if sample_idx > 0 else 0.0,
                rng=rng,
            )
            raw_out = self._forward_once(batch, torch)
            arr = self._normalize_action_chunk(raw_out)
            samples.append(arr)
        return np.stack(samples, axis=0)

    def _forward_once(self, batch: dict[str, Any], torch_mod: Any) -> Any:
        def _call() -> Any:
            proc_batch = self._preprocessor(batch) if self._preprocessor is not None else batch
            if hasattr(self._policy, "predict_action_chunk"):
                out = self._policy.predict_action_chunk(proc_batch)
            else:
                out = self._policy.select_action(proc_batch)
            if self._postprocessor is not None:
                out = self._postprocessor(out)
            return out

        if torch_mod is not None:
            use_amp = self._device.startswith("cuda") and self._dtype in {
                "bfloat16",
                "bf16",
                "float16",
                "fp16",
            }
            with torch_mod.inference_mode():
                if use_amp:
                    amp_dt = (
                        torch_mod.bfloat16
                        if self._dtype in {"bfloat16", "bf16"}
                        else torch_mod.float16
                    )
                    with torch_mod.amp.autocast("cuda", dtype=amp_dt):
                        return _call()
                return _call()
        return _call()

    def _build_batch(
        self,
        *,
        request: VLAActionRequest,
        rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        torch_mod: Any,
        jitter_std: float,
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        cfg = getattr(self._policy, "config", None)
        in_feats = getattr(cfg, "input_features", None)

        img_keys: list[str] = []
        state_dim = max(len(request.proprioception), self._meta.action_dim)
        if isinstance(in_feats, dict):
            for key, feat in in_feats.items():
                key_s = str(key)
                if "image" in key_s:
                    img_keys.append(key_s)
                elif key_s == "observation.state":
                    shape = getattr(feat, "shape", None)
                    if shape and len(shape) > 0:
                        state_dim = int(shape[-1])
        if not img_keys:
            img_keys = ["observation.images.top"]

        def _prep_img(arr: np.ndarray) -> np.ndarray:
            img_float = arr.astype(np.float32) / 255.0
            if jitter_std > 0.0:
                img_float = np.clip(
                    img_float + rng.normal(0.0, jitter_std, size=img_float.shape).astype(np.float32),
                    0.0,
                    1.0,
                )
            return np.transpose(img_float, (2, 0, 1))[None, ...]

        main_chw = _prep_img(rgb)
        wrist_chw = _prep_img(wrist_rgb)

        state_vec = np.zeros((1, state_dim), dtype=np.float32)
        for idx, val in enumerate(request.proprioception[:state_dim]):
            state_vec[0, idx] = float(val)
        if jitter_std > 0.0:
            state_vec += rng.normal(0.0, jitter_std, size=state_vec.shape).astype(np.float32)

        task_str = (
            request.instruction.rstrip("\n") + "\n"
            if self._policy_type == "smolvla"
            else request.instruction
        )
        batch: dict[str, Any] = {"task": [task_str]}
        for idx_k, key in enumerate(img_keys):
            low_k = key.lower()
            is_wrist = (
                "wrist" in low_k
                or "hand" in low_k
                or low_k.endswith(("camera2", "image2"))
                or (idx_k == 1 and len(img_keys) >= 2)
            )
            chosen = wrist_chw if is_wrist else main_chw
            batch[key] = (
                torch_mod.from_numpy(chosen).to(device=self._device)
                if torch_mod is not None
                else chosen
            )
        batch["observation.state"] = (
            torch_mod.from_numpy(state_vec).to(device=self._device)
            if torch_mod is not None
            else state_vec
        )
        return batch

    def _decode_rgb(self, image_b64: str) -> np.ndarray:
        if image_b64:
            try:
                from PIL import Image

                raw = base64.b64decode(image_b64)
                with Image.open(io.BytesIO(raw)) as img:
                    resized = img.convert("RGB").resize((self._image_size, self._image_size))
                    return np.asarray(resized, dtype=np.uint8)
            except (ImportError, ValueError, OSError):
                pass
        return np.zeros((self._image_size, self._image_size, 3), dtype=np.uint8)

    def _normalize_action_chunk(self, raw_out: Any) -> np.ndarray:
        if hasattr(raw_out, "detach"):
            arr = np.asarray(raw_out.detach().float().cpu().numpy(), dtype=np.float64)
        else:
            arr = np.asarray(raw_out, dtype=np.float64)

        if arr.ndim == 3:
            arr = arr[0]  # (batch=1, horizon, dim) -> (horizon, dim)
        elif arr.ndim == 1:
            arr = arr[None, :]  # (dim,) -> (1, dim)
        elif arr.ndim != 2:
            raise ValueError(f"Unexpected policy action shape: {arr.shape}")

        # Trim or pad to target action_dim for downstream 7-DoF execution compatibility
        target_dim = self._meta.action_dim
        horizon = min(arr.shape[0], self._meta.action_horizon)
        trimmed = arr[:horizon]
        if trimmed.shape[1] == target_dim:
            return trimmed
        out = np.zeros((horizon, target_dim), dtype=np.float64)
        copy_d = min(trimmed.shape[1], target_dim)
        out[:, :copy_d] = trimmed[:, :copy_d]
        return out


class RuntimeInferenceServer:
    """Threaded HTTP/JSON inference server decoupling heavy GPU models from the robot brain."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8090,
        backend: VLAPolicyBackend | None = None,
        residual_adapter: ResidualActionAdapter | None = None,
        visual_drift_estimator: VisualDriftEstimator | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._backend: VLAPolicyBackend = backend or StubVLAPolicyBackend()
        self._residual = residual_adapter or ResidualActionAdapter(
            action_dim=self._backend.metadata.action_dim
        )
        self._visual_drift = visual_drift_estimator or VisualDriftEstimator()
        self._telemetry = TelemetryStore()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def telemetry(self) -> TelemetryStore:
        return self._telemetry

    @property
    def residual_adapter(self) -> ResidualActionAdapter:
        return self._residual

    @property
    def visual_drift_estimator(self) -> VisualDriftEstimator:
        return self._visual_drift

    @property
    def address(self) -> tuple[str, int]:
        if self._httpd is not None:
            addr = self._httpd.server_address
            return (str(addr[0]), int(addr[1]))
        return (self._host, self._port)

    @property
    def base_url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}"

    def start_background(self) -> str:
        """Start the server in a daemon thread and return its base URL."""
        self._httpd = self._build_httpd()
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def serve_forever(self) -> None:
        """Block and serve HTTP inference requests until interrupted."""
        self._httpd = self._build_httpd()
        try:
            self._httpd.serve_forever()
        finally:
            self.stop()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _build_httpd(self) -> ThreadingHTTPServer:
        backend = self._backend
        residual = self._residual
        visual_drift = self._visual_drift
        telemetry = self._telemetry

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "model": backend.metadata.to_dict(),
                            "residual_demos": residual.demo_count(),
                        },
                    )
                    return
                if self.path in {"/", "/dashboard"}:
                    html = render_dashboard_html().encode("utf-8")
                    self.send_response(int(HTTPStatus.OK))
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if self.path == "/v1/telemetry/state":
                    snap = telemetry.snapshot(
                        model_meta=backend.metadata.to_dict(),
                        residual_demos=residual.demo_count(),
                    )
                    self._send_json(HTTPStatus.OK, snap)
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})

            def do_POST(self) -> None:
                if self.path not in {
                    "/v1/vla/act",
                    "/v1/vla/distill",
                    "/v1/vla/feedback",
                    "/v1/vla/reset",
                    "/v1/telemetry/event",
                }:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw) if raw else {}
                    if not isinstance(body, dict):
                        raise TypeError("request body must be a JSON object")

                    if self.path == "/v1/telemetry/event":
                        telemetry.record_event(
                            kind=str(body.get("kind", "INFO")),
                            summary=str(body.get("summary", "")),
                            payload=body.get("payload")
                            if isinstance(body.get("payload"), dict)
                            else None,
                        )
                        self._send_json(HTTPStatus.OK, {"ok": True})
                        return

                    if self.path == "/v1/vla/reset":
                        visual_drift.reset()
                        policy_obj = getattr(backend, "_policy", None)
                        if policy_obj is not None and hasattr(policy_obj, "reset"):
                            policy_obj.reset()
                        if body.get("clear_residual"):
                            residual._demos.clear()
                            residual._weights.clear()
                            residual._scales.clear()
                            residual._prototypes.clear()
                            residual._trust.clear()
                        telemetry.record_event(
                            kind="RESET",
                            summary=f"Episode reset (clear_residual={bool(body.get('clear_residual'))})",
                        )
                        self._send_json(HTTPStatus.OK, {"ok": True})
                        return

                    if self.path == "/v1/vla/distill":
                        dreq = RecoveryDistillRequest.from_dict(body)
                        count = residual.record_recovery(
                            RecoveryDemo(
                                context_key=dreq.context_key,
                                feature=dreq.feature,
                                action_delta=dreq.action_delta,
                                context_embedding=dreq.context_embedding,
                                action_scale=dreq.action_scale,
                            )
                        )
                        gate_b = residual.gate_beta(dreq.context_key, dreq.context_embedding)
                        telemetry.record_event(
                            kind="DISTILL",
                            summary=(
                                f"Distilled affine residual for '{dreq.context_key[:40]}' "
                                f"(beta={gate_b:.2f}, demos={count})"
                            ),
                            payload={
                                "delta": list(dreq.action_delta[:3]),
                                "scale": list(dreq.action_scale[:3]) if dreq.action_scale else [1.0, 1.0, 1.0],
                            },
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "context_key": dreq.context_key,
                                "demo_count": count,
                                "gate_beta": gate_b,
                            },
                        )
                        return

                    if self.path == "/v1/vla/feedback":
                        freq = ResidualFeedbackRequest.from_dict(body)
                        trust = residual.record_outcome(
                            freq.context_key,
                            improved=freq.improved,
                            context_embedding=freq.context_embedding,
                        )
                        gate_b = residual.gate_beta(freq.context_key, freq.context_embedding)
                        telemetry.record_event(
                            kind="INFO" if freq.improved else "ROLLBACK",
                            summary=(
                                f"Residual feedback improved={freq.improved} "
                                f"(trust={trust:.2f}, beta={gate_b:.2f})"
                            ),
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "context_key": freq.context_key,
                                "trust": trust,
                                "gate_beta": gate_b,
                            },
                        )
                        return

                    req = VLAActionRequest.from_dict(body)
                    resp = backend.predict(req)
                    if resp.ok and resp.action_chunk:
                        meta = dict(resp.metadata)
                        live_drift = resp.visual_drift
                        computed_drift = visual_drift.compute_drift_from_b64(req.image_b64)
                        if computed_drift is not None:
                            live_drift = computed_drift
                            meta["visual_drift_source"] = "visual_encoder"

                        feat = req.proprioception or (req.target_pose_map or ())
                        beta = residual.gate_beta(req.instruction, req.context_embedding)
                        chunk = resp.action_chunk
                        delta_list: list[float] | None = None
                        scale_list: list[float] | None = None
                        if beta > 0.0:
                            delta_vec = residual.predict_delta(
                                req.instruction, feat, req.context_embedding
                            )
                            scale_vec = residual.predict_scale(
                                req.instruction, req.context_embedding
                            )
                            chunk = residual.apply_to_chunk(
                                req.instruction,
                                feat,
                                resp.action_chunk,
                                req.context_embedding,
                            )
                            delta_list = list(delta_vec)
                            scale_list = list(scale_vec)
                            meta["residual_beta"] = beta
                            meta["residual_delta"] = delta_list
                            meta["residual_scale"] = scale_list

                        resp = VLAActionResponse(
                            ok=True,
                            action_chunk=chunk,
                            confidence=resp.confidence,
                            action_variance=resp.action_variance,
                            visual_drift=live_drift,
                            latency_ms=resp.latency_ms,
                            metadata=meta,
                            error=resp.error,
                        )
                        telemetry.record_inference(
                            instruction=req.instruction,
                            latency_ms=resp.latency_ms,
                            action_variance=resp.action_variance,
                            visual_drift=live_drift,
                            image_b64=req.image_b64,
                            residual_beta=beta,
                            residual_delta=delta_list,
                            residual_scale=scale_list,
                        )
                    status = HTTPStatus.OK if resp.ok else HTTPStatus.BAD_REQUEST
                    self._send_json(status, resp.to_dict())
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        VLAActionResponse(ok=False, error=str(exc)).to_dict(),
                    )

            def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                del format, args

        return ThreadingHTTPServer((self._host, self._port), _Handler)
