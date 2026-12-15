from __future__ import annotations

import json
import random
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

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
        n = self._meta.action_horizon
        base_chunk = [
            [
                tx / n,
                ty / n,
                (tz - 0.8) / n,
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
    """Optional GPU backend adapter for Hugging Face LeRobot policies (SmolVLA / ACT / pi0.5)."""

    def __init__(self, *, model_id: str = "lerobot/smolvla_base", device: str = "cuda") -> None:
        self._model_id = model_id
        self._device = device
        self._meta = ModelMetadata(
            backend="lerobot",
            model_name=model_id,
            device=device,
            action_horizon=16,
            action_dim=7,
        )
        self._policy: Any = None

    @property
    def metadata(self) -> ModelMetadata:
        return self._meta

    def predict(self, request: VLAActionRequest) -> VLAActionResponse:
        t0 = time.perf_counter()
        try:
            import torch  # noqa: F401
        except ImportError:
            return VLAActionResponse(
                ok=False,
                error="torch/lerobot not installed on this server; run with --backend stub or install GPU runtime",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                metadata=self._meta.to_dict(),
            )
        # Placeholder hook ready for LeRobot policy.select_action(batch) on 3060 / Colab GPU
        return VLAActionResponse(
            ok=False,
            error=f"LeRobot policy weight loader not initialized for {self._model_id}; load checkpoint before inference",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata=self._meta.to_dict(),
        )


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
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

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
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})

            def do_POST(self) -> None:
                if self.path not in {"/v1/vla/act", "/v1/vla/distill", "/v1/vla/feedback"}:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw) if raw else {}
                    if not isinstance(body, dict):
                        raise TypeError("request body must be a JSON object")

                    if self.path == "/v1/vla/distill":
                        dreq = RecoveryDistillRequest.from_dict(body)
                        count = residual.record_recovery(
                            RecoveryDemo(
                                context_key=dreq.context_key,
                                feature=dreq.feature,
                                action_delta=dreq.action_delta,
                                context_embedding=dreq.context_embedding,
                            )
                        )
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "context_key": dreq.context_key,
                                "demo_count": count,
                                "gate_beta": residual.gate_beta(
                                    dreq.context_key, dreq.context_embedding
                                ),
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
                        self._send_json(
                            HTTPStatus.OK,
                            {
                                "ok": True,
                                "context_key": freq.context_key,
                                "trust": trust,
                                "gate_beta": residual.gate_beta(
                                    freq.context_key, freq.context_embedding
                                ),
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
                        if beta > 0.0:
                            chunk = residual.apply_to_chunk(
                                req.instruction,
                                feat,
                                resp.action_chunk,
                                req.context_embedding,
                            )
                            meta["residual_beta"] = beta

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
