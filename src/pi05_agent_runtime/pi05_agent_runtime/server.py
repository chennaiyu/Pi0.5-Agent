from __future__ import annotations

import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol

from .protocol import ModelMetadata, VLAActionRequest, VLAActionResponse


class VLAPolicyBackend(Protocol):
    """Server-side pluggable inference backend (Stub, SmolVLA, pi0.5, OpenVLA, ACT)."""

    @property
    def metadata(self) -> ModelMetadata: ...

    def predict(self, request: VLAActionRequest) -> VLAActionResponse: ...


class StubVLAPolicyBackend:
    """Deterministic lightweight VLA backend for CPU testing and protocol verification."""

    def __init__(self, *, action_horizon: int = 8) -> None:
        self._meta = ModelMetadata(
            backend="stub_vla",
            model_name="deterministic-action-chunk-v1",
            device="cpu",
            action_horizon=action_horizon,
            action_dim=7,
        )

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

        # Generate a smooth 7-DoF delta-pose + gripper action chunk toward target_pose_map
        tx, ty, tz = request.target_pose_map or (0.3, 0.0, 0.75)
        n = self._meta.action_horizon
        chunk = tuple(
            (
                round(tx / n, 4),
                round(ty / n, 4),
                round((tz - 0.8) / n, 4),
                0.0,
                0.0,
                0.0,
                1.0 if idx >= n - 2 else 0.0,  # Close gripper near end of chunk
            )
            for idx in range(n)
        )
        return VLAActionResponse(
            ok=True,
            action_chunk=chunk,
            confidence=0.92,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            metadata=self._meta.to_dict(),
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
    ) -> None:
        self._host = host
        self._port = port
        self._backend: VLAPolicyBackend = backend or StubVLAPolicyBackend()
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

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

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"status": "ok", "model": backend.metadata.to_dict()},
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})

            def do_POST(self) -> None:
                if self.path != "/v1/vla/act":
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown route: {self.path}"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length).decode("utf-8")
                    body = json.loads(raw) if raw else {}
                    if not isinstance(body, dict):
                        raise TypeError("request body must be a JSON object")
                    req = VLAActionRequest.from_dict(body)
                    resp = backend.predict(req)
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
