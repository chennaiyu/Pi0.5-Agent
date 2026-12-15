from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in ("pi05_agent_core", "pi05_agent_runtime"):
    pkg_dir = str(REPO_ROOT / "src" / pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from pi05_agent_runtime.server import (
    LeRobotVLAPolicyBackend,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAPolicyBackend,
)


def main() -> int:
    cli = argparse.ArgumentParser(
        description="Start the Pi0.5-Agent remote inference server (run on 3060 / Colab / cloud GPU)."
    )
    cli.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN/cloud).")
    cli.add_argument("--port", type=int, default=8090, help="Bind port.")
    cli.add_argument(
        "--backend",
        type=str,
        choices=["stub", "lerobot"],
        default="stub",
        help="Inference backend: 'stub' (CPU deterministic test) or 'lerobot' (GPU SmolVLA/pi0.5).",
    )
    cli.add_argument(
        "--model-id",
        type=str,
        default="lerobot/smolvla_base",
        help="Hugging Face / local model ID when --backend lerobot.",
    )
    cli.add_argument("--device", type=str, default="cuda", help="Torch device (cuda/cpu).")
    args = cli.parse_args()

    backend: VLAPolicyBackend = (
        LeRobotVLAPolicyBackend(model_id=args.model_id, device=args.device)
        if args.backend == "lerobot"
        else StubVLAPolicyBackend()
    )
    server = RuntimeInferenceServer(host=args.host, port=args.port, backend=backend)
    print(f"Starting Pi0.5-Agent Runtime Server on http://{args.host}:{args.port} (backend={args.backend})")
    print("Endpoints: GET /health | POST /v1/vla/act")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down runtime server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
