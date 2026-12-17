from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in ("pi05_agent_application", "pi05_agent_runtime"):
    pkg_dir = str(REPO_ROOT / "src" / pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from pi05_agent_runtime.residual_adapter import ResidualActionAdapter
from pi05_agent_runtime.server import (
    LeRobotVLAPolicyBackend,
    RuntimeInferenceServer,
    StubVLAPolicyBackend,
    VLAPolicyBackend,
)
from pi05_agent_runtime.visual_drift import (
    DINOv2VisualEncoder,
    SpatialPatchVisualEncoder,
    VisualDriftEstimator,
)


def main() -> int:
    cli = argparse.ArgumentParser(
        description="Start the Pi0.5-Agent remote inference server (AutoDL 4090 / 3060 / Colab / CPU)."
    )
    cli.add_argument(
        "--host", type=str, default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN/cloud)."
    )
    cli.add_argument("--port", type=int, default=8090, help="Bind port.")
    cli.add_argument(
        "--backend",
        type=str,
        choices=["stub", "lerobot"],
        default="stub",
        help="Inference backend: 'stub' (CPU deterministic test) or 'lerobot' (GPU SmolVLA/pi0/ACT).",
    )
    cli.add_argument(
        "--model-id",
        type=str,
        default="lerobot/smolvla_base",
        help="Hugging Face / local model ID when --backend lerobot.",
    )
    cli.add_argument(
        "--policy-type",
        type=str,
        choices=["auto", "smolvla", "pi05", "pi0", "act"],
        default="auto",
        help="LeRobot policy family (auto-detected from model-id by default).",
    )
    cli.add_argument(
        "--dtype",
        type=str,
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Inference precision on CUDA.",
    )
    cli.add_argument("--device", type=str, default="cuda", help="Torch device (cuda/cpu).")
    cli.add_argument(
        "--preload",
        action="store_true",
        help="Eagerly load the LeRobot checkpoint before accepting HTTP requests.",
    )
    cli.add_argument(
        "--visual-encoder",
        type=str,
        choices=["spatial", "dinov2"],
        default="spatial",
        help="Visual drift encoder: 'spatial' (CPU <1ms) or 'dinov2' (GPU DINOv2-small ~2ms).",
    )
    cli.add_argument(
        "--residual-max-norm",
        type=float,
        default=0.50,
        help="Max residual correction L2 norm (0.50 for LIBERO [-1,1] actions).",
    )
    cli.add_argument(
        "--residual-ramp",
        type=int,
        default=1,
        help="Number of distilled recoveries to reach full beta=1.0.",
    )
    args = cli.parse_args()

    backend: VLAPolicyBackend
    if args.backend == "lerobot":
        lr_backend = LeRobotVLAPolicyBackend(
            model_id=args.model_id,
            device=args.device,
            policy_type=args.policy_type,
            dtype=args.dtype,
            eager_load=args.preload,
        )
        if args.preload and not lr_backend.is_loaded:
            print("WARNING: preload failed; server will report error on /v1/vla/act until resolved.")
        backend = lr_backend
    else:
        backend = StubVLAPolicyBackend()

    vis_enc = (
        DINOv2VisualEncoder(device=args.device)
        if args.visual_encoder == "dinov2"
        else SpatialPatchVisualEncoder()
    )
    server = RuntimeInferenceServer(
        host=args.host,
        port=args.port,
        backend=backend,
        residual_adapter=ResidualActionAdapter(
            action_dim=backend.metadata.action_dim,
            max_delta_norm=args.residual_max_norm,
            ramp_samples=args.residual_ramp,
        ),
        visual_drift_estimator=VisualDriftEstimator(encoder=vis_enc, ema_alpha=0.25),
    )
    print(
        f"Starting Pi0.5-Agent Runtime Server on http://{args.host}:{args.port} "
        f"(backend={args.backend}, model={backend.metadata.model_name}, "
        f"visual_encoder={args.visual_encoder})"
    )
    print(
        "Endpoints: GET /dashboard | GET /health | GET /v1/telemetry/state | "
        "POST /v1/vla/act | POST /v1/vla/distill | POST /v1/vla/feedback"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down runtime server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
