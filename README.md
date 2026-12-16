# Pi0.5-Agent

**Conformal Dual-System Runtime Shielding and Test-Time ARX Dynamics Adaptation for Frozen VLAs.**

A lightweight, training-free runtime framework that wraps frozen Vision-Language-Action (VLA) policies (e.g., `LeRobot / SmolVLA`, $\pi_0$) with:
1. **Mondrian Persistence-Aligned Bonferroni Conformal Arbitration** — finite-sample distribution-free false-alarm control ($P(\text{FA} \mid G=g) \le \alpha$) across 4 telemetry modalities (visual drift, multi-sample flow-matching action variance, 3D geometry residual, and ARX dynamics innovation).
2. **Zero-Magic-Constant Multi-Lag ARX($L$) Dynamics Observer** — automatically identifies each robot's phase lag and DC gain matrix from nominal rollouts, computes Mahalanobis-whitened innovations, and distinguishes persistent additive bias (`action_bias`) vs multiplicative gain/damping attenuation (`gain_drop`, real MuJoCo `dof_damping / body_mass`).
3. **Conformal-Gated Affine Residual Adapter** — online closed-loop distillation $a_{\text{out}} = \text{scale} \odot a_{\text{base}} + \beta(z)\,\Delta a$ (protecting discrete gripper commands, supporting automatic conformal rollback and zero-interruption multi-episode transfer `Ep 1 -> Ep K`).
4. **Client-Server Decoupled GPU Runtime & URDF Loader** — runs heavy VLA inference on a GPU server (`RTX 4090D`) over HTTP/JSON with async chunk prefetching and kinematic safety filtering, plus a standalone URDF-to-MuJoCo loader for custom arms.

## Repository Structure

```text
src/
├── pi05_agent_application/   # ConformalArbitrator (Mondrian/Bonferroni/ACI) & ARXDynamicsObserver
├── pi05_agent_runtime/       # Client-Server VLA runtime, SmolVLA backend, ResidualActionAdapter, VisualDrift, ClosedLoop
├── pi05_agent_benchmarks/    # LIBERO / RoboCasa adapters (disjoint init_states + MuJoCo physics shift) & JSONL/plot metrics
└── pi05_agent_sim/           # Standalone URDF-to-MuJoCo loader & sample 4-DoF arm
scripts/
├── run_runtime_server.py     # Launch GPU LeRobot/SmolVLA or CPU stub VLA inference server
├── run_libero_dual_system.py # Honest persistent-perturbation LIBERO evaluation & Ep 1->K transfer runner
├── autodl_setup.sh           # One-click AutoDL environment & checkpoint setup
└── autodl_run_libero.sh      # One-click AutoDL RTX 4090D evaluation launcher
```

## Quick Start (Local CPU Verification — Zero GPU Required)

```powershell
# 1. Create environment & install dev/sim dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe mujoco numpy PyYAML imageio imageio-ffmpeg Pillow pytest ruff mypy types-PyYAML

# 2. Run static checks & unit tests
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -v

# 3. Run zero-cheat-switch multi-episode persistent-perturbation dry-run
.\.venv\Scripts\python.exe scripts/run_libero_dual_system.py `
  --dry-run --tasks 3 --cal-init-states 4 --test-init-start 5 --eval-episodes-per-task 3 `
  --max-steps 14 --perturbations "none,action_bias,gain_drop,mujoco_damping"
```

## Real GPU Benchmark (`RTX 4090D + lerobot/smolvla_libero + LIBERO-Spatial`)

```bash
# On AutoDL RTX 4090D (see docs/engineering/06_autodl_deployment_guide.md)
TASKS=10 CAL_INIT_STATES=5 EVAL_EPISODES_PER_TASK=3 bash scripts/autodl_run_libero.sh
```

See [docs/README.md](docs/README.md) for the AutoDL deployment guide, real 4090D experimental results, paper proposal, literature review, and study notes.
