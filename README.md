# Pi0.5-Agent

**Runtime Guardrail, Online Drift Compensation & Multi-Tool Recovery Middleware for Frozen VLAs.**

[![CI](https://github.com/chennaiyu/Pi0.5-Agent/actions/workflows/ci.yml/badge.svg)](https://github.com/chennaiyu/Pi0.5-Agent/actions/workflows/ci.yml)
![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-brightgreen)
![Linter: Ruff](https://img.shields.io/badge/lint-ruff-261230)

A modular, zero-retrain runtime infrastructure that wraps **black-box frozen Vision-Language-Action (VLA)** policies (`LeRobot / SmolVLA`, `Pi0.5`, `Pi0`) with decoupled async inference, kinematic safety filtering, conformal risk monitoring, zero-magic-constant ARX disturbance compensation, a 5-tool multimodal recovery agent, and a live web telemetry dashboard (`/dashboard`).

---

## Real RTX 4090D Closed-Loop Demo (LIBERO-Spatial, Zero Cheat Switches)

Under a **persistent actuator drift `(-0.35, +0.30)`** that remains active from `t=0` to episode end (never turned off on trigger), the frozen `lerobot/smolvla_libero` baseline stalls until timeout (**220 steps, FAIL**). Our middleware detects the anomaly via Mondrian Bonferroni conformal arbitration, identifies the drift via multi-lag `ARX(L=3)` system identification, and distills an online affine compensation into the frozen VLA to complete the task in **87 steps (0 VLM calls)**:

![Real RTX 4090D LIBERO-Spatial Side-by-Side Comparison](docs/assets/demo_comparison.gif)

---

## System Architecture

```mermaid
flowchart LR
    Env["Robot / MuJoCo / LIBERO Env<br/>(RGB + Wrist Cam + Proprio)"] -->|"Obs"| CL["Dual-System Closed-Loop Controller<br/>(AsyncChunkExecutor + PhysicsSafetyFilter)"]
    CL -->|"HTTP /v1/vla/act<br/>(Overlapped Prefetch)"| Srv["GPU VLA Runtime Server<br/>SmolVLA / Pi0.5 / Stub"]
    Srv -->|"Single-Mode Action Chunk<br/>+ Multi-Sample Variance"| CL
    Srv -->|"Live SSE / JSON"| Dash["Web Telemetry Dashboard<br/>GET /dashboard"]

    CL -->|"4-Modality Telemetry<br/>(VisDrift, ActVar, 3DRes, ARX)"| Arb["Mondrian Conformal Arbitrator<br/>(Bonferroni / ACI + STAC Baseline)"]
    Arb -->|"Nominal"| CL
    Arb -->|"Risk > q_hat (Attributed)"| RUA["System 2: Tabletop VLM-RUA<br/>5 OpenAI Tools (Det / Qwen2.5-VL-7B)"]

    RUA -->|"1. Dynamics Shift<br/>POST /v1/vla/distill"| Res["Affine Residual Adapter<br/>(Scale + Bias + Gripper Guard)"]
    RUA -->|"2. Regression<br/>POST /v1/vla/feedback"| Res
    RUA -->|"3. Prompt / Long-Horizon"| CL
    Res -.->|"Feedforward Adaptation<br/>(Ep 1 -> Ep K Transfer)"| Srv
```

---

## Key Engineering Modules

| Package / Path | Responsibility | Highlights |
| :--- | :--- | :--- |
| [`src/pi05_agent_runtime`](src/pi05_agent_runtime) | **Decoupled GPU Inference & Execution** | Threaded HTTP/JSON server (`SmolVLA`, `Pi0.5` w/ LeRobot v0.4 pre/post-processors, `Stub`), `AsyncChunkExecutor`, `PhysicsSafetyFilter`, `ResidualActionAdapter` (with safe conformal rollback & gripper protection), `VisualDriftEstimator` (Spatial / DINOv2), and built-in **`/dashboard`** live telemetry UI. |
| [`src/pi05_agent_application`](src/pi05_agent_application) | **Risk Arbitration, System ID & VLM-RUA** | `ConformalArbitrator` (Mondrian Bonferroni / Martingale / ACI), zero-magic-constant `ARXDynamicsObserver` (Ridge OLS impulse response + Mahalanobis innovation + bias-vs-gain model selection), `STACConsistencyDetector` baseline, and 5-tool `TabletopRUAAgent` (`DeterministicTabletopRUAPolicy` + `OpenAIMultimodalVLMToolPolicy`). |
| [`src/pi05_agent_benchmarks`](src/pi05_agent_benchmarks) | **Benchmark Adapters & Metrics** | `LiberoEnvAdapter` (with real MuJoCo `dof_damping` / `body_mass` / `actuator_forcerange` torque-cap shifts), `LiberoProEnvAdapter`, `RoboCasaEnvAdapter`, JSONL logging, LOO calibration plots, and SAFE/STAC-comparable **`AUROC / TPR / Balanced Acc / Detection Timeliness`** tables. |
| [`src/pi05_agent_sim`](src/pi05_agent_sim) | **Custom Robot URDF-to-MuJoCo Loader** | `MjSpec` loader resolving `package://` URIs, `.convex.stl` collision substitution, `implicitfast` integration, joint armature/damping stabilization, and internal self-collision masking (verified on 21-DoF **Linker Hand L20** dexterous hand). |

---

## Verified RTX 4090D Benchmark Summary (160 Episodes, Zero Cheat Switches)

Evaluated on `LIBERO-Spatial` (Tasks 0–4, disjoint calibration `init_states[0..2]` vs. held-out test `init_states[5, 6]`, frozen `lerobot/smolvla_libero`, persistent perturbations never cleared mid-episode; full logs in [docs/research/06_first_real_libero_results.md](docs/research/06_first_real_libero_results.md)):

| Method | Overall SR (%) | `action_bias` (N=10) | `gain_drop 0.28x` (N=10) | Combined `bias+gain` (N=20) | Missed Fail (%) | Avg Steps |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_Pure_VLA_OpenLoop` | 32.5 | 0.0% (0/10) | 0.0% (0/10) | **0.0% (0/20)** | 57.5 | 190.5 |
| `2_Global_Conformal_NoDistill` | 25.0 | 0.0% (0/10) | 0.0% (0/10) | **0.0% (0/20)** | 17.5 | 195.9 |
| `3_Mondrian_Conformal_NoDistill` | 22.5 | 0.0% (0/10) | 0.0% (0/10) | **0.0% (0/20)** | 7.5 | 198.3 |
| **`4_Ours_Mondrian_ARX_Distill`** | **47.5** | **50.0% (5/10)** | **50.0% (5/10)**\* | **50.0% (10/20, +50.0%)** | **2.5** | **174.6** |

> \* **Cross-Episode Zero-Retrain Transfer**: Under persistent `0.28x` gain drop, `4_Ours_Mondrian_ARX_Distill` adapts online during **Ep 1** (`20%` SR, `100%` trigger rate) and transfers the lightweight affine residual to unseen **Ep 2** (`init_state[6]`) at **`80%` SR (`4/5`)** while cutting interrupts to **`40%` (`2/5`)**.

---

## Real-World GPU & Physics Engineering Lessons

Debugging this stack end-to-end on a live RTX 4090D + MuJoCo/LIBERO loop surfaced five concrete production pitfalls fixed directly in the codebase:

1. **Flow-Matching Multimodal Averaging Trap**: Averaging multiple sampled chunks from flow-matching VLAs blurs grasp trajectories and discrete `[-1, +1]` gripper commands, collapsing clean SR from `90%` to `0%`. Fixed in `LeRobotVLAPolicyBackend`: use all $M$ samples strictly for `action_variance` UQ while executing crisp single-mode `chunks[0]`.
2. **Panda 20 Hz Two-Step Control Phase Lag**: Robosuite `OSC_POSE` exhibits ~100 ms (2-step) lag between commanded delta and encoder displacement. Replaced naive 1-step tracking errors with multi-lag zero-intercept `ARX(L=3)` system identification.
3. **PD Controller Masking of Viscous Damping**: Scaling MuJoCo `dof_damping × 25` was mostly overpowered by robosuite's internal PD torque loop (`±87 Nm`), leaving `Pure_VLA` at 70% SR. Added true actuator torque saturation (`actuator_forcerange` scaling, `mujoco_torque_cap`) to model motor brownout faithfully.
4. **LeRobot v0.3 / v0.4 Checkpoint Compatibility**: Added automatic `config.json` unknown-field filtering and `*processor*.safetensors` normalizer loading for v0.3 environments alongside native `make_pre_post_processors` for v0.4+ `PI05Policy`.
5. **Lightweight Dexterous Hand URDF Explosions in MuJoCo**: Finger links in 21-DoF hands (e.g., Linker Hand L20) weigh `<1 g` (`I ~ 2.5e-8 kg·m²`) with dozens of initial STL overlaps at `q=0`, diverging to `NaN` in 3 steps under default Euler stepping. Fixed in `urdf_loader.py` via `mjINT_IMPLICITFAST`, armature/damping stabilization, `.convex.stl` collision substitution, and bitmask self-collision isolation (`max|qacc| < 1e-3`).

---

## Quick Start (Local CPU — Zero GPU Required)

```powershell
# 1. Install dependencies (Python 3.10–3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe mujoco numpy PyYAML imageio imageio-ffmpeg Pillow pytest ruff mypy types-PyYAML

# 2. Run full static checks & unit test suite
.\.venv\Scripts\python.exe -m ruff check src tests scripts
.\.venv\Scripts\python.exe -m mypy
.\.venv\Scripts\python.exe -m pytest -v

# 3. Launch Runtime Server + Live Web Dashboard (http://127.0.0.1:8090/dashboard)
.\.venv\Scripts\python.exe scripts/run_runtime_server.py --backend stub --port 8090

# 4. In a second terminal, run end-to-end evaluation with all baselines & live dashboard telemetry
.\.venv\Scripts\python.exe scripts/run_libero_dual_system.py `
  --dry-run --tasks 2 --cal-init-states 3 --test-init-start 5 --eval-episodes-per-task 2 `
  --max-steps 20 --perturbations "none,action_bias,gain_drop,mujoco_torque_cap,language_paraphrase" `
  --all-paper-baselines
```

### Docker Quick Start

```bash
docker build -t pi05-agent:latest .
docker run --rm -p 8090:8090 pi05-agent:latest
# Open http://127.0.0.1:8090/dashboard
```

### AutoDL RTX 4090D GPU Deployment (`SmolVLA` / `Pi0.5` + `Qwen2.5-VL-7B`)

```bash
# Stage 2: Full 10-task LIBERO-Spatial (n=50 calibration + Placebo/Fixed/STAC baselines)
AUTO_SHUTDOWN=1 bash scripts/autodl_run_stage2_3.sh stage2

# Stage 3a: LIBERO-10 long-horizon + local vLLM Qwen2.5-VL-7B 5-tool RUA
ENABLE_VLM=1 AUTO_SHUTDOWN=1 bash scripts/autodl_run_stage2_3.sh stage3_libero10

# Stage 3b: Cross-backbone validation with frozen Pi0.5 (lerobot/pi05_libero_finetuned, ~10GB VRAM)
AUTO_SHUTDOWN=1 bash scripts/autodl_run_stage2_3.sh stage3_pi05
```

### Custom Robot URDF Integration (e.g., Linker Hand L20)

See [configs/linker_hand_l20.yaml](configs/linker_hand_l20.yaml) for a ready-to-use stability profile (armature, implicitfast, convex collision substitution, self-collision bitmask, and 1D-to-21-DoF grasp synergy mapping).

---

## Related Work & Technical Positioning

This project draws inspiration from and implements engineering baselines comparable to recent 2025–2026 VLA safety and adaptation research:
- **Runtime Failure Detection**: *SAFE* (NeurIPS), *Sentinel / STAC*, *FAIL-Detect*, *Foresight*.
- **Actuation Shift & Test-Time Adaptation**: *ReGround* (2026), *TeAR* (2026), *Retrieve-then-Steer* (2026), *ReCoVLA* (2026).
- **Failure Recovery Benchmarks**: *LIBERO-PRO*, *LIBERO-RECOVER* (`arXiv:2609.05178`).

Its focus is **systems engineering**: unifying decoupled async VLA serving, distribution-free monitoring, online dynamics compensation, multimodal tool recovery, and live telemetry into one reproducible, strictly typed, test-covered runtime stack.

---

See [docs/README.md](docs/README.md) for the AutoDL deployment guide, detailed 4090D experimental logs, and engineering notes.
