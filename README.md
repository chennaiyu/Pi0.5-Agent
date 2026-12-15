# pi05_agent

ROS 2 + pi0.5 robot autonomy baseline for a mobile dual-arm robot. Phase 1 focuses on natural-language goal interpretation, visual search, navigation exploration, and observable recovery. Manipulation is intentionally isolated for a later phase.

## Target baseline

- ROS 2 Humble or Jazzy; Ubuntu 22.04/24.04 according to the selected distribution.
- Simulation first with MuJoCo (local closed-loop visual search) or Gazebo Harmonic/Ignition-compatible adapters, then hardware deployment.
- Python orchestration and typed ROS 2 interfaces; hardware-specific drivers remain replaceable.
- Local pi0.5 inference through an adapter. Training/fine-tuning is off the critical runtime path.

## Quick start: Local MuJoCo closed-loop simulation (Windows/Linux, no GPU required)

```bash
# 1. Create environment & install simulation + test dependencies
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe mujoco numpy PyYAML imageio imageio-ffmpeg Pillow pytest ruff mypy types-PyYAML

# 2. Run unit + MuJoCo closed-loop tests
.venv/Scripts/python.exe -m pytest -v

# 3. Run RUA ReAct multi-step demo (default) and save side-by-side video
.venv/Scripts/python.exe scripts/run_mujoco_demo.py --mode rua --goal "去厨房找红色杯子，然后去书房把绿苹果抓起来" --allow-manipulation --record output/rua_demo.mp4

# 4. Or launch interactive 3D MuJoCo viewer with persistent dynamic memory
.venv/Scripts/python.exe scripts/run_mujoco_demo.py --interactive --viewer --allow-manipulation
```

Optional LLM/VLM adapters: set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`) then pass `--use-llm` and/or `--use-vlm`. If unconfigured or unreachable, the agent deterministically falls back to the local rule-based parser/policy and RGB-D 3D detector.

See [docs/README.md](docs/README.md) for the complete index of architecture, engineering standards, RUA/VLA research roadmap, literature review, and study notes.
