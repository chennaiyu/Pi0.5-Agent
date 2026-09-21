# pi05_agent

ROS 2 + pi0.5 robot autonomy baseline for a mobile dual-arm robot. Phase 1 focuses on natural-language goal interpretation, visual search, navigation exploration, and observable recovery. Manipulation is intentionally isolated for a later phase.

## Target baseline

- ROS 2 Humble or Jazzy; Ubuntu 22.04/24.04 according to the selected distribution.
- Simulation first with Gazebo Harmonic/Ignition-compatible adapters, then hardware deployment.
- Python orchestration and typed ROS 2 interfaces; hardware-specific drivers remain replaceable.
- Local pi0.5 inference through an adapter. Training/fine-tuning is off the critical runtime path.

See `docs/` for requirements, architecture, interface contracts, decisions, and delivery plan.
