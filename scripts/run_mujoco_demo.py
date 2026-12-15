from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for pkg in (
    "pi05_agent_core",
    "pi05_agent_application",
    "pi05_agent_navigation",
    "pi05_agent_perception",
    "pi05_agent_runtime",
    "pi05_agent_sim",
):
    pkg_dir = str(REPO_ROOT / "src" / pkg)
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)

from pi05_agent_application.orchestrator import (
    AgentOrchestrator,
    InspectSceneUseCase,
    NavigateToZoneUseCase,
    PickObjectUseCase,
)
from pi05_agent_application.rua_harness import (
    DeterministicRUAPolicy,
    OpenAICompatibleRUAPolicy,
    RobotToolRegistry,
    RUAAgentRunner,
)
from pi05_agent_application.scene_graph import DynamicSceneGraph
from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_application.skill_registry import SkillRegistry
from pi05_agent_core.domain import (
    SafetyPolicy,
    SearchCandidate,
    TaskEvent,
    TaskFeedback,
    TaskRequest,
)
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.color_vision import ColorBlobVisionDetector, FrameDetector
from pi05_agent_perception.goal_parser import (
    OpenAICompatibleGoalParser,
    RuleBasedGoalParser,
    RuleBasedIntentClassifier,
)
from pi05_agent_perception.open_vocab_detectors import (
    OpenAICompatibleVLMDetector,
    UltralyticsYOLOWorldDetector,
)
from pi05_agent_perception.temporal_verifier import TemporalConsistencyVerifier
from pi05_agent_runtime.client import RemoteRuntimeClient, RemoteVLASkillAdapter
from pi05_agent_sim.mujoco_adapters import (
    MuJoCoManipulationAdapter,
    MuJoCoNavigationAdapter,
    MuJoCoPickSkill,
    MuJoCoPlaceSkill,
    MuJoCoVisionAdapter,
)
from pi05_agent_sim.mujoco_world import MuJoCoSimWorld


class ConsoleAuditSink:
    """Structured event sink logging task_id, state, and detail."""

    def __init__(self) -> None:
        self.events: list[TaskEvent] = []

    def append(self, event: object) -> None:
        if isinstance(event, TaskEvent):
            self.events.append(event)
            ts = event.at.strftime("%H:%M:%S")
            detail = f" | detail={event.detail}" if event.detail else ""
            print(f"[{ts}] task_id={event.task_id[:8]} state={event.state.value:<15}{detail}")


class ConsoleFeedbackSink:
    """Progress feedback sink aligned with ROS 2 Action Feedback."""

    def __init__(self, *, verbose: bool = False) -> None:
        self.items: list[TaskFeedback] = []
        self._verbose = verbose

    def publish(self, feedback: TaskFeedback) -> None:
        self.items.append(feedback)
        if self._verbose:
            pct = round(feedback.progress * 100)
            loc = f" loc={feedback.current_location}" if feedback.current_location else ""
            print(f"  [feedback] {pct:3d}% state={feedback.state.value}{loc} {feedback.detail}")


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Invalid YAML config: {config_path}")
    return data


def build_candidates(cfg: dict[str, Any]) -> tuple[list[SearchCandidate], dict[str, str]]:
    world_frame = str(cfg.get("world_frame", "map"))
    candidates: list[SearchCandidate] = []
    zones: dict[str, str] = {}
    for wp in cfg.get("waypoints", []):
        cid = str(wp["candidate_id"])
        candidates.append(
            SearchCandidate(
                candidate_id=cid,
                frame_id=world_frame,
                x=float(wp["x"]),
                y=float(wp["y"]),
                yaw=float(wp["yaw"]),
            )
        )
        if "zone" in wp:
            zones[cid] = str(wp["zone"])
    return candidates, zones


def build_detector(mode: str, perc_cfg: dict[str, Any]) -> FrameDetector:
    rgbd_detector = ColorBlobVisionDetector(
        enable_shape_filter=bool(perc_cfg.get("enable_shape_filter", True)),
        min_pixels=int(perc_cfg.get("min_pixels", 70)),
        max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
    )
    if mode == "rgbd":
        return rgbd_detector
    if mode == "vlm":
        return OpenAICompatibleVLMDetector(
            model=str(perc_cfg.get("vlm_model", "gpt-4o-mini")),
            max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
            fallback=rgbd_detector,
        )
    if mode == "yolo":
        return UltralyticsYOLOWorldDetector(
            model_name=str(perc_cfg.get("yolo_model", "yolov8s-worldv2.pt")),
            max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
            fallback=rgbd_detector,
        )
    raise ValueError(f"Unsupported detector mode: {mode}")


def print_orchestrator_result(
    orchestrator: AgentOrchestrator,
    goal: str,
    timeout_s: float,
    navigator: MuJoCoNavigationAdapter,
) -> bool:
    navigator.visited.clear()
    request = TaskRequest(natural_language_goal=goal, timeout_s=timeout_s)
    result = orchestrator.execute(request)

    print("\n=== Task Result ===")
    print(f"success={result.success} reason={result.reason.value} detail={result.detail}")
    print(f"visited_waypoints={navigator.visited}")
    for obs in result.observations:
        print(
            f"  observation={obs.observation_id} label={obs.label} "
            f"conf={obs.confidence:.3f} pos=({obs.x:.2f}, {obs.y:.2f}, {obs.z:.2f}) "
            f"frame={obs.frame_id} attrs={dict(obs.attributes)}"
        )
    return result.success


def print_rua_result(
    runner: RUAAgentRunner,
    goal: str,
    timeout_s: float,
    navigator: MuJoCoNavigationAdapter,
) -> bool:
    navigator.visited.clear()
    request = TaskRequest(natural_language_goal=goal, timeout_s=timeout_s)
    run_res = runner.run(request)
    res = run_res.task_result

    print("\n=== RUA ReAct Trace ===")
    for step in run_res.trace:
        print(f"  Step {step.step_index:02d} | Thought: {step.thought}")
        if step.tool_call is not None:
            print(f"           | Call   : {step.tool_call.name}({dict(step.tool_call.arguments)})")
        if step.tool_result is not None:
            print(
                f"           | Result : ok={step.tool_result.success} "
                f"({step.tool_result.latency_ms:.1f}ms) {dict(step.tool_result.output)}"
            )

    print("\n=== RUA Task Result & Metrics ===")
    print(f"success={res.success} reason={res.reason.value} detail={res.detail}")
    print(f"visited_waypoints={navigator.visited}")
    m = run_res.metrics
    print(
        f"metrics: steps={m.total_steps} tool_calls={m.tool_calls} policy_calls={m.policy_calls} "
        f"latency_ms={m.total_latency_ms:.1f} memory_hits={m.memory_hits} "
        f"memory_invalidations={m.memory_invalidations} recoveries={m.recoveries}"
    )
    return res.success


def main() -> int:
    parser_cli = argparse.ArgumentParser(
        description="Run pi05_agent multi-task or RUA tool-calling autonomy in MuJoCo."
    )
    parser_cli.add_argument(
        "--goal",
        type=str,
        default="找红色杯子",
        help="Natural language instruction (single or multi-step compound goal).",
    )
    parser_cli.add_argument(
        "--mode",
        type=str,
        choices=["rua", "orchestrator"],
        default="rua",
        help="Execution engine: 'rua' (ReAct tool-calling harness) or 'orchestrator' (typed use cases).",
    )
    parser_cli.add_argument(
        "--max-steps",
        type=int,
        default=24,
        help="Maximum ReAct steps in RUA mode.",
    )
    parser_cli.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "mujoco_sim.yaml",
        help="Path to MuJoCo simulation YAML config.",
    )
    parser_cli.add_argument(
        "--detector",
        type=str,
        choices=["rgbd", "vlm", "yolo"],
        default=None,
        help="Perception detector backend: rgbd (3D shape+color), vlm, or yolo (YOLO-World).",
    )
    parser_cli.add_argument(
        "--allow-manipulation",
        action="store_true",
        help="Enable Phase 2 simulation manipulation (disabled by default per safety policy).",
    )
    parser_cli.add_argument(
        "--interactive",
        action="store_true",
        help="Run interactive multi-turn session with persistent spatial WorldMemory.",
    )
    parser_cli.add_argument(
        "--show-capabilities",
        action="store_true",
        help="Print runtime AgentCapabilities / RUA Tool Specs and exit.",
    )
    parser_cli.add_argument(
        "--show-feedback",
        action="store_true",
        help="Print real-time TaskFeedback progress percentage updates.",
    )
    parser_cli.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Optional output video path (e.g. output/search_demo.mp4).",
    )
    parser_cli.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Optional output PNG snapshot path of the verified detection frame.",
    )
    parser_cli.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive 3D MuJoCo viewer window during execution.",
    )
    parser_cli.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable OpenAI-compatible LLM policy/parser (requires OPENAI_API_KEY; falls back safely).",
    )
    parser_cli.add_argument(
        "--use-vlm",
        action="store_true",
        help="Enable VLM secondary verification on top of primary detector.",
    )
    parser_cli.add_argument(
        "--runtime-url",
        type=str,
        default=None,
        help="Optional remote GPU inference server URL (e.g. http://127.0.0.1:8090) for VLA pick skill.",
    )
    args = parser_cli.parse_args()

    cfg = load_config(args.config)
    cam_cfg = cfg.get("camera", {})
    robot_cfg = cfg.get("robot", {})
    search_cfg = cfg.get("search", {})
    perc_cfg = cfg.get("perception", {})

    candidates, zones = build_candidates(cfg)
    planner = WaypointSearchPlanner(
        candidates,
        candidate_zones=zones,
        max_candidates=int(search_cfg.get("max_candidates", 10)),
    )

    rule_parser = RuleBasedGoalParser()
    goal_parser = (
        OpenAICompatibleGoalParser(
            model=str(perc_cfg.get("llm_model", "gpt-4o-mini")),
            fallback=rule_parser,
        )
        if args.use_llm
        else rule_parser
    )
    classifier = RuleBasedIntentClassifier(rule_parser)

    detector_mode = args.detector or str(perc_cfg.get("detector", "rgbd"))
    detector = build_detector(detector_mode, perc_cfg)
    vlm_verifier = (
        OpenAICompatibleVLMDetector(model=str(perc_cfg.get("vlm_model", "gpt-4o-mini")))
        if args.use_vlm
        else None
    )

    min_confidence = float(search_cfg.get("min_confidence", 0.75))
    safety = SafetyPolicy(
        allow_navigation=True,
        allow_manipulation=args.allow_manipulation,
        max_linear_speed_mps=float(robot_cfg.get("max_linear_speed_mps", 0.90)),
        max_angular_speed_rps=float(robot_cfg.get("max_angular_speed_rps", 1.80)),
    )

    world = MuJoCoSimWorld(
        image_width=int(cam_cfg.get("width", 320)),
        image_height=int(cam_cfg.get("height", 240)),
        world_frame=str(cfg.get("world_frame", "map")),
        max_linear_speed_mps=safety.max_linear_speed_mps,
        max_angular_speed_rps=safety.max_angular_speed_rps,
        record_frames=args.record is not None,
        enable_viewer=args.viewer,
    )

    try:
        navigator = MuJoCoNavigationAdapter(world)
        verifier = TemporalConsistencyVerifier(
            min_consistent_frames=int(search_cfg.get("min_consistent_frames", 2)),
            min_confidence=min_confidence,
            max_position_drift_m=float(search_cfg.get("max_position_drift_m", 0.25)),
        )
        vision = MuJoCoVisionAdapter(
            world,
            detector,
            vlm_verifier=vlm_verifier,
            temporal_verifier=verifier,
            scan_pan_angles=tuple(
                float(a) for a in cam_cfg.get("scan_pan_angles", [0.0, -0.35, 0.35])
            ),
            min_confidence=min_confidence,
        )
        manipulation = MuJoCoManipulationAdapter(world)
        memory = DynamicSceneGraph()
        events = ConsoleAuditSink()
        feedback = ConsoleFeedbackSink(verbose=args.show_feedback)

        skills = SkillRegistry(scene_graph=memory, safety=safety)
        local_pick = MuJoCoPickSkill(manipulation, memory)
        if args.runtime_url:
            remote_client = RemoteRuntimeClient(args.runtime_url)
            skills.register(
                RemoteVLASkillAdapter(
                    client=remote_client,
                    skill_name="pick",
                    image_provider=lambda: world.capture_head_frame().rgb,
                    fallback_skill=local_pick,
                )
            )
        else:
            skills.register(local_pick)
        skills.register(MuJoCoPlaceSkill(world))

        registry = RobotToolRegistry(
            planner=planner,
            navigator=navigator,
            vision=vision,
            memory=memory,
            manipulation=manipulation,
            skill_registry=skills,
            safety=safety,
            min_confidence=min_confidence,
        )
        det_policy = DeterministicRUAPolicy(rule_parser)
        rua_policy = (
            OpenAICompatibleRUAPolicy(
                fallback=det_policy,
                model=str(perc_cfg.get("llm_model", "gpt-4o-mini")),
            )
            if args.use_llm
            else det_policy
        )
        rua_runner = RUAAgentRunner(
            registry=registry,
            policy=rua_policy,
            events=events,
            feedback=feedback,
            max_steps=args.max_steps,
        )

        search_uc = SearchObjectUseCase(
            parser=goal_parser,
            planner=planner,
            navigator=navigator,
            vision=vision,
            events=events,
            min_confidence=min_confidence,
            max_navigation_attempts=int(search_cfg.get("max_navigation_attempts", 2)),
            memory=memory,
            feedback=feedback,
            memory_ttl_s=safety.memory_ttl_s,
        )
        orchestrator = AgentOrchestrator(
            intent_classifier=classifier,
            search_use_case=search_uc,
            navigate_use_case=NavigateToZoneUseCase(
                parser=goal_parser,
                planner=planner,
                navigator=navigator,
                events=events,
                feedback=feedback,
                safety=safety,
            ),
            inspect_use_case=InspectSceneUseCase(
                parser=goal_parser,
                planner=planner,
                navigator=navigator,
                vision=vision,
                events=events,
                memory=memory,
                feedback=feedback,
                min_confidence=min_confidence,
            ),
            pick_use_case=PickObjectUseCase(
                search_use_case=search_uc,
                manipulation=manipulation,
                safety=safety,
                events=events,
                feedback=feedback,
            ),
            safety=safety,
            enabled_tools=(f"detector:{detector_mode}", "sim:mujoco", "memory:dynamic_3d"),
        )

        if args.show_capabilities:
            print("=== RUA Harness Capabilities ===")
            print(registry.get_capabilities())
            print("\nExposed JSON-Schema Tools:")
            for spec in registry.tool_specs:
                print(f"  - {spec.name}: {spec.description}")
            return 0

        timeout_s = float(search_cfg.get("timeout_s", 120.0))

        if args.interactive:
            print(f"=== pi05_agent Interactive Session (mode={args.mode}) ===")
            print("Commands: natural language goal | 'memory' | 'capabilities' | 'quit'")
            while True:
                try:
                    line = input("\nGoal> ").strip()
                except EOFError:
                    break
                if not line or line.lower() in {"quit", "exit", "q"}:
                    break
                if line.lower() == "capabilities":
                    print(registry.get_capabilities())
                    continue
                if line.lower() == "memory":
                    snap_mem = memory.snapshot()
                    print(f"Stored objects ({len(snap_mem)}):")
                    for zone, obs in snap_mem:
                        decayed = memory.decayed_confidence(obs)
                        print(
                            f"  - [{zone}] {obs.label} conf={obs.confidence:.2f} "
                            f"(decayed={decayed:.2f}) pos=({obs.x:.2f},{obs.y:.2f},{obs.z:.2f})"
                        )
                    continue
                if args.mode == "rua":
                    print_rua_result(rua_runner, line, timeout_s, navigator)
                else:
                    print_orchestrator_result(orchestrator, line, timeout_s, navigator)
            ok = True
        else:
            print(
                f"=== pi05_agent Demo (mode={args.mode}, detector={detector_mode}, "
                f"allow_manipulation={safety.allow_manipulation}) ==="
            )
            print(f"Goal: {args.goal}")
            if args.mode == "rua":
                ok = print_rua_result(rua_runner, args.goal, timeout_s, navigator)
            else:
                ok = print_orchestrator_result(orchestrator, args.goal, timeout_s, navigator)

        if args.record is not None:
            saved = world.save_video(args.record)
            print(f"\nSaved simulation video to: {saved.resolve()}")
        if args.snapshot is not None:
            snap = world.save_snapshot(args.snapshot)
            print(f"Saved annotated snapshot to: {snap.resolve()}")
        return 0 if ok else 1
    finally:
        world.close()


if __name__ == "__main__":
    raise SystemExit(main())
