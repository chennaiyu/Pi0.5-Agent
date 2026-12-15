from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pi05_agent_application.orchestrator import (
    AgentOrchestrator,
    InspectSceneUseCase,
    NavigateToZoneUseCase,
    PickObjectUseCase,
)
from pi05_agent_application.rua_policies import DeterministicRUAPolicy, OpenAICompatibleRUAPolicy
from pi05_agent_application.rua_runner import RUAAgentRunner
from pi05_agent_application.rua_tools import RobotToolRegistry
from pi05_agent_application.scene_graph import DynamicSceneGraph
from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_application.skill_registry import SkillRegistry
from pi05_agent_core.domain import SafetyPolicy, SearchCandidate
from pi05_agent_core.ports import EventSink, FeedbackSink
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

from .mujoco_adapters import MuJoCoNavigationAdapter, MuJoCoVisionAdapter
from .mujoco_skills import MuJoCoManipulationAdapter, MuJoCoPickSkill, MuJoCoPlaceSkill
from .mujoco_world import MuJoCoSimWorld


@dataclass
class MuJoCoSession:
    """Wired MuJoCo simulation session bundling world, RUA runner, orchestrator, and memory."""

    world: MuJoCoSimWorld
    navigator: MuJoCoNavigationAdapter
    scene_graph: DynamicSceneGraph
    registry: RobotToolRegistry
    rua_runner: RUAAgentRunner
    orchestrator: AgentOrchestrator
    detector_mode: str
    safety: SafetyPolicy
    default_timeout_s: float

    def close(self) -> None:
        self.world.close()


def load_yaml_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Invalid YAML config: {config_path}")
    return data


def build_candidates_from_config(
    cfg: dict[str, Any],
) -> tuple[list[SearchCandidate], dict[str, str]]:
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


def build_frame_detector(mode: str, perc_cfg: dict[str, Any]) -> FrameDetector:
    rgbd = ColorBlobVisionDetector(
        enable_shape_filter=bool(perc_cfg.get("enable_shape_filter", True)),
        min_pixels=int(perc_cfg.get("min_pixels", 70)),
        max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
    )
    if mode == "rgbd":
        return rgbd
    if mode == "vlm":
        return OpenAICompatibleVLMDetector(
            model=str(perc_cfg.get("vlm_model", "gpt-4o-mini")),
            max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
            fallback=rgbd,
        )
    if mode == "yolo":
        return UltralyticsYOLOWorldDetector(
            model_name=str(perc_cfg.get("yolo_model", "yolov8s-worldv2.pt")),
            max_range_m=float(perc_cfg.get("max_range_m", 3.2)),
            fallback=rgbd,
        )
    raise ValueError(f"Unsupported detector mode: {mode}")


def build_mujoco_session(
    config_path: Path,
    *,
    events: EventSink,
    feedback: FeedbackSink | None = None,
    detector_override: str | None = None,
    allow_manipulation: bool = False,
    use_llm: bool = False,
    use_vlm: bool = False,
    runtime_url: str | None = None,
    max_steps: int = 24,
    record_frames: bool = False,
    enable_viewer: bool = False,
) -> MuJoCoSession:
    """Composition root wiring MuJoCo physics, perception, scene graph, skills, and RUA runner."""
    cfg = load_yaml_config(config_path)
    cam_cfg = cfg.get("camera", {})
    robot_cfg = cfg.get("robot", {})
    search_cfg = cfg.get("search", {})
    perc_cfg = cfg.get("perception", {})

    candidates, zones = build_candidates_from_config(cfg)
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
        if use_llm
        else rule_parser
    )

    detector_mode = detector_override or str(perc_cfg.get("detector", "rgbd"))
    detector = build_frame_detector(detector_mode, perc_cfg)
    vlm_verifier = (
        OpenAICompatibleVLMDetector(model=str(perc_cfg.get("vlm_model", "gpt-4o-mini")))
        if use_vlm
        else None
    )

    min_confidence = float(search_cfg.get("min_confidence", 0.75))
    safety = SafetyPolicy(
        allow_navigation=True,
        allow_manipulation=allow_manipulation,
        max_linear_speed_mps=float(robot_cfg.get("max_linear_speed_mps", 0.90)),
        max_angular_speed_rps=float(robot_cfg.get("max_angular_speed_rps", 1.80)),
    )

    world = MuJoCoSimWorld(
        image_width=int(cam_cfg.get("width", 320)),
        image_height=int(cam_cfg.get("height", 240)),
        world_frame=str(cfg.get("world_frame", "map")),
        max_linear_speed_mps=safety.max_linear_speed_mps,
        max_angular_speed_rps=safety.max_angular_speed_rps,
        record_frames=record_frames,
        enable_viewer=enable_viewer,
    )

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
    scene_graph = DynamicSceneGraph()

    skills = SkillRegistry(scene_graph=scene_graph, safety=safety)
    local_pick = MuJoCoPickSkill(manipulation, scene_graph)
    if runtime_url:
        skills.register(
            RemoteVLASkillAdapter(
                client=RemoteRuntimeClient(runtime_url),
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
        memory=scene_graph,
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
        if use_llm
        else det_policy
    )
    rua_runner = RUAAgentRunner(
        registry=registry,
        policy=rua_policy,
        events=events,
        feedback=feedback,
        max_steps=max_steps,
    )

    search_uc = SearchObjectUseCase(
        parser=goal_parser,
        planner=planner,
        navigator=navigator,
        vision=vision,
        events=events,
        min_confidence=min_confidence,
        max_navigation_attempts=int(search_cfg.get("max_navigation_attempts", 2)),
        memory=scene_graph,
        feedback=feedback,
        memory_ttl_s=safety.memory_ttl_s,
    )
    orchestrator = AgentOrchestrator(
        intent_classifier=RuleBasedIntentClassifier(rule_parser),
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
            memory=scene_graph,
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
        enabled_tools=(f"detector:{detector_mode}", "sim:mujoco", "memory:dynamic_scene_graph"),
    )

    return MuJoCoSession(
        world=world,
        navigator=navigator,
        scene_graph=scene_graph,
        registry=registry,
        rua_runner=rua_runner,
        orchestrator=orchestrator,
        detector_mode=detector_mode,
        safety=safety,
        default_timeout_s=float(search_cfg.get("timeout_s", 120.0)),
    )
