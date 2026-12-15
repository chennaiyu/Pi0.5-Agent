from datetime import datetime, timezone

from pi05_agent_application.rua_harness import (
    DeterministicRUAPolicy,
    OpenAICompatibleRUAPolicy,
    RobotToolRegistry,
    RUAAgentRunner,
)
from pi05_agent_application.world_memory import InMemoryWorldModel
from pi05_agent_core.domain import (
    ReasonCode,
    SafetyPolicy,
    SearchCandidate,
    TargetObservation,
    TaskRequest,
    ToolCall,
)
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.color_vision import ColorBlobVisionDetector
from pi05_agent_perception.goal_parser import RuleBasedGoalParser
from pi05_agent_sim.mujoco_adapters import (
    MuJoCoManipulationAdapter,
    MuJoCoNavigationAdapter,
    MuJoCoVisionAdapter,
)
from pi05_agent_sim.mujoco_world import MuJoCoSimWorld


class RecordingEvents:
    def __init__(self) -> None:
        self.items: list[object] = []

    def append(self, event: object) -> None:
        self.items.append(event)


def _waypoints() -> tuple[list[SearchCandidate], dict[str, str]]:
    candidates = [
        SearchCandidate("living_room_table", "map", 1.55, -1.85, -0.50),
        SearchCandidate("kitchen_table", "map", 1.55, 1.85, 0.50),
        SearchCandidate("study_desk", "map", -1.55, 1.85, 2.64),
        SearchCandidate("bedroom_table", "map", -1.55, -1.85, -2.64),
    ]
    zones = {
        "living_room_table": "living_room",
        "kitchen_table": "kitchen",
        "study_desk": "study",
        "bedroom_table": "bedroom",
    }
    return candidates, zones


def test_openai_tool_schema_and_safety_gating() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _waypoints()
        registry = RobotToolRegistry(
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=MuJoCoNavigationAdapter(world),
            vision=MuJoCoVisionAdapter(world, ColorBlobVisionDetector(min_pixels=20)),
            memory=InMemoryWorldModel(),
            manipulation=MuJoCoManipulationAdapter(world),
            safety=SafetyPolicy(allow_navigation=True, allow_manipulation=False),
        )

        # OpenAI function-calling export format
        exported = [spec.to_openai_tool() for spec in registry.tool_specs]
        names = {item["function"]["name"] for item in exported}
        assert {"list_zones", "memory_query", "memory_invalidate", "nav_goto", "vision_scan", "manip_pick"} <= names

        # Unknown tool rejected
        bad = registry.execute(ToolCall("c1", "rm_rf", {}), timeout_s=5.0)
        assert not bad.success
        assert "unknown tool" in bad.error

        # Manipulation blocked by SafetyPolicy
        blocked = registry.execute(
            ToolCall("c2", "manip_pick", {"observation_id": "obs-1"}), timeout_s=5.0
        )
        assert not blocked.success
        assert blocked.output.get("reason_code") == ReasonCode.CAPABILITY_DISABLED.value
    finally:
        world.close()


def test_openai_rua_policy_parses_tool_calls_and_terminal_json() -> None:
    tool_decision = OpenAICompatibleRUAPolicy._parse_message(
        {
            "content": "Checking memory for cup.",
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "memory_query", "arguments": '{"label": "cup", "color": "red"}'},
                }
            ],
        }
    )
    assert not tool_decision.finish
    assert tool_decision.tool_call is not None
    assert tool_decision.tool_call.name == "memory_query"
    assert tool_decision.tool_call.arguments["color"] == "red"

    done_decision = OpenAICompatibleRUAPolicy._parse_message(
        {"content": '{"success": true, "reason": "SUCCESS", "detail": "found cup"}'}
    )
    assert done_decision.finish
    assert done_decision.success
    assert done_decision.reason is ReasonCode.SUCCESS


def test_rua_handles_stale_memory_invalidation_and_recovery_in_mujoco() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _waypoints()
        memory = InMemoryWorldModel()
        # Inject stale/incorrect memory claiming the red cup is in bedroom_table
        memory.remember(
            "bedroom_table",
            TargetObservation(
                "obs-stale",
                "cup",
                0.95,
                "map",
                -2.6,
                -2.4,
                0.8,
                datetime.now(timezone.utc),
                attributes={"color": "red"},
            ),
        )

        navigator = MuJoCoNavigationAdapter(world)
        registry = RobotToolRegistry(
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20, enable_shape_filter=True),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            memory=memory,
            manipulation=MuJoCoManipulationAdapter(world),
            safety=SafetyPolicy(allow_navigation=True, allow_manipulation=False),
            min_confidence=0.70,
        )
        policy = OpenAICompatibleRUAPolicy(
            fallback=DeterministicRUAPolicy(RuleBasedGoalParser()),
            api_key="",  # Tests deterministic fallback
        )
        runner = RUAAgentRunner(
            registry=registry,
            policy=policy,
            events=RecordingEvents(),
            max_steps=20,
        )

        run_res = runner.run(TaskRequest("找红色杯子"))

        assert run_res.task_result.success
        assert run_res.metrics.memory_hits == 1
        assert run_res.metrics.memory_invalidations == 1
        assert run_res.metrics.recoveries >= 1
        # Must visit bedroom_table first (stale memory), invalidate it, reject living_room red book, find kitchen cup
        assert navigator.visited[0] == "bedroom_table"
        assert navigator.visited[-1] == "kitchen_table"
        # Fresh memory now points to kitchen_table!
        recalled = memory.recall(RuleBasedGoalParser().parse("红杯子"), max_age_s=60.0)
        assert recalled is not None
        assert recalled[0] == "kitchen_table"
    finally:
        world.close()


def test_rua_executes_multi_step_compound_goal_in_mujoco() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _waypoints()
        memory = InMemoryWorldModel()
        navigator = MuJoCoNavigationAdapter(world)
        registry = RobotToolRegistry(
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            memory=memory,
            manipulation=MuJoCoManipulationAdapter(world),
            safety=SafetyPolicy(allow_navigation=True, allow_manipulation=True),
            min_confidence=0.70,
        )
        runner = RUAAgentRunner(
            registry=registry,
            policy=DeterministicRUAPolicy(RuleBasedGoalParser()),
            events=RecordingEvents(),
            max_steps=28,
        )

        run_res = runner.run(TaskRequest("去厨房找红色杯子，然后去书房把绿苹果抓起来"))

        assert run_res.task_result.success
        assert navigator.visited == ["kitchen_table", "study_desk"]
        labels = {obs.label for obs in run_res.task_result.observations}
        assert {"cup", "apple"} <= labels
        assert any(
            step.tool_call is not None and step.tool_call.name == "manip_pick"
            for step in run_res.trace
        )
    finally:
        world.close()
