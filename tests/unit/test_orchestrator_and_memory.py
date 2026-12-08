from datetime import datetime, timedelta, timezone

from pi05_agent_application.orchestrator import (
    AgentOrchestrator,
    InspectSceneUseCase,
    NavigateToZoneUseCase,
    PickObjectUseCase,
)
from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_application.world_memory import InMemoryWorldModel
from pi05_agent_core.domain import (
    ReasonCode,
    SafetyPolicy,
    SearchCandidate,
    TargetObservation,
    TargetSpec,
    TaskFeedback,
    TaskRequest,
    TaskType,
)
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.color_vision import ColorBlobVisionDetector
from pi05_agent_perception.goal_parser import RuleBasedGoalParser, RuleBasedIntentClassifier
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


class RecordingFeedback:
    def __init__(self) -> None:
        self.items: list[TaskFeedback] = []

    def publish(self, feedback: TaskFeedback) -> None:
        self.items.append(feedback)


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


def test_intent_classifier_routes_all_four_task_types() -> None:
    clf = RuleBasedIntentClassifier()
    assert clf.classify("找红色杯子") is TaskType.FIND_OBJECT
    assert clf.classify("去书房") is TaskType.NAVIGATE_TO_ZONE
    assert clf.classify("go to kitchen") is TaskType.NAVIGATE_TO_ZONE
    assert clf.classify("盘点一下家里有什么东西") is TaskType.INSPECT_SCENE
    assert clf.classify("inspect all rooms") is TaskType.INSPECT_SCENE
    assert clf.classify("帮我拿红色杯子") is TaskType.PICK_OBJECT
    assert clf.classify("pick up the green apple") is TaskType.PICK_OBJECT


def test_world_memory_recalls_fresh_entries_and_expires_stale() -> None:
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    memory = InMemoryWorldModel(clock=lambda: now)
    obs = TargetObservation(
        "obs-1", "apple", 0.95, "map", -2.6, 2.4, 0.8, now, attributes={"color": "green"}
    )
    memory.remember("study_desk", obs)

    recalled = memory.recall(TargetSpec("apple", {"color": "green"}), max_age_s=60.0)
    assert recalled is not None
    assert recalled[0] == "study_desk"

    # Expired after TTL
    old_obs = TargetObservation(
        "obs-old", "cup", 0.9, "map", 2.6, 2.4, 0.8, now - timedelta(seconds=120)
    )
    memory.remember("kitchen_table", old_obs)
    assert memory.recall(TargetSpec("cup"), max_age_s=30.0) is None


def test_mujoco_orchestrator_inspect_memory_navigate_and_pick_safety() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _waypoints()
        parser = RuleBasedGoalParser()
        classifier = RuleBasedIntentClassifier(parser)
        planner = WaypointSearchPlanner(candidates, candidate_zones=zones)
        navigator = MuJoCoNavigationAdapter(world)
        vision = MuJoCoVisionAdapter(
            world,
            ColorBlobVisionDetector(min_pixels=20),
            min_confidence=0.70,
            min_consistent_frames=2,
        )
        manipulation = MuJoCoManipulationAdapter(world)
        memory = InMemoryWorldModel()
        events = RecordingEvents()
        feedback = RecordingFeedback()

        def build_orch(*, allow_manipulation: bool) -> AgentOrchestrator:
            safety = SafetyPolicy(allow_navigation=True, allow_manipulation=allow_manipulation)
            search_uc = SearchObjectUseCase(
                parser,
                planner,
                navigator,
                vision,
                events,
                min_confidence=0.70,
                memory=memory,
                feedback=feedback,
            )
            return AgentOrchestrator(
                intent_classifier=classifier,
                search_use_case=search_uc,
                navigate_use_case=NavigateToZoneUseCase(
                    parser, planner, navigator, events, feedback=feedback, safety=safety
                ),
                inspect_use_case=InspectSceneUseCase(
                    parser,
                    planner,
                    navigator,
                    vision,
                    events,
                    memory=memory,
                    feedback=feedback,
                    min_confidence=0.70,
                ),
                pick_use_case=PickObjectUseCase(
                    search_uc, manipulation, safety, events, feedback=feedback
                ),
                safety=safety,
                enabled_tools=("detector:rgbd", "sim:mujoco"),
            )

        # 1. Phase 1 orchestrator (manipulation disabled)
        orch_safe = build_orch(allow_manipulation=False)
        caps = orch_safe.get_capabilities()
        assert not caps.manipulation_allowed
        assert "pick_object" not in caps.capabilities

        # Safety gate blocks pick deterministically without moving
        blocked = orch_safe.execute(TaskRequest("帮我拿红色杯子"))
        assert not blocked.success
        assert blocked.reason is ReasonCode.CAPABILITY_DISABLED
        assert navigator.visited == []

        # 2. Full apartment inspection populates memory with objects across rooms
        inspect_res = orch_safe.execute(TaskRequest("盘点一下家里有什么东西"))
        assert inspect_res.success
        found_labels = {obs.label for obs in inspect_res.observations}
        assert {"cup", "bottle", "apple", "box", "book"}.issubset(found_labels)
        assert len(memory.snapshot()) >= 5

        # 3. Subsequent search without room hint uses memory to go straight to study_desk!
        navigator.visited.clear()
        fast_find = orch_safe.execute(TaskRequest("find the green apple"))
        assert fast_find.success
        assert navigator.visited == ["study_desk"]
        assert "memory" in fast_find.detail
        assert any(fb.progress == 1.0 for fb in feedback.items)

        # 4. Direct navigation task
        navigator.visited.clear()
        nav_res = orch_safe.execute(TaskRequest("去卧室"))
        assert nav_res.success
        assert navigator.visited == ["bedroom_table"]

        # 5. Cancellation via orchestrator service API
        req_cancel = TaskRequest("找蓝色水瓶")
        accepted, _ = orch_safe.cancel_task(req_cancel.task_id)
        assert accepted
        cancel_res = orch_safe.execute(req_cancel)
        assert not cancel_res.success
        assert cancel_res.reason is ReasonCode.CANCELLED

        # 6. Phase 2 orchestrator (manipulation explicitly enabled) executes pick!
        orch_pick = build_orch(allow_manipulation=True)
        assert "pick_object" in orch_pick.get_capabilities().capabilities
        navigator.visited.clear()
        pick_res = orch_pick.execute(TaskRequest("帮我拿红色杯子"))
        assert pick_res.success
        assert len(manipulation.picked_ids) == 1
    finally:
        world.close()
