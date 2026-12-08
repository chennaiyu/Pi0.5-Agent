import math

from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_core.domain import ReasonCode, SearchCandidate, TaskRequest
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.color_vision import ColorBlobVisionDetector
from pi05_agent_perception.goal_parser import RuleBasedGoalParser
from pi05_agent_sim.mujoco_adapters import MuJoCoNavigationAdapter, MuJoCoVisionAdapter
from pi05_agent_sim.mujoco_world import MuJoCoSimWorld


class RecordingEvents:
    def __init__(self) -> None:
        self.items: list[object] = []

    def append(self, event: object) -> None:
        self.items.append(event)


def _apartment_waypoints() -> tuple[list[SearchCandidate], dict[str, str]]:
    # Put living_room FIRST so searching for red cup without hint must reject red_book distractor!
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


def test_mujoco_finds_red_cup_with_location_hint() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _apartment_waypoints()
        navigator = MuJoCoNavigationAdapter(world)
        use_case = SearchObjectUseCase(
            parser=RuleBasedGoalParser(),
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            events=RecordingEvents(),
            min_confidence=0.70,
        )
        result = use_case.execute(TaskRequest("去厨房找红色杯子"))

        assert result.success
        assert result.reason is ReasonCode.SUCCESS
        assert navigator.visited == ["kitchen_table"]
        obs = result.observations[0]
        assert obs.attributes.get("confirmed_frames") == "2"
        # True red_cup position in apartment_scene.xml is (2.65, 2.45, 0.79)
        error_m = math.sqrt((obs.x - 2.65) ** 2 + (obs.y - 2.45) ** 2 + (obs.z - 0.79) ** 2)
        assert error_m < 0.30, f"3D localization error too high: {error_m:.3f}m ({obs})"
    finally:
        world.close()


def test_mujoco_rejects_red_book_distractor_and_finds_red_cup() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _apartment_waypoints()
        navigator = MuJoCoNavigationAdapter(world)
        use_case = SearchObjectUseCase(
            parser=RuleBasedGoalParser(),
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20, enable_shape_filter=True),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            events=RecordingEvents(),
            min_confidence=0.70,
        )
        # No room hint: robot visits living_room_table first (sees flat red_book), must reject it
        # and continue to kitchen_table to verify the real red_cup!
        result = use_case.execute(TaskRequest("find the red cup"))

        assert result.success
        assert navigator.visited == ["living_room_table", "kitchen_table"]
        obs = result.observations[0]
        error_m = math.sqrt((obs.x - 2.65) ** 2 + (obs.y - 2.45) ** 2 + (obs.z - 0.79) ** 2)
        assert error_m < 0.30, f"Expected kitchen red_cup, got {obs}"
    finally:
        world.close()


def test_mujoco_explores_rooms_to_find_green_apple_without_hint() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _apartment_waypoints()
        navigator = MuJoCoNavigationAdapter(world)
        use_case = SearchObjectUseCase(
            parser=RuleBasedGoalParser(),
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            events=RecordingEvents(),
            min_confidence=0.70,
        )
        result = use_case.execute(TaskRequest("find the green apple"))

        assert result.success
        assert navigator.visited[-1] == "study_desk"
        assert len(navigator.visited) == 3
        obs = result.observations[0]
        error_m = math.sqrt((obs.x - (-2.65)) ** 2 + (obs.y - 2.45) ** 2 + (obs.z - 0.785) ** 2)
        assert error_m < 0.30, f"3D localization error too high: {error_m:.3f}m ({obs})"
    finally:
        world.close()


def test_mujoco_returns_not_found_for_absent_object() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _apartment_waypoints()
        navigator = MuJoCoNavigationAdapter(world)
        use_case = SearchObjectUseCase(
            parser=RuleBasedGoalParser(),
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20),
                min_confidence=0.75,
                min_consistent_frames=2,
            ),
            events=RecordingEvents(),
            min_confidence=0.75,
        )
        result = use_case.execute(TaskRequest("find the orange book"))

        assert not result.success
        assert result.reason is ReasonCode.TARGET_NOT_FOUND
        assert len(navigator.visited) == 4
    finally:
        world.close()
