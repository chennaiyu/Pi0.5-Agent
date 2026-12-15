from pathlib import Path

from pi05_agent_application.rua_harness import (
    DeterministicRUAPolicy,
    RobotToolRegistry,
    RUAAgentRunner,
)
from pi05_agent_application.scene_graph import DynamicSceneGraph
from pi05_agent_application.skill_registry import SkillRegistry
from pi05_agent_core.domain import (
    ReasonCode,
    RelationType,
    SafetyPolicy,
    SearchCandidate,
    TaskRequest,
)
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.color_vision import ColorBlobVisionDetector
from pi05_agent_perception.goal_parser import RuleBasedGoalParser
from pi05_agent_runtime.client import RemoteRuntimeClient, RemoteVLASkillAdapter
from pi05_agent_runtime.protocol import VLAActionRequest
from pi05_agent_runtime.server import RuntimeInferenceServer, StubVLAPolicyBackend
from pi05_agent_sim.mujoco_adapters import (
    MuJoCoManipulationAdapter,
    MuJoCoNavigationAdapter,
    MuJoCoPickSkill,
    MuJoCoPlaceSkill,
    MuJoCoVisionAdapter,
)
from pi05_agent_sim.mujoco_world import MuJoCoSimWorld
from pi05_agent_sim.urdf_loader import (
    load_urdf_to_mujoco,
    preprocess_urdf_xml,
    sample_arm_urdf_path,
)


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


def test_cross_room_pick_and_place_updates_scene_graph_and_physics() -> None:
    world = MuJoCoSimWorld(image_width=160, image_height=120)
    try:
        candidates, zones = _waypoints()
        scene_graph = DynamicSceneGraph()
        safety = SafetyPolicy(allow_navigation=True, allow_manipulation=True)
        navigator = MuJoCoNavigationAdapter(world)
        manip = MuJoCoManipulationAdapter(world)

        skills = SkillRegistry(scene_graph=scene_graph, safety=safety)
        skills.register(MuJoCoPickSkill(manip, scene_graph))
        skills.register(MuJoCoPlaceSkill(world))

        registry = RobotToolRegistry(
            planner=WaypointSearchPlanner(candidates, candidate_zones=zones),
            navigator=navigator,
            vision=MuJoCoVisionAdapter(
                world,
                ColorBlobVisionDetector(min_pixels=20, enable_shape_filter=True),
                min_confidence=0.70,
                min_consistent_frames=2,
            ),
            memory=scene_graph,
            manipulation=manip,
            skill_registry=skills,
            safety=safety,
            min_confidence=0.70,
        )
        runner = RUAAgentRunner(
            registry=registry,
            policy=DeterministicRUAPolicy(RuleBasedGoalParser()),
            events=RecordingEvents(),
            max_steps=24,
        )

        run_res = runner.run(TaskRequest("去厨房拿红杯子放到书房"))

        assert run_res.task_result.success
        assert navigator.visited == ["kitchen_table", "study_desk"]
        # Holding cleared after place, and scene graph now records cup ON study_desk
        assert scene_graph.holding_observation_id is None
        assert world.held_object_name is None
        assert any(
            edge.relation is RelationType.ON and edge.target_id == "study_desk"
            for edge in scene_graph.relations()
        )
        recalled = scene_graph.recall(RuleBasedGoalParser().parse("红杯子"), max_age_s=60.0)
        assert recalled is not None
        assert recalled[0] == "study_desk"
    finally:
        world.close()


def test_runtime_client_server_loopback_and_graceful_fallback() -> None:
    server = RuntimeInferenceServer(
        host="127.0.0.1",
        port=0,
        backend=StubVLAPolicyBackend(action_horizon=6),
    )
    base_url = server.start_background()
    try:
        client = RemoteRuntimeClient(base_url, timeout_s=2.0)
        health = client.health()
        assert health is not None
        assert health["status"] == "ok"
        assert health["model"]["backend"] == "stub_vla"

        resp = client.predict_vla_action(
            VLAActionRequest(
                instruction="pick red cup",
                target_pose_map=(2.6, 2.4, 0.8),
            )
        )
        assert resp.ok
        assert len(resp.action_chunk) == 6
        assert len(resp.action_chunk[0]) == 7

        skill = RemoteVLASkillAdapter(client=client, skill_name="pick")
        outcome = skill.execute({"observation_id": "obs-1", "instruction": "pick red cup"}, 5.0)
        assert outcome.success
        assert outcome.metadata["vla_steps"] == 6
    finally:
        server.stop()

    # After server stops, RemoteRuntimeClient reports unavailable cleanly without crashing
    offline_client = RemoteRuntimeClient(base_url, timeout_s=0.5)
    assert offline_client.health() is None
    offline_skill = RemoteVLASkillAdapter(client=offline_client, skill_name="pick")
    failed = offline_skill.execute({"observation_id": "obs-1"}, 2.0)
    assert not failed.success
    assert failed.metadata.get("reason_code") == ReasonCode.PROVIDER_UNAVAILABLE.value


def test_urdf_loader_rewrites_package_uri_and_simulates_sample_arm() -> None:
    raw = '<robot name="x"><link name="a"><visual><geometry><mesh filename="package://my_bot/meshes/arm.stl"/></geometry></visual></link></robot>'
    rewritten = preprocess_urdf_xml(raw, package_paths={"my_bot": Path("/opt/my_bot")})
    assert "/opt/my_bot/meshes/arm.stl" in rewritten
    assert "<mujoco>" in rewritten

    robot = load_urdf_to_mujoco(sample_arm_urdf_path(), attach_camera_body="ee_link")
    assert set(robot.joint_names) == {"shoulder_pan", "elbow_pitch", "wrist_pitch", "gripper_slide"}
    assert set(robot.actuator_map.keys()) == set(robot.joint_names)

    robot.set_joint_targets({"shoulder_pan": 0.6, "elbow_pitch": 0.4, "gripper_slide": 0.03})
    robot.step(120)
    pos = robot.get_joint_positions()
    assert abs(pos["shoulder_pan"] - 0.6) < 0.15
    assert abs(pos["elbow_pitch"] - 0.4) < 0.15

    rgb = robot.render_camera(width=160, height=120)
    assert rgb.shape == (120, 160, 3)
    assert rgb.mean() > 5.0
