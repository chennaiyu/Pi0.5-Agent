from pi05_agent_core.domain import SearchCandidate, TargetSpec
from pi05_agent_navigation.waypoint_planner import WaypointSearchPlanner
from pi05_agent_perception.goal_parser import OpenAICompatibleGoalParser, RuleBasedGoalParser


def test_rule_based_parser_chinese() -> None:
    parser = RuleBasedGoalParser()
    spec = parser.parse("去厨房找红色杯子")
    assert spec.label == "cup"
    assert spec.attributes["color"] == "red"
    assert spec.location_hint == "kitchen"


def test_rule_based_parser_english() -> None:
    parser = RuleBasedGoalParser()
    spec = parser.parse("Please find the green apple in the study")
    assert spec.label == "apple"
    assert spec.attributes["color"] == "green"
    assert spec.location_hint == "study"


def test_llm_parser_falls_back_when_no_api_key() -> None:
    parser = OpenAICompatibleGoalParser(api_key="")
    spec = parser.parse("find the blue bottle in living room")
    assert spec.label == "bottle"
    assert spec.attributes["color"] == "blue"
    assert spec.location_hint == "living_room"


def test_waypoint_planner_prioritizes_location_hint_and_deduplicates() -> None:
    candidates = [
        SearchCandidate("living_room_table", "map", 1.5, -1.8, -0.5),
        SearchCandidate("living_room_dup", "map", 1.52, -1.81, -0.51),
        SearchCandidate("kitchen_table", "map", 1.5, 1.8, 0.5),
        SearchCandidate("study_desk", "map", -1.5, 1.8, 2.6),
    ]
    planner = WaypointSearchPlanner(
        candidates,
        candidate_zones={
            "living_room_table": "living_room",
            "living_room_dup": "living_room",
            "kitchen_table": "kitchen",
            "study_desk": "study",
        },
    )

    planned = planner.plan(TargetSpec(label="cup", attributes={"color": "red"}, location_hint="kitchen"))
    ids = [c.candidate_id for c in planned]
    assert ids[0] == "kitchen_table"
    assert "living_room_dup" not in ids
    assert len(ids) == 3
