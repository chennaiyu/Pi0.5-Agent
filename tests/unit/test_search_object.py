from pi05_agent_application.search_object import SearchObjectUseCase
from pi05_agent_core.domain import SearchCandidate, TaskRequest, TaskState
from tests.fakes.providers import FakeNavigator, FakeParser, FakePlanner, FakeVision, observation


class Events:
    def __init__(self):
        self.items = []

    def append(self, event):
        self.items.append(event)


def test_use_case_is_independent_from_ros():
    events = Events()
    navigator = FakeNavigator(["room-b"])
    use_case = SearchObjectUseCase(
        FakeParser(),
        FakePlanner([SearchCandidate("room-a", "map", 0, 0, 0), SearchCandidate("room-b", "map", 1, 0, 0)]),
        navigator,
        FakeVision([observation()]),
        events,
    )

    result = use_case.execute(TaskRequest("find cup"))

    assert result.success
    assert events.items[-1].state is TaskState.COMPLETE
    assert navigator.visited == ["room-a", "room-b"]
