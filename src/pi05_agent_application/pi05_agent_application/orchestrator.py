from __future__ import annotations

from collections.abc import Callable, Sequence

from pi05_agent_core.domain import (
    AgentCapabilities,
    SafetyPolicy,
    TaskRequest,
    TaskResult,
    TaskType,
)
from pi05_agent_core.ports import IntentClassifier

from .search_object import SearchObjectUseCase
from .use_cases import (
    DEFAULT_INSPECT_CATALOG,
    InspectSceneUseCase,
    NavigateToZoneUseCase,
    PickObjectUseCase,
)


class AgentOrchestrator:
    """Unified multi-task orchestrator providing intent routing, capabilities, and cancellation."""

    def __init__(
        self,
        *,
        intent_classifier: IntentClassifier,
        search_use_case: SearchObjectUseCase,
        navigate_use_case: NavigateToZoneUseCase,
        inspect_use_case: InspectSceneUseCase,
        pick_use_case: PickObjectUseCase,
        safety: SafetyPolicy | None = None,
        enabled_tools: Sequence[str] = (),
    ) -> None:
        self._classifier = intent_classifier
        self._search = search_use_case
        self._navigate = navigate_use_case
        self._inspect = inspect_use_case
        self._pick = pick_use_case
        self._safety = safety or SafetyPolicy()
        self._enabled_tools = tuple(enabled_tools)
        self._cancelled_tasks: set[str] = set()

    def get_capabilities(self) -> AgentCapabilities:
        """Report runtime capabilities and enabled tools (aligned with GetCapabilities.srv)."""
        caps = ["find_object", "inspect_scene"]
        if self._safety.allow_navigation:
            caps.append("navigate_to_zone")
        if self._safety.allow_manipulation:
            caps.append("pick_object")
        return AgentCapabilities(
            capabilities=tuple(caps),
            enabled_tools=self._enabled_tools,
            manipulation_allowed=self._safety.allow_manipulation,
        )

    def cancel_task(self, task_id: str) -> tuple[bool, str]:
        """Mark a task ID as cancelled (aligned with CancelTask.srv)."""
        cleaned = task_id.strip()
        if not cleaned:
            return False, "empty task_id"
        self._cancelled_tasks.add(cleaned)
        return True, f"cancel requested for {cleaned}"

    def execute(
        self,
        request: TaskRequest,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> TaskResult:
        """Classify intent (unless explicitly set) and execute the matching use case."""
        task_type = request.task_type or self._classifier.classify(request.natural_language_goal)

        def _check_cancelled() -> bool:
            return (request.task_id in self._cancelled_tasks) or (
                is_cancelled() if is_cancelled is not None else False
            )

        if task_type is TaskType.NAVIGATE_TO_ZONE:
            return self._navigate.execute(request, is_cancelled=_check_cancelled)
        if task_type is TaskType.INSPECT_SCENE:
            return self._inspect.execute(request, is_cancelled=_check_cancelled)
        if task_type is TaskType.PICK_OBJECT:
            return self._pick.execute(request, is_cancelled=_check_cancelled)
        return self._search.execute(request, is_cancelled=_check_cancelled)


__all__ = [
    "DEFAULT_INSPECT_CATALOG",
    "AgentOrchestrator",
    "InspectSceneUseCase",
    "NavigateToZoneUseCase",
    "PickObjectUseCase",
]
