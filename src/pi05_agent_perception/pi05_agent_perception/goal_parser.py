from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

from pi05_agent_core.domain import TargetSpec, TaskType
from pi05_agent_core.ports import GoalParser

DEFAULT_OBJECT_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "cup": ("cup", "mug", "杯子", "水杯", "马克杯", "茶杯"),
    "bottle": ("bottle", "瓶子", "水瓶", "矿泉水", "饮料瓶"),
    "apple": ("apple", "苹果"),
    "box": ("box", "package", "cube", "盒子", "箱子", "方块"),
    "book": ("book", "书", "书本"),
}

DEFAULT_COLOR_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "red": ("red", "红", "红色"),
    "blue": ("blue", "蓝", "蓝色"),
    "green": ("green", "绿", "绿色"),
    "yellow": ("yellow", "黄", "黄色"),
    "orange": ("orange", "橙", "橙色"),
    "white": ("white", "白", "白色"),
}

DEFAULT_LOCATION_SYNONYMS: Mapping[str, tuple[str, ...]] = {
    "kitchen": ("kitchen", "厨房", "吧台", "餐桌"),
    "living_room": ("living room", "living_room", "lounge", "客厅", "沙发"),
    "study": ("study", "office", "desk", "书房", "办公桌", "书桌"),
    "bedroom": ("bedroom", "bed", "卧室", "床头"),
}


class RuleBasedGoalParser:
    """Deterministic bilingual (CN/EN) natural-language goal parser."""

    def __init__(
        self,
        *,
        object_synonyms: Mapping[str, tuple[str, ...]] = DEFAULT_OBJECT_SYNONYMS,
        color_synonyms: Mapping[str, tuple[str, ...]] = DEFAULT_COLOR_SYNONYMS,
        location_synonyms: Mapping[str, tuple[str, ...]] = DEFAULT_LOCATION_SYNONYMS,
    ) -> None:
        self._objects = object_synonyms
        self._colors = color_synonyms
        self._locations = location_synonyms

    def parse(self, natural_language_goal: str) -> TargetSpec:
        """Parse a Chinese or English search instruction into a typed TargetSpec."""
        cleaned = natural_language_goal.strip()
        if not cleaned:
            raise ValueError("natural_language_goal must not be empty")
        lowered = cleaned.lower()

        color = self._match_synonym(lowered, self._colors)
        location, matched_loc_alias = self._match_synonym_with_alias(lowered, self._locations)
        obj_search_text = (
            lowered.replace(matched_loc_alias, " ") if matched_loc_alias else lowered
        )
        label = self._match_synonym(obj_search_text, self._objects)

        if label is None:
            tokens = [
                tok
                for tok in re.findall(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+", obj_search_text)
                if tok not in {"find", "search", "for", "the", "a", "an", "in", "on", "to", "go"}
            ]
            label = tokens[-1] if tokens else cleaned

        attributes: dict[str, str] = {}
        if color is not None:
            attributes["color"] = color
        return TargetSpec(label=label, attributes=attributes, location_hint=location)

    @staticmethod
    def _match_synonym(
        text: str, mapping: Mapping[str, tuple[str, ...]]
    ) -> str | None:
        canonical, _ = RuleBasedGoalParser._match_synonym_with_alias(text, mapping)
        return canonical

    @staticmethod
    def _match_synonym_with_alias(
        text: str, mapping: Mapping[str, tuple[str, ...]]
    ) -> tuple[str | None, str | None]:
        for canonical, aliases in mapping.items():
            for alias in sorted(aliases, key=len, reverse=True):
                if alias.isascii():
                    if re.search(rf"\b{re.escape(alias)}\b", text):
                        return canonical, alias
                elif alias in text:
                    return canonical, alias
        return None, None


class OpenAICompatibleGoalParser:
    """LLM-backed GoalParser using any OpenAI-compatible HTTP endpoint with deterministic fallback."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout_s: float = 5.0,
        fallback: GoalParser | None = None,
    ) -> None:
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self._api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self._model = model
        self._timeout_s = timeout_s
        self._fallback: GoalParser = fallback or RuleBasedGoalParser()

    def parse(self, natural_language_goal: str) -> TargetSpec:
        """Parse goal via LLM endpoint; fall back deterministically if unavailable."""
        cleaned = natural_language_goal.strip()
        if not cleaned:
            raise ValueError("natural_language_goal must not be empty")
        if not self._api_key:
            return self._fallback.parse(cleaned)

        try:
            payload = self._request_json(cleaned)
            label = str(payload.get("label", "")).strip().lower()
            if not label:
                return self._fallback.parse(cleaned)
            raw_attrs = payload.get("attributes")
            attributes: dict[str, str] = {}
            if isinstance(raw_attrs, dict):
                for key, val in raw_attrs.items():
                    if val is not None and str(val).strip():
                        attributes[str(key).strip().lower()] = str(val).strip().lower()
            hint_raw = payload.get("location_hint")
            location_hint = str(hint_raw).strip().lower() if hint_raw else None
            return TargetSpec(label=label, attributes=attributes, location_hint=location_hint)
        except (
            urllib.error.URLError,
            TimeoutError,
            TypeError,
            ValueError,
            KeyError,
            json.JSONDecodeError,
        ):
            return self._fallback.parse(cleaned)

    def _request_json(self, goal: str) -> dict[str, Any]:
        system_prompt = (
            "Extract the robot search target as strict JSON with keys: "
            'label (canonical English noun like "cup", "bottle", "apple", "box"), '
            'attributes (object with optional "color" in red/blue/green/yellow/orange/white), '
            'location_hint (null or one of kitchen, living_room, study, bedroom). '
            "Return JSON only."
        )
        body = json.dumps(
            {
                "model": self._model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": goal},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
            response_data = json.loads(resp.read().decode("utf-8"))
        content = response_data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError("LLM response is not a JSON object")
        return parsed


class RuleBasedIntentClassifier:
    """Deterministic bilingual (CN/EN) classifier mapping instructions to TaskType."""

    _INSPECT_KEYWORDS = (
        "盘点",
        "巡检",
        "检查",
        "看看有什么",
        "有哪些东西",
        "都有什么",
        "inspect",
        "inventory",
        "patrol",
        "survey",
        "scan all",
        "what is in",
    )
    _PICK_KEYWORDS = (
        "抓",
        "拿",
        "取",
        "捡",
        "递给",
        "pick",
        "grasp",
        "grab",
        "fetch",
        "bring",
    )
    _FIND_KEYWORDS = ("找", "寻找", "在哪", "find", "locate", "search", "where is")
    _NAV_KEYWORDS = ("去", "前往", "回到", "走到", "移动到", "go to", "navigate", "move to", "visit")

    def __init__(self, parser: RuleBasedGoalParser | None = None) -> None:
        self._parser = parser or RuleBasedGoalParser()

    def classify(self, natural_language_goal: str) -> TaskType:
        text = natural_language_goal.strip().lower()
        if not text:
            return TaskType.FIND_OBJECT

        if self._has_any(text, self._INSPECT_KEYWORDS):
            return TaskType.INSPECT_SCENE
        if self._has_any(text, self._PICK_KEYWORDS):
            return TaskType.PICK_OBJECT
        if self._has_any(text, self._FIND_KEYWORDS):
            return TaskType.FIND_OBJECT

        # Pure navigation when user mentions a room/zone without naming an object
        spec = self._parser.parse(text)
        has_known_object = spec.label in DEFAULT_OBJECT_SYNONYMS
        if spec.location_hint and not has_known_object and self._has_any(text, self._NAV_KEYWORDS):
            return TaskType.NAVIGATE_TO_ZONE
        return TaskType.FIND_OBJECT

    @staticmethod
    def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
        for kw in keywords:
            if kw.isascii():
                if re.search(rf"\b{re.escape(kw)}\b", text):
                    return True
            elif kw in text:
                return True
        return False
