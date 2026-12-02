"""第二阶段 MemoryStore 预留接口。第一阶段只保留定义，不实现、不接入图。"""

from __future__ import annotations

from typing import Literal, Protocol, TypedDict

from .state import HintPreference


class Episode(TypedDict):
    problem_id: str
    turn_id: str
    observation: str
    time: str


class MemoryStore(Protocol):
    def search_episodes(
        self,
        student_id: str,
        query: str,
        problem_id: str | None = None,
    ) -> list[Episode]: ...

    def append_episode(self, student_id: str, record: Episode) -> None: ...

    def get_profile(self, student_id: str) -> dict: ...

    def update_preference(
        self,
        student_id: str,
        preference: HintPreference,
        scope: Literal["session", "long_term"],
    ) -> None: ...
