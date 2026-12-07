"""与网站 backend.ai.personal.PersonalProvider 相同的标记。"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PersonalProvider:
    base_url: str
    model: str
    key: str = field(default="", repr=False)
