"""LangGraph 状态定义。字段与第一阶段设计第 2、2.2 节一致。"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

HintPreference = Literal["hint", "full", "unspecified"]
Action = Literal["追问", "下一步提示", "完整解答"]
VerifyStatus = Literal["通过", "需修改", "证据不足", "pending"]


class ChatTurn(TypedDict):
    role: Literal["student", "tutor"]
    content: str


class CallTrace(TypedDict):
    role: str
    model: str
    prompt_version: str
    started_at: str
    elapsed_ms: int
    ok: bool
    error: str | None


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerateResult(TypedDict):
    ok: bool
    content: str | None
    error: Literal["auth", "unavailable", "timeout", "invalid_response"] | None
    model: str | None
    prompt_version: str | None
    elapsed_ms: int


class EvidenceSource(TypedDict):
    skill: str
    item_id: str
    event_id: str
    turn_id: str


class DiagnosisSummary(TypedDict):
    available: bool
    mixed_prediction: float | None
    target_item_id: str
    model_predictions: dict
    skill_estimates: dict
    evidence_counts: dict
    evidence_sources: list
    claimable_skills: list  # 可谨慎提及，不是已掌握
    identifiable_evidence: dict  # 由诊断节点装配，不是 diagnose() 返回键
    confirmed_gaps: list  # 由诊断节点装配，不是 diagnose() 返回键


class TutorState(TypedDict):
    verify_enabled: bool
    student_id: str
    student_message: str
    problem_text: str
    confirmed_conditions: list[Any]
    hint_preference: HintPreference
    confirmed_steps: list[Any]
    last_taught_step: str
    stuck_step: str
    rework_count: int
    selected_action: Action | None
    teaching_requirement: str
    solver_draft: dict | None
    verify_result: dict | None
    verify_status: VerifyStatus | None
    reply_text: str
    api_error: str | None
    cloud_calls_this_turn: int
    turn_trace: list[CallTrace]
    visible_messages: list[ChatTurn]
    # 诊断控制与摘要（估计值只放在 diagnosis 内，不散落为顶层重复字段）
    diagnosis_processed: bool
    scorable_events: list
    target_item_id: str
    diagnosis: DiagnosisSummary | None
    needs_diagnose: bool
    current_attempt_class: str
    excluded_events: list
    diagnosis_influenced_action: dict | None
    recommendation_reason: str | None
    verify_override_reason: str | None
    calc_status: str
    clarify_streak: int
    probe_streak: int
    last_ask_kind: Literal["条件澄清", "诊断追问", "单技能考察"] | None
    pending_probe_item_id: str
    last_output_violation: str


def empty_diagnosis() -> DiagnosisSummary:
    return {
        "available": False,
        "mixed_prediction": None,
        "target_item_id": "",
        "model_predictions": {},
        "skill_estimates": {},
        "evidence_counts": {},
        "evidence_sources": [],
        "claimable_skills": [],
        "identifiable_evidence": {},
        "confirmed_gaps": [],
    }


def default_state(
    *,
    verify_enabled: bool = True,
    student_id: str = "default",
    student_message: str = "",
) -> TutorState:
    return {
        "verify_enabled": verify_enabled,
        "student_id": student_id,
        "student_message": student_message,
        "problem_text": "",
        "confirmed_conditions": [],
        "hint_preference": "unspecified",
        "confirmed_steps": [],
        "last_taught_step": "",
        "stuck_step": "",
        "rework_count": 0,
        "selected_action": None,
        "teaching_requirement": "",
        "solver_draft": None,
        "verify_result": None,
        "verify_status": None,
        "reply_text": "",
        "api_error": None,
        "cloud_calls_this_turn": 0,
        "turn_trace": [],
        "visible_messages": [],
        "diagnosis_processed": False,
        "scorable_events": [],
        "target_item_id": "",
        "diagnosis": empty_diagnosis(),
        "needs_diagnose": False,
        "current_attempt_class": "",
        "excluded_events": [],
        "diagnosis_influenced_action": None,
        "recommendation_reason": None,
        "verify_override_reason": None,
        "calc_status": "",
        "clarify_streak": 0,
        "probe_streak": 0,
        "last_ask_kind": None,
        "pending_probe_item_id": "",
        "last_output_violation": "",
    }
