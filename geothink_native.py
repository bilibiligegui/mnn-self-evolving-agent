"""ctypes 绑定：加载 libgeothink.so，把 dict 填入 C ABI。

不是 graph 的公开依赖面。hybrid_diagnosis.diagnose 与 scoring 同名函数内部转发至此。
找不到库时明确报错；只有 GEOTHINK_NATIVE=0 才允许调用方回退到 Python 参考实现。
"""

from __future__ import annotations

import ctypes
import os
from ctypes import (
    POINTER,
    c_char_p,
    c_double,
    c_int,
    c_int32,
    c_size_t,
    c_void_p,
)
from ctypes.util import find_library
from pathlib import Path
from typing import Any

GEOTHINK_OK = 0
GEOTHINK_ERR_INVALID_ARG = 1
GEOTHINK_ERR_ITEM_NOT_FOUND = 2
GEOTHINK_ERR_TOO_FEW_MODELS = 3
GEOTHINK_ERR_WEIGHTS = 4
GEOTHINK_ERR_NO_MEMORY = 5
GEOTHINK_ERR_TOO_MANY_SKILLS = 6
GEOTHINK_ERR_INTERNAL = 7

GEOTHINK_SCORE_INDETERMINATE = -1
GEOTHINK_SCORE_INCORRECT = 0
GEOTHINK_SCORE_CORRECT = 1

_REPO_ROOT = Path(__file__).resolve().parent
_DEFAULT_SO = _REPO_ROOT / "native" / "build" / "libgeothink.so"

_lib = None
_lib_path: str | None = None
_load_error: str | None = None
_disabled = False


class GeothinkItem(ctypes.Structure):
    _fields_ = [
        ("id", c_char_p),
        ("item_id", c_char_p),
        ("label", c_char_p),
        ("q", POINTER(c_int32)),
        ("q_keys", POINTER(c_char_p)),
        ("q_vals", POINTER(c_int32)),
        ("n_q_pairs", c_size_t),
        ("q_from_capital_q", c_int32),
        ("has_s", c_int32),
        ("s", c_double),
        ("has_g", c_int32),
        ("g", c_double),
        ("shares", POINTER(c_double)),
        ("n_shares", c_size_t),
    ]


class GeothinkAnswer(ctypes.Structure):
    _fields_ = [
        ("event_id", c_char_p),
        ("item_id", c_char_p),
        ("turn_id", c_char_p),
        ("has_correct", c_int32),
        ("correct", c_int32),
        ("has_is_correct", c_int32),
        ("is_correct", c_int32),
    ]


class GeothinkKvF64(ctypes.Structure):
    _fields_ = [
        ("key", c_char_p),
        ("value", c_double),
    ]


class GeothinkDiagnoseIn(ctypes.Structure):
    _fields_ = [
        ("skills", POINTER(c_char_p)),
        ("n_skills", c_size_t),
        ("items", POINTER(GeothinkItem)),
        ("n_items", c_size_t),
        ("answers", POINTER(GeothinkAnswer)),
        ("n_answers", c_size_t),
        ("target", c_char_p),
        ("weights", POINTER(c_double)),
        ("n_weights", c_size_t),
        ("external_predictions", POINTER(GeothinkKvF64)),
        ("n_external_predictions", c_size_t),
    ]


class GeothinkKvI32(ctypes.Structure):
    _fields_ = [
        ("key", c_char_p),
        ("value", c_int32),
    ]


class GeothinkKvF64Owned(ctypes.Structure):
    _fields_ = [
        ("key", c_char_p),
        ("value", c_double),
    ]


class GeothinkDiagnoseOut(ctypes.Structure):
    _fields_ = [
        ("has_mixed_prediction", c_int32),
        ("mixed_prediction", c_double),
        ("model_predictions", POINTER(GeothinkKvF64Owned)),
        ("n_model_predictions", c_size_t),
        ("skill_estimates", POINTER(GeothinkKvF64Owned)),
        ("n_skill_estimates", c_size_t),
        ("evidence_counts", POINTER(GeothinkKvI32)),
        ("n_evidence_counts", c_size_t),
    ]


class GeothinkIdentSkill(ctypes.Structure):
    _fields_ = [
        ("skill", c_char_p),
        ("has_identifiable", c_int32),
        ("correct", c_int32),
        ("item_ids", POINTER(c_char_p)),
        ("n_item_ids", c_size_t),
        ("event_ids", POINTER(c_char_p)),
        ("n_event_ids", c_size_t),
    ]


class GeothinkIdentOut(ctypes.Structure):
    _fields_ = [
        ("skills", POINTER(GeothinkIdentSkill)),
        ("n_skills", c_size_t),
    ]


class GeothinkGapsOut(ctypes.Structure):
    _fields_ = [
        ("skills", POINTER(c_char_p)),
        ("n_skills", c_size_t),
    ]


def _native_env_disabled() -> bool:
    return os.environ.get("GEOTHINK_NATIVE", "1").strip() == "0"


def _candidate_paths() -> list[Path]:
    paths: list[Path] = []
    env = os.environ.get("GEOTHINK_NATIVE_LIB", "").strip()
    if env:
        p = Path(env)
        if not p.is_absolute():
            p = _REPO_ROOT / p
        paths.append(p)
        return paths
    paths.append(_DEFAULT_SO)
    paths.append(_REPO_ROOT / "libgeothink.so")
    paths.append(_REPO_ROOT / "native" / "build" / "lib" / "libgeothink.so")
    found = find_library("geothink")
    if found:
        paths.append(Path(found))
    return paths


def _bind(lib: ctypes.CDLL) -> None:
    lib.geothink_version.restype = c_char_p
    lib.geothink_version.argtypes = []
    lib.geothink_strerror.restype = c_char_p
    lib.geothink_strerror.argtypes = [c_int]

    lib.geothink_diagnose_out_free.restype = None
    lib.geothink_diagnose_out_free.argtypes = [POINTER(GeothinkDiagnoseOut)]
    lib.geothink_ident_out_free.restype = None
    lib.geothink_ident_out_free.argtypes = [POINTER(GeothinkIdentOut)]
    lib.geothink_gaps_out_free.restype = None
    lib.geothink_gaps_out_free.argtypes = [POINTER(GeothinkGapsOut)]
    lib.geothink_string_free.restype = None
    lib.geothink_string_free.argtypes = [c_void_p]

    lib.geothink_diagnose.restype = c_int
    lib.geothink_diagnose.argtypes = [
        POINTER(GeothinkDiagnoseIn),
        POINTER(POINTER(GeothinkDiagnoseOut)),
        c_char_p,
        c_size_t,
    ]
    lib.geothink_normalize_probe_id.restype = c_int
    lib.geothink_normalize_probe_id.argtypes = [
        c_char_p,
        POINTER(c_char_p),
        c_char_p,
        c_size_t,
    ]
    lib.geothink_score_official_item.restype = c_int
    lib.geothink_score_official_item.argtypes = [
        c_char_p,
        c_char_p,
        POINTER(c_int32),
        c_char_p,
        c_size_t,
    ]
    lib.geothink_assemble_identifiable_evidence.restype = c_int
    lib.geothink_assemble_identifiable_evidence.argtypes = [
        POINTER(c_char_p),
        c_size_t,
        POINTER(GeothinkItem),
        c_size_t,
        POINTER(GeothinkAnswer),
        c_size_t,
        POINTER(POINTER(GeothinkIdentOut)),
        c_char_p,
        c_size_t,
    ]
    lib.geothink_assemble_confirmed_gaps.restype = c_int
    lib.geothink_assemble_confirmed_gaps.argtypes = [
        POINTER(GeothinkIdentOut),
        POINTER(POINTER(GeothinkGapsOut)),
        c_char_p,
        c_size_t,
    ]
    lib.geothink_validate_tool_call.restype = c_int
    lib.geothink_validate_tool_call.argtypes = [
        c_char_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_int32,
        c_int32,
        c_char_p,
        c_size_t,
    ]


def reset_loader() -> None:
    """测试用：清掉已缓存的加载结果，下次按当前环境变量重新发现库。"""
    global _lib, _lib_path, _load_error, _disabled
    _lib = None
    _lib_path = None
    _load_error = None
    _disabled = False


def _load() -> ctypes.CDLL | None:
    global _lib, _lib_path, _load_error, _disabled
    if _disabled:
        return None
    if _lib is not None:
        return _lib
    if _native_env_disabled():
        _disabled = True
        _load_error = None
        return None
    last_err = ""
    for path in _candidate_paths():
        if not path.exists() or not path.is_file():
            last_err = f"{path} 不存在"
            continue
        try:
            lib = ctypes.CDLL(str(path))
            _bind(lib)
            _lib = lib
            _lib_path = str(path.resolve())
            _load_error = None
            return _lib
        except OSError as exc:
            last_err = f"无法加载 {path}: {exc}"
            continue
    tried = ", ".join(str(p) for p in _candidate_paths())
    _load_error = (
        "找不到 libgeothink.so（默认应位于 "
        f"{_DEFAULT_SO}）。已尝试：{tried}。"
        + (f" 最后错误：{last_err}" if last_err else "")
        + " 请在 /workspace/geothink 执行 "
        "cmake -S native -B native/build && cmake --build native/build。"
        " 只有设置 GEOTHINK_NATIVE=0 时才允许回退到 Python 参考实现。"
    )
    raise RuntimeError(_load_error)


def require_lib() -> ctypes.CDLL:
    lib = _load()
    if lib is None:
        raise RuntimeError(
            "GEOTHINK_NATIVE=0：未加载 libgeothink.so，调用方应使用 Python 参考实现。"
        )
    return lib


def native_enabled() -> bool:
    """True 表示应走 C 库；False 仅在显式 GEOTHINK_NATIVE=0 时成立。"""
    if _native_env_disabled():
        return False
    require_lib()
    return True


def loaded_library_path() -> str | None:
    if _native_env_disabled():
        return None
    require_lib()
    return _lib_path


def _enc(value: Any | None) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    return str(value).encode("utf-8")


def _dec(value: Any | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _raise_c_error(err: int, errbuf: bytes, default_keyerror_ident: Any = None) -> None:
    msg = errbuf.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    if err == GEOTHINK_ERR_ITEM_NOT_FOUND:
        if not msg:
            msg = f"找不到评分点：{default_keyerror_ident!r}"
        raise KeyError(msg)
    if err == GEOTHINK_ERR_WEIGHTS:
        raise ValueError(msg or "invalid weights")
    if err == GEOTHINK_ERR_TOO_FEW_MODELS:
        raise RuntimeError(msg or "目标题上可用的分项预测少于两路，无法混合")
    if err == GEOTHINK_ERR_TOO_MANY_SKILLS:
        raise ValueError(msg or "too many skills")
    if err == GEOTHINK_ERR_INVALID_ARG:
        raise ValueError(msg or "invalid argument")
    if err == GEOTHINK_ERR_NO_MEMORY:
        raise MemoryError(msg or "out of memory")
    raise RuntimeError(msg or f"geothink native error {err}")


class _Pinned:
    """Keep ctypes allocations alive for the duration of a C call."""

    def __init__(self) -> None:
        self._keep: list[Any] = []

    def add(self, obj: Any) -> Any:
        self._keep.append(obj)
        return obj

    def cstr(self, value: Any | None) -> bytes | None:
        enc = _enc(value)
        if enc is None:
            return None
        self.add(enc)
        return enc


def _lookup_ident(answer: dict[str, Any]) -> Any:
    return answer.get("item_id") or answer.get("item") or answer.get("评分点")


def _prepare_items_and_idents(
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    *,
    assemble: bool,
) -> tuple[list[dict[str, Any]], list[str | None]]:
    """Handle whole-item dict answers; preserve find_item 'return that dict'."""
    prepared = list(items)
    idents: list[str | None] = []
    for idx, answer in enumerate(answers):
        raw = _lookup_ident(answer)
        if isinstance(raw, dict):
            item = dict(raw)
            token = item.get("id") or item.get("item_id") or item.get("label")
            if not token:
                token = f"__embedded_{idx}_{id(raw)}__"
                item["id"] = token
            prepared.append(item)
            if assemble:
                recorded = answer.get("item_id")
                if isinstance(recorded, dict):
                    idents.append(str(item.get("id") or token))
                elif recorded:
                    idents.append(str(recorded))
                else:
                    idents.append(str(item.get("id") or token))
            else:
                idents.append(str(item.get("id") or item.get("item_id") or item.get("label") or token))
            continue
        if assemble:
            # recorded id = event.get("item_id") or item.get("id") or ""
            # but find_item still needs the lookup ident if item_id is missing.
            rec = answer.get("item_id")
            if rec:
                idents.append(str(rec))
            else:
                # leave a lookup ident that find_item can resolve; C assemble
                # uses item_id or item.id. We resolve id now if possible.
                try:
                    from cognitive_diagnosis import find_item

                    found = find_item(prepared, answer)
                    idents.append(str(found.get("id") or ""))
                except KeyError:
                    ident = raw
                    idents.append(None if ident is None else str(ident))
        else:
            if raw is None:
                idents.append(None)
            else:
                idents.append(str(raw))
    return prepared, idents


def _fill_item(item: dict[str, Any], n_skills: int, skills: list[str], pin: _Pinned) -> GeothinkItem:
    from cognitive_diagnosis import item_q_vector

    raw = GeothinkItem()
    raw.id = pin.cstr(item.get("id"))
    raw.item_id = pin.cstr(item.get("item_id"))
    raw.label = pin.cstr(item.get("label"))

    q_src = None
    from_capital = 0
    if "q" in item:
        q_src = item["q"]
        from_capital = 0
    elif "Q" in item:
        q_src = item["Q"]
        from_capital = 1
    raw.q_from_capital_q = from_capital

    if isinstance(q_src, dict):
        keys = list(q_src.keys())
        key_arr = (c_char_p * len(keys))(*[pin.cstr(k) for k in keys])
        val_arr = (c_int32 * len(keys))(*[int(q_src[k]) for k in keys])
        pin.add(key_arr)
        pin.add(val_arr)
        raw.q = None
        raw.q_keys = key_arr
        raw.q_vals = val_arr
        raw.n_q_pairs = len(keys)
    else:
        # Dense list (or missing): use item_q_vector then pad/truncate to n_skills
        dense = item_q_vector(item, skills)
        if len(dense) < n_skills:
            dense = list(dense) + [0] * (n_skills - len(dense))
        dense = [int(v) for v in dense[:n_skills]]
        if n_skills:
            arr = (c_int32 * n_skills)(*dense)
            pin.add(arr)
            raw.q = arr
        else:
            raw.q = None
        raw.q_keys = None
        raw.q_vals = None
        raw.n_q_pairs = 0

    if "s" in item:
        raw.has_s = 1
        raw.s = float(item["s"])
    elif "slip" in item:
        raw.has_s = 1
        raw.s = float(item["slip"])
    else:
        raw.has_s = 0
        raw.s = 0.10

    if "g" in item:
        raw.has_g = 1
        raw.g = float(item["g"])
    elif "guess" in item:
        raw.has_g = 1
        raw.g = float(item["guess"])
    else:
        raw.has_g = 0
        raw.g = 0.20

    shares_raw = item.get("shares") or item.get("acdm_shares")
    if shares_raw and not isinstance(shares_raw, dict):
        try:
            values = [float(v) for v in shares_raw]
        except (TypeError, ValueError):
            values = []
        if values:
            arr = (c_double * len(values))(*values)
            pin.add(arr)
            raw.shares = arr
            raw.n_shares = len(values)
        else:
            raw.shares = None
            raw.n_shares = 0
    else:
        raw.shares = None
        raw.n_shares = 0
    return raw


def _fill_answer(answer: dict[str, Any], ident: str | None, pin: _Pinned) -> GeothinkAnswer:
    raw = GeothinkAnswer()
    ev = answer.get("event_id")
    raw.event_id = pin.cstr(None if ev is None else str(ev))
    raw.item_id = pin.cstr(ident)
    turn = answer.get("turn_id")
    raw.turn_id = pin.cstr(None if turn is None else str(turn))
    if "correct" in answer:
        raw.has_correct = 1
        raw.correct = 1 if answer.get("correct") else 0
    else:
        raw.has_correct = 0
        raw.correct = 0
    if "is_correct" in answer:
        raw.has_is_correct = 1
        raw.is_correct = 1 if answer.get("is_correct") else 0
    else:
        raw.has_is_correct = 0
        raw.is_correct = 0
    return raw


def diagnose_c(
    skills: list[str],
    items: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    target: str | None,
    weights: list[float] | None = None,
    external_predictions: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Call geothink_diagnose (DINA + A-CDM + optional external_predictions)."""
    lib = require_lib()
    pin = _Pinned()
    prepared, idents = _prepare_items_and_idents(items, answers, assemble=False)
    n_skills = len(skills)
    skill_arr = (c_char_p * n_skills)(*[pin.cstr(s) for s in skills]) if n_skills else None
    pin.add(skill_arr)

    item_structs = (GeothinkItem * max(len(prepared), 1))()
    for i, item in enumerate(prepared):
        item_structs[i] = _fill_item(item, n_skills, skills, pin)
    pin.add(item_structs)

    ans_structs = (GeothinkAnswer * max(len(answers), 1))()
    for i, answer in enumerate(answers):
        ans_structs[i] = _fill_answer(answer, idents[i] if i < len(idents) else None, pin)
    pin.add(ans_structs)

    din = GeothinkDiagnoseIn()
    din.skills = skill_arr
    din.n_skills = n_skills
    din.items = item_structs
    din.n_items = len(prepared)
    din.answers = ans_structs
    din.n_answers = len(answers)
    din.target = pin.cstr(target if target else None)

    if weights is None:
        din.weights = None
        din.n_weights = 0
    else:
        warr = (c_double * len(weights))(*[float(v) for v in weights])
        pin.add(warr)
        din.weights = warr
        din.n_weights = len(weights)

    ext_items: list[tuple[str, float]] = []
    if external_predictions:
        for name, value in external_predictions.items():
            if value is None:
                continue
            ext_items.append((str(name), float(value)))
    if ext_items:
        ext_arr = (GeothinkKvF64 * len(ext_items))()
        for i, (k, v) in enumerate(ext_items):
            ext_arr[i].key = pin.cstr(k)
            ext_arr[i].value = v
        pin.add(ext_arr)
        din.external_predictions = ext_arr
        din.n_external_predictions = len(ext_items)
    else:
        din.external_predictions = None
        din.n_external_predictions = 0

    out_ptr = POINTER(GeothinkDiagnoseOut)()
    errbuf = ctypes.create_string_buffer(512)
    rc = lib.geothink_diagnose(ctypes.byref(din), ctypes.byref(out_ptr), errbuf, 512)
    if rc != GEOTHINK_OK:
        raise _raise_c_error(rc, errbuf.raw)  # type: ignore[misc]

    out = out_ptr.contents
    try:
        mixed = float(out.mixed_prediction) if out.has_mixed_prediction else None
        model_predictions: dict[str, float] = {}
        for i in range(out.n_model_predictions):
            kv = out.model_predictions[i]
            model_predictions[_dec(kv.key) or ""] = float(kv.value)
        skill_estimates: dict[str, float] = {}
        for i in range(out.n_skill_estimates):
            kv = out.skill_estimates[i]
            skill_estimates[_dec(kv.key) or ""] = float(kv.value)
        evidence_counts: dict[str, int] = {}
        for i in range(out.n_evidence_counts):
            kv = out.evidence_counts[i]
            evidence_counts[_dec(kv.key) or ""] = int(kv.value)
        return {
            "mixed_prediction": mixed,
            "model_predictions": model_predictions,
            "skill_estimates": skill_estimates,
            "evidence_counts": evidence_counts,
        }
    finally:
        lib.geothink_diagnose_out_free(out_ptr)


def normalize_probe_id(item_id: str | None) -> str:
    lib = require_lib()
    out = c_char_p()
    errbuf = ctypes.create_string_buffer(256)
    rc = lib.geothink_normalize_probe_id(_enc(item_id), ctypes.byref(out), errbuf, 256)
    if rc != GEOTHINK_OK:
        raise _raise_c_error(rc, errbuf.raw)  # type: ignore[misc]
    try:
        return _dec(out.value) or ""
    finally:
        lib.geothink_string_free(out)


def score_official_item(item_id: str, text: str) -> bool | None:
    lib = require_lib()
    score = c_int32()
    errbuf = ctypes.create_string_buffer(256)
    rc = lib.geothink_score_official_item(
        _enc(item_id), _enc(text if text is not None else ""), ctypes.byref(score), errbuf, 256
    )
    if rc != GEOTHINK_OK:
        raise _raise_c_error(rc, errbuf.raw)  # type: ignore[misc]
    val = int(score.value)
    if val == GEOTHINK_SCORE_INDETERMINATE:
        return None
    if val == GEOTHINK_SCORE_CORRECT:
        return True
    return False


def assemble_identifiable_evidence(
    events: list[dict[str, Any]],
    *,
    skills: list[str] | None = None,
    items: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    lib = require_lib()
    from hybrid_diagnosis import AREA_SKILLS
    from geothink_phase1.scoring import teaching_items

    skills = list(skills or AREA_SKILLS)
    items = list(items or teaching_items())
    pin = _Pinned()
    prepared, idents = _prepare_items_and_idents(items, events, assemble=True)
    n_skills = len(skills)
    skill_arr = (c_char_p * n_skills)(*[pin.cstr(s) for s in skills]) if n_skills else None
    pin.add(skill_arr)
    item_structs = (GeothinkItem * max(len(prepared), 1))()
    for i, item in enumerate(prepared):
        item_structs[i] = _fill_item(item, n_skills, skills, pin)
    pin.add(item_structs)
    ans_structs = (GeothinkAnswer * max(len(events), 1))()
    for i, ev in enumerate(events):
        ans_structs[i] = _fill_answer(ev, idents[i] if i < len(idents) else None, pin)
    pin.add(ans_structs)

    out_ptr = POINTER(GeothinkIdentOut)()
    errbuf = ctypes.create_string_buffer(512)
    rc = lib.geothink_assemble_identifiable_evidence(
        skill_arr,
        n_skills,
        item_structs,
        len(prepared),
        ans_structs,
        len(events),
        ctypes.byref(out_ptr),
        errbuf,
        512,
    )
    if rc != GEOTHINK_OK:
        raise _raise_c_error(rc, errbuf.raw)  # type: ignore[misc]
    out = out_ptr.contents
    try:
        result: dict[str, dict[str, Any]] = {}
        for i in range(out.n_skills):
            info = out.skills[i]
            skill = _dec(info.skill) or ""
            correct: bool | None
            if info.correct < 0:
                correct = None
            else:
                correct = bool(info.correct)
            item_ids = [_dec(info.item_ids[j]) or "" for j in range(info.n_item_ids)]
            event_ids = [_dec(info.event_ids[j]) or "" for j in range(info.n_event_ids)]
            result[skill] = {
                "has_identifiable": bool(info.has_identifiable),
                "correct": correct,
                "item_ids": item_ids,
                "event_ids": event_ids,
            }
        # keep skill order; include any missing as empty (shouldn't happen)
        ordered = {s: result[s] for s in skills if s in result}
        for k, v in result.items():
            if k not in ordered:
                ordered[k] = v
        return ordered
    finally:
        lib.geothink_ident_out_free(out_ptr)


def assemble_confirmed_gaps(identifiable: dict[str, dict[str, Any]]) -> list[str]:
    lib = require_lib()
    pin = _Pinned()
    keys = list((identifiable or {}).keys())
    n = len(keys)
    ident = GeothinkIdentOut()
    if n:
        arr = (GeothinkIdentSkill * n)()
        for i, skill in enumerate(keys):
            info = identifiable[skill] or {}
            arr[i].skill = pin.cstr(skill)
            arr[i].has_identifiable = 1 if info.get("has_identifiable") else 0
            corr = info.get("correct")
            if corr is None:
                arr[i].correct = -1
            elif corr:
                arr[i].correct = 1
            else:
                arr[i].correct = 0
            item_ids = list(info.get("item_ids") or [])
            event_ids = list(info.get("event_ids") or [])
            if item_ids:
                ia = (c_char_p * len(item_ids))(*[pin.cstr(x) for x in item_ids])
                pin.add(ia)
                arr[i].item_ids = ia
                arr[i].n_item_ids = len(item_ids)
            if event_ids:
                ea = (c_char_p * len(event_ids))(*[pin.cstr(x) for x in event_ids])
                pin.add(ea)
                arr[i].event_ids = ea
                arr[i].n_event_ids = len(event_ids)
        pin.add(arr)
        ident.skills = arr
        ident.n_skills = n
    out_ptr = POINTER(GeothinkGapsOut)()
    errbuf = ctypes.create_string_buffer(256)
    rc = lib.geothink_assemble_confirmed_gaps(ctypes.byref(ident), ctypes.byref(out_ptr), errbuf, 256)
    if rc != GEOTHINK_OK:
        raise _raise_c_error(rc, errbuf.raw)  # type: ignore[misc]
    out = out_ptr.contents
    try:
        return [_dec(out.skills[i]) or "" for i in range(out.n_skills)]
    finally:
        lib.geothink_gaps_out_free(out_ptr)


GEOTHINK_TOOL_OK = 0
GEOTHINK_TOOL_UNKNOWN = 1
GEOTHINK_TOOL_MISSING = 2
GEOTHINK_TOOL_FORBIDDEN = 3


def _csv_bytes(text: str) -> bytes:
    return (text or "").encode("utf-8")


def validate_tool_call(
    tool_name: str,
    allowed_names: list[str],
    required_names: list[str],
    provided_names: list[str],
    *,
    requires_confirmation: bool = False,
    confirmed: bool = False,
) -> str:
    """C++ 校验工具名、必填参数和权限。返回 ok / missing / forbidden / unknown。"""
    lib = require_lib()
    errbuf = ctypes.create_string_buffer(256)
    rc = lib.geothink_validate_tool_call(
        _csv_bytes(tool_name),
        _csv_bytes(",".join(allowed_names)),
        _csv_bytes(",".join(required_names)),
        _csv_bytes(",".join(provided_names)),
        1 if requires_confirmation else 0,
        1 if confirmed else 0,
        errbuf,
        256,
    )
    if rc == GEOTHINK_TOOL_OK:
        return "ok"
    if rc == GEOTHINK_TOOL_MISSING:
        return "missing"
    if rc == GEOTHINK_TOOL_FORBIDDEN:
        return "forbidden"
    return "unknown"
