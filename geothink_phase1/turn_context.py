"""当前回合的准入租约。

研究仓库的内存 SQLite 适配和生产端口各自放入自己的租约。
本模块不连接数据库，也不导入 SQLite 适配。
"""

from __future__ import annotations

from typing import Any, Callable


class AdmissionError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


_grant_var = None
_begin: Callable[..., Any] | None = None


def _var():
    global _grant_var
    if _grant_var is None:
        from contextvars import ContextVar

        _grant_var = ContextVar("geothink_admission_grant", default=None)
    return _grant_var


def install_begin(fn: Callable[..., Any] | None) -> None:
    """安装研究单测用的准入入口。生产回合不走这里。"""
    global _begin
    _begin = fn


def begin_student_turn(session: Any, message: str):
    """研究仓库的回合入口。第一次使用时才加载内存 SQLite 适配。

    网站生产路径调用 site_port.handle_student_message，不经过这里。
    """
    if _begin is None:
        import geothink_phase1.admission  # noqa: F401  安装研究用的内存 SQLite 入口
    if _begin is None:
        raise RuntimeError(
            "没有安装准入。网站生产路径要调用 geothink_phase1.site_port.handle_student_message，"
            "把进程里的 RiskControl 传进去。不要回退到内存 SQLite。"
        )
    return _begin(session, message)


def activate_grant(grant):
    return _var().set(grant)


def deactivate_grant(token) -> None:
    _var().reset(token)


def current_grant():
    return _var().get()


def guard_cloud_generate(role: str, messages: list[dict], prompt_version: str, invoke):
    grant = current_grant()
    if grant is None:
        return invoke(role, messages, prompt_version)
    return grant.run_cloud(role, messages, prompt_version, invoke)
