"""测试里代替网站 Flask。只提供 Identity.current 会读到的请求上下文。"""

from contextvars import ContextVar


_state = ContextVar("geothink_fake_flask_state", default=None)


class _State:
    def __init__(self, ip: str = ""):
        self.portal_user = None
        self.remote_addr = ip


class _G:
    @property
    def portal_user(self):
        state = _state.get()
        if state is None:
            raise RuntimeError("没有请求上下文")
        return state.portal_user

    @portal_user.setter
    def portal_user(self, value):
        state = _state.get()
        if state is None:
            raise RuntimeError("没有请求上下文")
        state.portal_user = value


class _Request:
    @property
    def remote_addr(self):
        state = _state.get()
        if state is None:
            return None
        return state.remote_addr


g = _G()
request = _Request()


def has_request_context() -> bool:
    return _state.get() is not None


class _Ctx:
    def __init__(self, ip: str):
        self.ip = ip
        self.token = None

    def push(self):
        self.token = _state.set(_State(self.ip))

    def pop(self):
        if self.token is not None:
            _state.reset(self.token)
            self.token = None


class Flask:
    def __init__(self, name: str):
        self.import_name = name

    def test_request_context(self, environ_base=None, **kwargs):
        ip = ""
        if environ_base:
            ip = environ_base.get("REMOTE_ADDR") or ""
        return _Ctx(ip)
