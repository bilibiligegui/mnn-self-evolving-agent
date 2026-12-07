# 以后接到教学站时怎么做

这次没有部署，也没有改服务器上的 `/opt/geothink`。下面是以后要在那台机器上做的事。

网站现在是 Flask / Waitress，前面是 Nginx，数据库是本机 MySQL。Pocket 要接在**已经在跑的** `backend.ai.risk_control.RiskControl` 后面，不要另开一个 SQLite，也不要复制 `geothink_phase1/admission.py`。

## 钩在哪里

聊天视图里，学生已经登录、请求还在的时候，用下面的调用代替直接请求大模型。这个函数自己会调用 `start_chat`。原来的视图如果已经调用过 `start_chat`，把那一次去掉，否则第二条租约会把自己挡掉。

```python
from flask import g, request

from geothink_phase1.site_port import handle_student_message

state = handle_student_message(
    session,
    answer,
    risk=app_risk,  # 进程里现成的 RiskControl，store 是 MySQL
    user_id=g.portal_user["id"],
    role=g.portal_user["role"],
    client_ip=request.remote_addr or "",
    teacher=bool(payload.get("teacher")),
    teacher_feature=None,
    thinking=bool(payload.get("thinking")),
    platform_key=platform_key,
    step=(payload.get("tutoring") or {}).get("cursor"),
)
```

`platform_key` 用网站现在的平台密钥。不要传 `PersonalProvider`，也不要传 `OllamaPilotProvider`。那两个会跳过平台额度、冻结和学生 token 上限。

被拒绝时，`state["api_error"]` 就是网站原来的那句中文，`state["admission_status"]` 是原来的状态码。视图继续用自己的 JSON 或流式格式把这句话返回去。本函数不负责 SSE。

通过之后，Pocket 才能判断、追问或调用本地工具。选了 `use_cloud` 时，提示词组好之后才会 `start_provider`，并写入用量、预留和结算。本地工具不预留、不扣平台云端额度。

## 功能名

快照里的限额只对功能名 `plain` 做 2500 字和普通对话每日额度。前端的「AI 老师」开关不是这个功能名，模型路由里的 `teacher` / `plain` 也不是。这次能看到的 AI 源码里没有聊天视图，所以教师模式默认仍传 `plain`。

如果以后打开聊天视图，发现教师模式传给 `start_chat` 的是另一个字符串，把那个字符串填进 `teacher_feature`。学生普通对话不要改，继续用 `plain`。

## 还要靠正在运行的网站

这些东西不在本仓库里，部署时必须用服务器上现成的：

- Flask 进程、Waitress 和 Nginx
- MySQL 里的 `ai_usage_calls`、`ai_risk_calls`、`ai_risk_freezes`
- `backend.ai.usage.price_for` 的真实单价。研究仓库里的 `GEOTHINK_PRICE_*` 只服务于内存 SQLite 单测
- 用量写入使用限额查询会读的那些列。部署前对照服务器上的 `backend/ai/usage.py`，如果 `ai_usage_calls` 还有别的必填列，按那个文件补上
- 平台模型的 API Key
- 已经放在服务器上的 Pocket 权重

不要为了这次接入去切换 Pocket 权重，也不要把密钥写进仓库。
