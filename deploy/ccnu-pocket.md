# 以后接到教学站时怎么做

这次没有部署，也没有改服务器上的 `/opt/geothink`。网站现有功能保持原样。这一层只包住现在发模型 API 的那一步。

身份、`start_chat`、功能名、路由、`start_provider`、`price_for`、用量写入、SSE 或 JSON 响应，都还是网站现在的做法。不要为了这一层改这些。

学生看到的回复始终是原来的发送函数的返回值。Pocket 不参与这句回复：不在发送前做判断，不用本地工具或追问替换回复，也不在这条路径上等待 Pocket。同进程加载 MNN 会拖慢后面的学生回复，所以这里也不在后台启动 Pocket。

## 钩在哪里

聊天视图已经调用过 `start_chat`，并且已经组好真正要发送的请求之后，把原来的发送换成下面这一层。`send_chat_completion` 就是网站现在的发送函数，它内部继续做 `start_provider`、计价、用量和 HTTP。

```python
from geothink_phase1.site_port import wrap_model_call

outcome = wrap_model_call(
    lambda: send_chat_completion(body),
    chat_lease=chat_lease,
    platform_key=key,
)
response = outcome.response
```

`chat_lease` 是这次 `start_chat` 已经返回的租约。`key` 是这次调用本来就要用的平台密钥。`outcome.response` 就是 `send_chat_completion` 的返回值，按网站现有格式发给学生。

`start_chat` 如果拒绝了，还是走网站原来的错误响应，不会进入上面这一行。

密钥不要换成 `PersonalProvider` 或 `OllamaPilotProvider`。那两个会跳过平台额度、冻结和学生 token 上限。

## 还要靠正在运行的网站

Flask、Waitress、Nginx、MySQL、`backend.ai.usage.price_for` 和平台密钥都在服务器上，不在本仓库里。这次不部署，也不切换 Pocket 权重，也不把密钥写进仓库。`geothink_phase1/admission.py` 的内存 SQLite 只留给研究仓库的单测，不要拷进线上。
