# 以后接到教学站时怎么做

这次没有部署，也没有改服务器上的 `/opt/geothink`。网站现有功能保持原样。Pocket 只包住现在发模型 API 的那一步。

身份、`start_chat`、功能名、路由、`start_provider`、`price_for`、用量写入、SSE 或 JSON 响应，都还是网站现在的做法。不要为了 Pocket 改这些。

## 钩在哪里

聊天视图已经调用过 `start_chat`，并且已经组好真正要发送的请求之后，把原来的发送换成下面这一层。`send_chat_completion` 就是网站现在的发送函数，它内部继续做 `start_provider`、计价、用量和 HTTP。

```python
from geothink_phase1.site_port import wrap_model_call

outcome = wrap_model_call(
    answer,
    lambda: send_chat_completion(body),
    chat_lease=chat_lease,
    platform_key=key,
    history=messages_already_in_the_view,
)
if outcome.used_cloud:
    response = outcome.response
else:
    response = reply_with_the_existing_format(outcome.text)
```

`chat_lease` 是这次 `start_chat` 已经返回的租约。`key` 是这次调用本来就要用的平台密钥。`history` 是视图里已经有的记录，没有也可以不传。

`start_chat` 如果拒绝了，还是走网站原来的错误响应，不会进入上面这一行，Pocket 也不会判断。

本地工具或追问得到 `outcome.text` 后，用网站现有的格式发给学生。不要另做一套响应。选了云端时，`outcome.response` 就是原来发送函数的返回值。

本地 decide 默认只等 300 毫秒。到点还没结束，或者判断抛错，会立刻调用原来的 `send_chat_completion`，`used_cloud` 为真。学生回复不会停在 Pocket 上。这不关闭 Pocket。

密钥不要换成 `PersonalProvider` 或 `OllamaPilotProvider`。那两个会跳过平台额度、冻结和学生 token 上限，Pocket 不走那条路。

## 还要靠正在运行的网站

Flask、Waitress、Nginx、MySQL、`backend.ai.usage.price_for` 和平台密钥都在服务器上，不在本仓库里。这次不部署，也不切换 Pocket 权重，也不把密钥写进仓库。`geothink_phase1/admission.py` 的内存 SQLite 只留给研究仓库的单测，不要拷进线上。
