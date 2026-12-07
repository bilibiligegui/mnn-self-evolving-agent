"""与网站 backend.ai.usage.price_for 相同的调用位置。

单价写死在这里，故意不读 GEOTHINK_PRICE_*。生产路径必须用这个函数，
而不是研究适配里的环境变量单价。
"""

CALLS: list[dict] = []


def price_for(store, model, provider, now):
    rate = {"miss": 3.0, "output": 5.0, "create": 0.0}
    CALLS.append(
        {
            "store": store,
            "model": model,
            "provider": provider,
            "now": now,
            "rate": dict(rate),
        }
    )
    return rate
