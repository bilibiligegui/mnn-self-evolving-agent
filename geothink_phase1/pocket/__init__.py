"""MNN-Pocket-0.3B 接入：本地工具调用、云端前历史压缩、可复用函数起草。

官方权重与 MNN 运行时可用时默认开启 Pocket 逻辑；也可测试注入假后端启用逻辑。
显式 GEOTHINK_POCKET=0（或 false/off/no 等）强制关闭；无权重或无法 import MNN 时自动关闭。
假后端不等于真实权重已加载。
不覆盖 select_action 的教学动作选择，不改 generate() 的 DeepSeek / Grok 路由。
"""

from .settings import (
    compression_enabled,
    pocket_disabled_reason,
    pocket_logic_enabled,
    pocket_requested,
    real_weights_loaded,
    reset_pocket_runtime,
    weights_available,
)
from .decide import PocketBackend, set_pocket_override

__all__ = [
    "PocketBackend",
    "compression_enabled",
    "pocket_disabled_reason",
    "pocket_logic_enabled",
    "pocket_requested",
    "real_weights_loaded",
    "reset_pocket_runtime",
    "set_pocket_override",
    "weights_available",
]
