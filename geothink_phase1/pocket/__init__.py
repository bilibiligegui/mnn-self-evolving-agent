"""MNN-Pocket-0.3B 是内建组件：本地工具调用、历史压缩、可复用函数起草。

启动时若 models/MNN-Pocket-0.3B-MNN/ 还没有官方权重，就从 Hugging Face 官方仓库下载。
初始化失败会报告原因，本轮改走云端教学，下次再试。没有产品关闭开关。
测试可注入假后端；假后端不等于真实权重已加载。
不覆盖 select_action，不改 generate() 的 DeepSeek / Grok 路由。
"""

from .settings import (
    compression_enabled,
    initialize_pocket,
    pocket_initialization_error,
    pocket_logic_enabled,
    real_weights_loaded,
    reset_pocket_runtime,
    weights_available,
)
from .decide import PocketBackend, set_pocket_override

__all__ = [
    "PocketBackend",
    "compression_enabled",
    "initialize_pocket",
    "pocket_initialization_error",
    "pocket_logic_enabled",
    "real_weights_loaded",
    "reset_pocket_runtime",
    "set_pocket_override",
    "weights_available",
]
