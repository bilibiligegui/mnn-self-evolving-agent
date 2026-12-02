"""在官方 llmexport 外面补一层保护，不把 MNN 源码拷进仓库。

`GEOTHINK_MNN_EXPORT` 仍指向 MNN 自带的 `llmexport.py`。训练进程启动的是本模块：
先包住 `MNNConverter.removeDupOps`，再原样执行那个脚本。

pymnn 3.6.2 的这一步会把已经写好的外部权重（约 170MB）覆盖成大约 545280 字节，
图也改成读不到权重的样子。出现这种截断时，恢复调用前的图和权重。
权重大小几乎不变时，保留优化后的结果。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable


def weight_was_truncated(before: int, after: int | None) -> bool:
    """外部权重少了一半以上，就当成 removeDupOps 把文件写坏了。"""
    if before <= 0:
        return False
    if after is None:
        return True
    return after * 2 < before


def install_remove_dup_guard(converter_cls: type) -> None:
    """替换类上的 removeDupOps。已经包过则不动。"""
    if getattr(converter_cls, "_geothink_remove_dup_guard", False):
        return
    original = converter_cls.removeDupOps

    def guarded(self: Any, mnn_path: str) -> Any:
        return _call_guarded(original, self, mnn_path)

    converter_cls.removeDupOps = guarded  # type: ignore[method-assign]
    converter_cls._geothink_remove_dup_guard = True  # type: ignore[attr-defined]


def _call_guarded(original: Callable[..., Any], self: Any, mnn_path: str) -> Any:
    source = Path(mnn_path)
    weight = Path(str(source) + ".weight")
    before = weight.stat().st_size if weight.is_file() else 0
    snap = Path(tempfile.mkdtemp(prefix="geothink-mnn-predup-"))
    graph_snap = snap / "llm.mnn"
    weight_snap = snap / "llm.mnn.weight"
    try:
        if source.is_file():
            shutil.copy2(source, graph_snap)
        if weight.is_file():
            shutil.copy2(weight, weight_snap)
        try:
            result = original(self, mnn_path)
        except Exception:
            _restore_if_truncated(source, weight, before, graph_snap, weight_snap)
            raise
        _restore_if_truncated(source, weight, before, graph_snap, weight_snap)
        return result
    finally:
        shutil.rmtree(snap, ignore_errors=True)


def _restore_if_truncated(
    source: Path,
    weight: Path,
    before: int,
    graph_snap: Path,
    weight_snap: Path,
) -> None:
    after = weight.stat().st_size if weight.is_file() else None
    if not weight_was_truncated(before, after):
        return
    if graph_snap.is_file():
        shutil.copy2(graph_snap, source)
    if weight_snap.is_file():
        shutil.copy2(weight_snap, weight)
    print(
        f"geothink: removeDupOps 把外部权重从 {before} 字节截成 {after} 字节，已恢复这一步之前的图和权重",
        file=sys.stderr,
    )


def _install_from_export_dir(export_dir: Path) -> None:
    sys.path.insert(0, str(export_dir))
    try:
        from utils.mnn_converter import MNNConverter
    except Exception as exc:
        print(
            f"geothink: 未能挂上 removeDupOps 保护：{type(exc).__name__}:{exc}",
            file=sys.stderr,
        )
        return
    install_remove_dup_guard(MNNConverter)


def main(argv: list[str] | None = None) -> int:
    script = os.environ.get("GEOTHINK_MNN_EXPORT", "").strip()
    if not script or not Path(script).is_file():
        print("GEOTHINK_MNN_EXPORT 未指向 llmexport.py", file=sys.stderr)
        return 2
    export_script = Path(script).resolve()
    _install_from_export_dir(export_script.parent)
    args = list(sys.argv[1:] if argv is None else argv)
    sys.argv = [str(export_script), *args]
    import runpy

    try:
        runpy.run_path(str(export_script), run_name="__main__")
    except SystemExit as exc:
        code = exc.code
        if code is None or code == 0:
            return 0
        if isinstance(code, int):
            return code
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
