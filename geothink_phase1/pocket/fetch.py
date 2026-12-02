"""从官方 Hugging Face 仓库获取 MNN-Pocket 权重。

只访问 huggingface.co 及其官方下载域名。不改写官方 config.json。
失败时抛给调用方；调用方负责关掉 Pocket 并走云端教学路径。
"""

from __future__ import annotations

import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .settings import HF_REPO_ID

# config.json 点名的运行文件。不下载仓库里的 README / LICENSE。
OFFICIAL_WEIGHT_FILES = (
    "config.json",
    "llm_config.json",
    "llm.mnn",
    "llm.mnn.weight",
    "tokenizer.mtok",
)

_USER_AGENT = "geothink-pocket/1.0"


def official_file_url(name: str) -> str:
    if name not in OFFICIAL_WEIGHT_FILES or "/" in name or name.startswith("."):
        raise ValueError(f"refusing unofficial weight filename: {name}")
    return f"https://huggingface.co/{HF_REPO_ID}/resolve/main/{name}"


def _host_allowed(host: str | None) -> bool:
    if not host:
        return False
    host = host.lower().split("%")[0]
    if host.startswith("["):
        return False
    host = host.split(":")[0].rstrip(".")
    if host == "huggingface.co" or host == "hf.co":
        return True
    return host.endswith(".huggingface.co") or host.endswith(".hf.co")


def _check_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not _host_allowed(parsed.hostname):
        raise urllib.error.URLError(f"refusing non-official download URL: {parsed.scheme}://{parsed.hostname}")


class _OfficialRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_file(url: str, dest: Path) -> None:
    """把单个官方文件流式写入 dest。不把响应体留在内存里。"""
    _check_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    opener = urllib.request.build_opener(_OfficialRedirectHandler)
    try:
        with opener.open(request, timeout=60) as response, part.open("wb") as handle:
            expected = response.headers.get("Content-Length")
            total = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                total += len(chunk)
            if expected is not None and total != int(expected):
                raise urllib.error.URLError(f"truncated download for {dest.name}")
            if total <= 0:
                raise urllib.error.URLError(f"empty download for {dest.name}")
        os.replace(part, dest)
    except Exception:
        part.unlink(missing_ok=True)
        raise
    finally:
        if part.exists():
            part.unlink(missing_ok=True)


def fetch_official_weights(dest: Path) -> None:
    """把官方权重下载到 dest。全部成功后才替换目录；失败时不留下半套 .mnn。

    写入的 config.json 与官方响应字节一致，不在这里改采样参数。
    """
    dest = Path(dest)
    staging = dest.with_name(dest.name + ".partial")
    backup = dest.with_name(dest.name + ".bak")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        for name in OFFICIAL_WEIGHT_FILES:
            _download_file(official_file_url(name), staging / name)
        if backup.exists():
            shutil.rmtree(backup)
        if dest.exists():
            os.replace(dest, backup)
        try:
            os.replace(staging, dest)
        except Exception:
            if backup.exists() and not dest.exists():
                os.replace(backup, dest)
            raise
        else:
            if backup.exists():
                shutil.rmtree(backup, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
