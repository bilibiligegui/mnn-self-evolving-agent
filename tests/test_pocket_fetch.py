"""官方权重自动下载。默认不访问网络，也不需要真实权重。"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from geothink_phase1.pocket import mnn_backend
from geothink_phase1.pocket.fetch import (
    OFFICIAL_WEIGHT_FILES,
    _host_allowed,
    fetch_official_weights,
    official_file_url,
)
from geothink_phase1.pocket.mnn_backend import _write_runtime_config, try_load_real_model
from geothink_phase1.pocket.runtime import try_handle_user_message
from geothink_phase1.pocket.settings import (
    begin_pocket_attempt,
    pocket_initialization_error,
    pocket_logic_enabled,
    real_weights_loaded,
    reset_pocket_runtime,
    set_pocket_test_isolation,
    weights_available,
)

OFFICIAL_CONFIG = (
    '{"llm_model": "llm.mnn", "llm_weight": "llm.mnn.weight", '
    '"sampler_type": "mixed", "temperature": 0.8, "top_k": 40, '
    '"tokenizer_file": "tokenizer.mtok"}\n'
)


def _point_at(monkeypatch, dest: Path) -> None:
    set_pocket_test_isolation(False)
    monkeypatch.delenv("GEOTHINK_POCKET_WEIGHTS", raising=False)
    monkeypatch.setattr("geothink_phase1.pocket.settings.DEFAULT_WEIGHTS_DIR", dest)


def _fake_downloader(urls: list[str]):
    def _download(url: str, dest: Path) -> None:
        urls.append(url)
        name = url.rsplit("/", 1)[-1]
        if name == "config.json":
            dest.write_text(OFFICIAL_CONFIG, encoding="utf-8")
        elif name == "llm_config.json":
            dest.write_text(
                '{"hidden_size": 896, "layer_nums": 28, "model_type": "qwen3"}\n',
                encoding="utf-8",
            )
        else:
            dest.write_bytes(b"official-bytes")

    return _download


def test_official_urls_stay_on_the_huggingface_repo():
    for name in OFFICIAL_WEIGHT_FILES:
        url = official_file_url(name)
        assert url == (
            "https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN/resolve/main/" + name
        )
    with pytest.raises(ValueError):
        official_file_url("../config.json")


def test_host_allowlist_rejects_unofficial_mirrors():
    assert _host_allowed("huggingface.co")
    assert _host_allowed("cdn-lfs.huggingface.co")
    assert _host_allowed("cas-bridge.xethub.hf.co")
    assert not _host_allowed("evil.example")
    assert not _host_allowed("huggingface.co.evil.com")
    assert not _host_allowed("not-huggingface.co")


def test_fetch_writes_official_files_without_rewriting_config(monkeypatch, tmp_path):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    urls: list[str] = []
    monkeypatch.setattr(
        "geothink_phase1.pocket.fetch._download_file",
        _fake_downloader(urls),
    )
    fetch_official_weights(dest)
    assert [url.rsplit("/", 1)[-1] for url in urls] == list(OFFICIAL_WEIGHT_FILES)
    assert (dest / "config.json").read_text(encoding="utf-8") == OFFICIAL_CONFIG
    assert json.loads((dest / "config.json").read_text(encoding="utf-8"))["temperature"] == 0.8
    assert not (dest / "config.geothink-runtime.json").exists()
    before = (dest / "config.json").read_bytes()
    monkeypatch.setenv("GEOTHINK_POCKET_WEIGHTS", str(dest))
    sidecar = _write_runtime_config()
    assert (dest / "config.json").read_bytes() == before
    side = json.loads(sidecar.read_text(encoding="utf-8"))
    assert side["sampler_type"] == "greedy"
    assert side["temperature"] == 0.0
    assert sidecar.name == "config.geothink-runtime.json"


def test_failed_download_leaves_no_partial_weights(monkeypatch, tmp_path):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    calls = {"n": 0}

    def _download(url: str, path: Path) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            path.write_text(OFFICIAL_CONFIG, encoding="utf-8")
            return
        raise OSError("network down")

    monkeypatch.setattr("geothink_phase1.pocket.fetch._download_file", _download)
    with pytest.raises(OSError):
        fetch_official_weights(dest)
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".partial").exists()
    assert not list(tmp_path.glob("*.mnn"))


def test_non_https_or_foreign_host_is_refused_without_network():
    from geothink_phase1.pocket.fetch import _OfficialRedirectHandler, _download_file

    with pytest.raises(Exception):
        _download_file(
            "http://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN/resolve/main/config.json",
            Path("/tmp/geothink-should-not-download"),
        )
    with pytest.raises(Exception):
        _download_file("https://evil.example/config.json", Path("/tmp/geothink-should-not-download"))
    with pytest.raises(Exception):
        _OfficialRedirectHandler().redirect_request(
            None, None, 302, "Found", {}, "https://evil.example/llm.mnn.weight"
        )
    assert not Path("/tmp/geothink-should-not-download").exists()


def test_startup_fetches_then_uses_weights_without_real_model(monkeypatch, tmp_path):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    _point_at(monkeypatch, dest)
    monkeypatch.setenv("GEOTHINK_POCKET", "0")
    urls: list[str] = []
    monkeypatch.setattr(
        "geothink_phase1.pocket.fetch._download_file",
        _fake_downloader(urls),
    )
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.mnn_runtime_importable",
        lambda: True,
    )
    assert pocket_logic_enabled() is True
    assert pocket_initialization_error() == ""
    assert weights_available() is True
    assert real_weights_loaded() is False
    assert urls
    assert all(
        url.startswith("https://huggingface.co/taobao-mnn/MNN-Pocket-0.3B-MNN/resolve/main/")
        for url in urls
    )
    assert (dest / "config.json").read_text(encoding="utf-8") == OFFICIAL_CONFIG


def test_fetch_failure_is_reported_and_retried_next_attempt(monkeypatch, tmp_path, capsys):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    _point_at(monkeypatch, dest)
    calls = {"n": 0}

    def _boom(_dest: Path) -> None:
        calls["n"] += 1
        raise OSError("network down")

    monkeypatch.setattr("geothink_phase1.pocket.fetch.fetch_official_weights", _boom)
    assert pocket_logic_enabled() is False
    reason = pocket_initialization_error()
    assert "初始化失败" in reason
    assert "OSError" in reason
    assert "关闭" not in reason
    from geothink_phase1.pocket.settings import report_pocket_initialization_failure

    assert report_pocket_initialization_failure() == reason
    assert reason in capsys.readouterr().err
    assert pocket_logic_enabled() is False
    assert calls["n"] == 1
    begin_pocket_attempt()
    assert pocket_logic_enabled() is False
    assert calls["n"] == 2
    reset_pocket_runtime()
    set_pocket_test_isolation(False)
    assert pocket_logic_enabled() is False
    assert calls["n"] == 3


def test_mnn_import_failure_after_fetch_reports_and_keeps_weights(monkeypatch, tmp_path):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    _point_at(monkeypatch, dest)
    monkeypatch.setattr(
        "geothink_phase1.pocket.fetch._download_file",
        _fake_downloader([]),
    )
    monkeypatch.setattr(
        "geothink_phase1.pocket.settings.mnn_runtime_importable",
        lambda: False,
    )
    assert pocket_logic_enabled() is False
    reason = pocket_initialization_error()
    assert "初始化失败" in reason
    assert "MNN" in reason
    assert "关闭" not in reason
    assert (dest / "llm.mnn").is_file()
    assert real_weights_loaded() is False


def test_isolation_does_not_fetch_even_if_env_says_zero(monkeypatch, tmp_path):
    calls = {"n": 0}

    def _boom(_dest: Path) -> None:
        calls["n"] += 1
        raise AssertionError("should not download")

    monkeypatch.setattr("geothink_phase1.pocket.fetch.fetch_official_weights", _boom)
    monkeypatch.setenv("GEOTHINK_POCKET", "0")
    set_pocket_test_isolation(True)
    assert pocket_logic_enabled() is False
    assert pocket_initialization_error() == ""
    assert calls["n"] == 0


def _install_fake_mnn(monkeypatch, create):
    mnn = types.ModuleType("MNN")
    mnn.__path__ = []
    llm = types.ModuleType("MNN.llm")
    llm.create = create
    mnn.llm = llm
    monkeypatch.setitem(sys.modules, "MNN", mnn)
    monkeypatch.setitem(sys.modules, "MNN.llm", llm)


def test_successful_fetch_is_what_the_loader_uses(monkeypatch, tmp_path):
    dest = tmp_path / "MNN-Pocket-0.3B-MNN"
    _point_at(monkeypatch, dest)
    monkeypatch.setattr(
        "geothink_phase1.pocket.fetch._download_file",
        _fake_downloader([]),
    )
    created: dict[str, object] = {}

    class _FakeLLM:
        def load(self):
            created["loaded"] = True

        def set_config(self, cfg):
            created["set"] = dict(cfg)

        def generate_init(self):
            return None

        def reset(self):
            return None

        def response(self, text, stream):
            return "2"

        def apply_chat_template(self, prompt):
            return "prompt"

    def _create(path):
        created["path"] = path
        return _FakeLLM()

    _install_fake_mnn(monkeypatch, _create)
    mnn_backend._session = None
    try:
        assert pocket_logic_enabled() is True
        official = (dest / "config.json").read_bytes()
        ok, reason = try_load_real_model()
        assert ok, reason
        assert real_weights_loaded() is True
        assert str(created["path"]).endswith("config.geothink-runtime.json")
        assert (dest / "config.json").read_bytes() == official
        side = json.loads((dest / "config.geothink-runtime.json").read_text(encoding="utf-8"))
        assert side["sampler_type"] == "greedy"
        assert side["temperature"] == 0.0
        assert json.loads(official)["sampler_type"] == "mixed"
        assert mnn_backend.infer_text("1+1=") == "2"
    finally:
        mnn_backend._session = None
        mnn_backend._SKIP_REASON = ""
        reset_pocket_runtime()


def test_loader_failure_returns_to_cloud_path(monkeypatch, tmp_path):
    dest = tmp_path / "weights"
    dest.mkdir()
    (dest / "config.json").write_text(OFFICIAL_CONFIG, encoding="utf-8")
    (dest / "llm_config.json").write_text(
        '{"hidden_size": 896, "layer_nums": 28}\n',
        encoding="utf-8",
    )
    (dest / "llm.mnn").write_bytes(b"mnn")
    (dest / "llm.mnn.weight").write_bytes(b"weight")
    (dest / "tokenizer.mtok").write_bytes(b"tok")
    set_pocket_test_isolation(False)
    monkeypatch.setenv("GEOTHINK_POCKET_WEIGHTS", str(dest))

    def _create(_path):
        raise RuntimeError("runtime exploded")

    _install_fake_mnn(monkeypatch, _create)
    mnn_backend._session = None
    try:
        assert pocket_logic_enabled() is True
        ok, reason = try_load_real_model()
        assert ok is False
        assert "RuntimeError" in reason
        assert real_weights_loaded() is False
        assert try_handle_user_message("请计算 1+1") is None
    finally:
        mnn_backend._session = None
        mnn_backend._SKIP_REASON = ""
        reset_pocket_runtime()
