"""真实沙箱：Landlock 拒绝读宿主文件，seccomp 拒绝套接字，rlimit 杀掉死循环。

不是 mock。候选 C++ 不会在这个进程里加载。
"""

from __future__ import annotations

from geothink_phase1.pocket.sandbox import isolation_available, run_isolated


def test_sandbox_denies_host_file_network_and_cpu(tmp_path):
    assert isolation_available() is True
    work = tmp_path / "box"
    work.mkdir()
    denied = run_isolated(
        ["/usr/bin/cat", "/etc/passwd"],
        cwd=work,
        rw_paths=[work],
        timeout=10,
        cpu_seconds=2,
        address_space=64 << 20,
        file_size=1 << 20,
        no_fork=True,
    )
    assert denied.returncode != 0
    assert "root:" not in denied.stdout

    secret = tmp_path / "secret.txt"
    secret.write_text("top-secret-token", encoding="utf-8")
    leaked = run_isolated(
        ["/usr/bin/cat", str(secret)],
        cwd=work,
        rw_paths=[work],
        timeout=10,
        cpu_seconds=2,
        address_space=64 << 20,
        file_size=1 << 20,
        no_fork=True,
    )
    assert "top-secret-token" not in leaked.stdout

    network = run_isolated(
        ["/usr/bin/python3", "-c", "import socket; socket.socket()"],
        cwd=work,
        rw_paths=[work],
        timeout=15,
        cpu_seconds=5,
        address_space=512 << 20,
        file_size=1 << 20,
        no_fork=False,
    )
    assert network.returncode != 0
    assert "CONNECTED" not in network.stdout

    burned = run_isolated(
        ["/usr/bin/python3", "-c", "while True: pass"],
        cwd=work,
        rw_paths=[work],
        timeout=15,
        cpu_seconds=1,
        address_space=512 << 20,
        file_size=1 << 20,
        no_fork=False,
    )
    assert burned.returncode != 0
