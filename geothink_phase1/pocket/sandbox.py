"""Compile and run model-written C++ only inside sandbox_helper.

A subprocess timeout is not isolation: the child could still read host files,
open sockets, or run without a memory cap. If the helper cannot be built or
Landlock/seccomp cannot be applied, isolation_available() is false and callers
must leave the job pending instead of executing the candidate as this user.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

_HELPER_SRC = Path(__file__).with_name("sandbox_helper.c")
_cached: bool | None = None
_helper_path: Path | None = None


@dataclass
class IsolatedResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    isolation_error: str = ""


def system_readonly_paths() -> list[Path]:
    found: list[Path] = []
    for raw in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache"):
        path = Path(raw)
        if path.exists():
            found.append(path)
    return found


def _helper_binary() -> Path | None:
    global _helper_path
    if _helper_path is not None and _helper_path.is_file():
        return _helper_path
    if not _HELPER_SRC.is_file():
        return None
    digest = hashlib.sha256(_HELPER_SRC.read_bytes()).hexdigest()[:16]
    dest = Path(tempfile.gettempdir()) / f"geothink-sandbox-helper-{digest}"
    if not dest.is_file():
        proc = subprocess.run(
            ["gcc", "-O2", "-o", str(dest), str(_HELPER_SRC)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not dest.is_file():
            return None
        dest.chmod(0o755)
    _helper_path = dest
    return dest


def clear_isolation_cache() -> None:
    global _cached
    _cached = None


def isolation_available() -> bool:
    """True only after the helper runs a command and denies a host file read."""
    global _cached
    if _cached is not None:
        return _cached
    helper = _helper_binary()
    if helper is None:
        _cached = False
        return False
    work = Path(tempfile.mkdtemp(prefix="geothink-sandbox-probe-"))
    ok_true = run_isolated(
        ["/usr/bin/true"],
        cwd=work,
        rw_paths=[work],
        timeout=10,
        cpu_seconds=2,
        address_space=64 << 20,
        file_size=1 << 20,
        no_fork=True,
        _probe=True,
    )
    denied = run_isolated(
        ["/usr/bin/cat", "/etc/passwd"],
        cwd=work,
        rw_paths=[work],
        timeout=10,
        cpu_seconds=2,
        address_space=64 << 20,
        file_size=1 << 20,
        no_fork=True,
        _probe=True,
    )
    # /usr/bin/true must succeed. Reading /etc/passwd must not succeed.
    _cached = (
        ok_true.isolation_error == ""
        and ok_true.returncode == 0
        and denied.isolation_error == ""
        and denied.returncode != 0
        and "root:" not in (denied.stdout or "")
    )
    return _cached


def run_isolated(
    argv: list[str],
    *,
    cwd: Path,
    rw_paths: list[Path],
    ro_paths: list[Path] | None = None,
    timeout: float = 30,
    cpu_seconds: int = 20,
    address_space: int = 1 << 30,
    file_size: int = 64 << 20,
    no_fork: bool = False,
    _probe: bool = False,
) -> IsolatedResult:
    """Run argv in the sandbox. Never falls back to an unsandboxed subprocess."""
    if not _probe and _cached is False:
        return IsolatedResult(127, "", "isolation_unavailable", isolation_error="isolation_unavailable")
    helper = _helper_binary()
    if helper is None:
        return IsolatedResult(127, "", "sandbox_helper_unavailable", isolation_error="sandbox_helper_unavailable")
    cwd = Path(cwd).resolve()
    cwd.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [
        str(helper),
        "--cpu",
        str(max(1, int(cpu_seconds))),
        "--as",
        str(int(address_space)),
        "--fsize",
        str(int(file_size)),
        "--nofile",
        "64",
    ]
    if no_fork:
        cmd.append("--no-fork")
    for path in ro_paths if ro_paths is not None else system_readonly_paths():
        if Path(path).exists():
            cmd.extend(["--ro", str(Path(path))])
    for path in rw_paths:
        resolved = Path(path).resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--rw", str(resolved)])
    cmd.append("--")
    cmd.extend(argv)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env={"PATH": "/usr/bin:/bin", "LANG": "C"},
        )
    except OSError as exc:
        return IsolatedResult(127, "", f"sandbox_spawn_error:{exc}", isolation_error=f"sandbox_spawn_error:{exc}")
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, err = proc.communicate()
        return IsolatedResult(
            proc.returncode if proc.returncode is not None else -9,
            out or "",
            err or "",
            timed_out=True,
        )
    return IsolatedResult(proc.returncode if proc.returncode is not None else 1, out or "", err or "")


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        try:
            proc.kill()
        except OSError:
            return
