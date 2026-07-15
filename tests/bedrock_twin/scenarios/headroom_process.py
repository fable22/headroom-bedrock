from __future__ import annotations

import hashlib
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, override

import httpx
from pydantic import TypeAdapter

from tests.bedrock_twin.scenarios.comparison import HEADROOM_VERSION
from tests.bedrock_twin.scenarios.headroom_models import RuntimeVersion

LITELLM_VERSION: Final = "1.88.1"
HEADROOM_COMMAND: Final = (
    "uvx",
    "--python",
    "3.13",
    "--from",
    "headroom-ai[proxy,bedrock]==0.31.0",
    "--with",
    "litellm==1.88.1",
    "headroom",
)
STARTUP_TIMEOUT_SECONDS: Final = 30.0
STOP_TIMEOUT_SECONDS: Final = 5.0
OK_STATUS: Final = 200
RUN_HEADROOM_COMMAND: Final = subprocess.run
SPAWN_HEADROOM_PROCESS: Final = subprocess.Popen
SocketName = tuple[str, int]
SOCKET_NAME: Final = TypeAdapter(SocketName)
_PROCESS_ENVIRONMENT_KEYS: Final = frozenset(
    {
        "COMSPEC",
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_CTYPE",
        "NODE_EXTRA_CA_CERTS",
        "PATH",
        "PATHEXT",
        "REQUESTS_CA_BUNDLE",
        "SHELL",
        "SSL_CERT_DIR",
        "SSL_CERT_FILE",
        "SYSTEMROOT",
        "TEMP",
        "TERM",
        "TMP",
        "TMPDIR",
        "USER",
        "UV_CACHE_DIR",
        "UV_OFFLINE",
        "UV_PYTHON",
        "UV_PYTHON_INSTALL_DIR",
        "UV_PYTHON_PREFERENCE",
        "WSL_DISTRO_NAME",
        "WSL_INTEROP",
    }
)


@dataclass(frozen=True, slots=True)
class RuntimeCommandOutput:
    command: tuple[str, ...]
    exit_code: int
    stdout: bytes
    stderr: bytes


@dataclass(slots=True)
class HeadroomRuntimeError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"Headroom runtime failure: {self.reason}"


class ProcessProbe(Protocol):
    def poll(self) -> int | None: ...


@dataclass(slots=True)
class RunningHeadroom:
    process: subprocess.Popen[bytes]
    endpoint: str
    log_path: Path
    command: tuple[str, ...]
    environment: dict[str, str]
    home: Path
    workspace: Path
    config_before_sha256: str
    version: RuntimeVersion

    def stop(self) -> None:
        if self.process.poll() is not None:
            return
        os.killpg(self.process.pid, signal.SIGTERM)
        try:
            _ = self.process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            _ = self.process.wait(timeout=STOP_TIMEOUT_SECONDS)


def config_digest() -> str:
    digest = hashlib.sha256()
    for root in (Path.home() / ".config" / "headroom", Path.home() / ".headroom"):
        digest.update(str(root).encode())
        if root.exists():
            for path in sorted(item for item in root.rglob("*") if item.is_file()):
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(path.read_bytes())
    return digest.hexdigest()


def digest_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def capture_runtime_version(workspace: Path, environment: dict[str, str]) -> RuntimeVersion:
    command = (*HEADROOM_COMMAND, "--version")
    try:
        completed = RUN_HEADROOM_COMMAND(
            command,
            cwd=workspace,
            env=environment,
            capture_output=True,
            timeout=STARTUP_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise HeadroomRuntimeError(reason="runtime_version_timeout") from error
    return validate_runtime_version(
        RuntimeCommandOutput(
            command=command,
            exit_code=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    )


def validate_runtime_version(output: RuntimeCommandOutput) -> RuntimeVersion:
    if output.exit_code != 0:
        raise HeadroomRuntimeError(reason="runtime_version_failed")
    try:
        line = output.stdout.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise HeadroomRuntimeError(reason="runtime_version_not_utf8") from error
    prefix = "headroom, version "
    if not line.startswith(prefix):
        raise HeadroomRuntimeError(reason="runtime_version_unrecognized")
    version = line.removeprefix(prefix)
    if version != HEADROOM_VERSION:
        raise HeadroomRuntimeError(reason="stale_runtime_version")
    return RuntimeVersion(
        command=output.command,
        exit_code=output.exit_code,
        stdout_sha256=digest_bytes(output.stdout),
        stderr_sha256=digest_bytes(output.stderr),
        version=version,
    )


def wait_for_proxy(process: ProcessProbe, endpoint: str) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SECONDS
    with httpx.Client(timeout=0.5, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise HeadroomRuntimeError(reason="proxy_exited_before_ready")
            try:
                response = client.get(f"{endpoint}/stats")
            except httpx.HTTPError:
                time.sleep(0.05)
                continue
            if response.status_code == OK_STATUS:
                return
            time.sleep(0.05)
    raise HeadroomRuntimeError(reason="proxy_startup_timeout")


@contextmanager
def running_headroom(upstream: str, arguments: tuple[str, ...]) -> Iterator[RunningHeadroom]:
    config_before = config_digest()
    with tempfile.TemporaryDirectory(prefix="headroom-task-9-") as temporary:
        root = Path(temporary)
        home = root / "home"
        workspace = root / "workspace"
        home.mkdir()
        workspace.mkdir()
        port = _free_port()
        endpoint = _loopback_url(port)
        command = (*HEADROOM_COMMAND, "proxy", *arguments)
        log_path = workspace / "headroom.log"
        environment = build_headroom_environment(home, workspace, port, upstream, os.environ)
        version = capture_runtime_version(workspace, environment)
        with log_path.open("wb") as log_file:
            process = SPAWN_HEADROOM_PROCESS(
                command,
                cwd=workspace,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            runtime = RunningHeadroom(
                process=process,
                endpoint=endpoint,
                log_path=log_path,
                command=command,
                environment=environment,
                home=home,
                workspace=workspace,
                config_before_sha256=config_before,
                version=version,
            )
            try:
                wait_for_proxy(process, endpoint)
                yield runtime
            finally:
                runtime.stop()
    if config_digest() != config_before:
        raise HeadroomRuntimeError(reason="user_config_changed")


def _loopback_url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        _, port = SOCKET_NAME.validate_python(listener.getsockname())
        return port


def build_headroom_environment(
    home: Path,
    workspace: Path,
    port: int,
    upstream: str,
    inherited_environment: Mapping[str, str],
) -> dict[str, str]:
    environment = {
        key: value
        for key, value in inherited_environment.items()
        if key in _PROCESS_ENVIRONMENT_KEYS
    }
    environment.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "HEADROOM_WORKSPACE_DIR": str(workspace),
            "HEADROOM_HOST": "127.0.0.1",
            "HEADROOM_PORT": str(port),
            "HEADROOM_WORKERS": "1",
            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
            "AWS_ACCESS_KEY_ID": "TWINHEADROOMACCESS",
            "AWS_SECRET_ACCESS_KEY": "twin-headroom-secret",
            "AWS_SESSION_TOKEN": "twin-headroom-session",
            "AWS_REGION": "us-east-1",
            "AWS_DEFAULT_REGION": "us-east-1",
            "AWS_EC2_METADATA_DISABLED": "true",
            "AWS_BEDROCK_RUNTIME_ENDPOINT": upstream,
            "AWS_ENDPOINT_URL_BEDROCK": upstream,
            "AWS_ENDPOINT_URL_BEDROCK_RUNTIME": upstream,
            "NO_PROXY": "127.0.0.1,localhost",
        }
    )
    return environment
