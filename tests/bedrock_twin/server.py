from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from typing import Final, final, override

import uvicorn
from pydantic import TypeAdapter

from tests.bedrock_twin.app import TwinConfig, create_app

STARTUP_TIMEOUT_SECONDS: Final = 5.0
SHUTDOWN_TIMEOUT_SECONDS: Final = 5.0
MAX_PORT: Final = 65_535
IPv4SocketName = tuple[str, int]
IPV4_SOCKET_NAME: Final = TypeAdapter(IPv4SocketName)


@dataclass(frozen=True, slots=True)
class TwinServerLifecycleError(Exception):
    reason: str

    @override
    def __str__(self) -> str:
        return f"twin server lifecycle failure: {self.reason}"


@dataclass(frozen=True, slots=True)
class RunningTwinServer:
    base_url: str


@dataclass(slots=True)
class ServerCliArgs(argparse.Namespace):
    host: str = "127.0.0.1"
    port: int = 0
    ready_file: Path = Path()
    allow_unsigned: bool = False


@final
class _ReadyServer(uvicorn.Server):
    def __init__(
        self,
        config: uvicorn.Config,
        ready_event: Event,
        host: str,
        ready_file: Path | None,
    ) -> None:
        super().__init__(config)
        self._ready_event = ready_event
        self._host = host
        self._ready_file = ready_file

    @override
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        if sockets is None or not self.started:
            return
        if self._ready_file is not None:
            _write_ready_file(self._ready_file, self._host, _bound_port(sockets[0]))
        self._ready_event.set()

    @override
    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        await super().shutdown(sockets=sockets)
        if self._ready_file is not None:
            self._ready_file.unlink(missing_ok=True)


@contextmanager
def running_server(config: TwinConfig | None = None) -> Iterator[RunningTwinServer]:
    twin_config = config if config is not None else TwinConfig()
    listener = _bind_listener("127.0.0.1", 0)
    ready_event = Event()
    server = _ReadyServer(
        uvicorn.Config(
            create_app(twin_config),
            host="127.0.0.1",
            port=0,
            access_log=False,
            log_config=None,
            lifespan="on",
        ),
        ready_event,
        "127.0.0.1",
        None,
    )
    thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    if not ready_event.wait(STARTUP_TIMEOUT_SECONDS):
        server.should_exit = True
        thread.join(SHUTDOWN_TIMEOUT_SECONDS)
        _close_listener(listener)
        raise TwinServerLifecycleError(reason="startup_timeout")
    server_port = _bound_port(listener)
    try:
        yield RunningTwinServer(base_url=f"http://127.0.0.1:{server_port}")
    finally:
        server.should_exit = True
        thread.join(SHUTDOWN_TIMEOUT_SECONDS)
        _close_listener(listener)
        if thread.is_alive():
            raise TwinServerLifecycleError(reason="shutdown_timeout")


def main(arguments: tuple[str, ...] | None = None) -> int:
    parsed = _parse_args(arguments)
    _validate_cli_args(parsed)
    listener = _bind_listener(parsed.host, parsed.port)
    ready_event = Event()
    server = _ReadyServer(
        uvicorn.Config(
            create_app(TwinConfig(allow_unsigned=parsed.allow_unsigned)),
            host=parsed.host,
            port=parsed.port,
            access_log=False,
            log_config=None,
            lifespan="on",
        ),
        ready_event,
        parsed.host,
        parsed.ready_file,
    )
    try:
        server.run(sockets=[listener])
    finally:
        _close_listener(listener)
    return 0


def _parse_args(arguments: tuple[str, ...] | None) -> ServerCliArgs:
    parser = argparse.ArgumentParser(prog="python -m tests.bedrock_twin.server")
    _ = parser.add_argument("--host", default="127.0.0.1")
    _ = parser.add_argument("--port", default=0, type=int)
    _ = parser.add_argument("--ready-file", required=True, type=Path)
    _ = parser.add_argument("--allow-unsigned", action="store_true")
    parsed = ServerCliArgs()
    _ = parser.parse_args(arguments, namespace=parsed)
    return parsed


def _validate_cli_args(parsed: ServerCliArgs) -> None:
    parser = argparse.ArgumentParser(prog="python -m tests.bedrock_twin.server")
    if parsed.host != "127.0.0.1":
        parser.error("--host must be 127.0.0.1")
    if parsed.port < 0 or parsed.port > MAX_PORT:
        parser.error("--port must be between 0 and 65535")


def _bind_listener(host: str, port: int) -> socket.socket:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    _ = listener.bind((host, port))
    _ = listener.listen(socket.SOMAXCONN)
    return listener


def _close_listener(listener: socket.socket) -> None:
    if listener.fileno() != -1:
        listener.close()


def _write_ready_file(path: Path, host: str, port: int) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = json.dumps({"pid": os.getpid(), "base_url": f"http://{host}:{port}"})
    _ = temporary.write_text(f"{payload}\n", encoding="utf-8")
    _ = temporary.replace(path)


def _bound_port(listener: socket.socket) -> int:
    _, port = IPV4_SOCKET_NAME.validate_python(listener.getsockname())
    return port


if __name__ == "__main__":
    raise SystemExit(main(tuple(sys.argv[1:])))
