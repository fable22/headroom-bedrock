from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass, field
from types import TracebackType
from typing import Self, override


@dataclass(frozen=True, slots=True)
class SocketDestination:
    host: str
    port: int


class NonLoopbackSocketAttemptError(Exception):
    destination: SocketDestination

    def __init__(self, destination: SocketDestination) -> None:
        self.destination = destination
        super().__init__(destination)

    @override
    def __str__(self) -> str:
        return f"non-loopback socket attempt: {self.destination.host}:{self.destination.port}"


@dataclass(slots=True)
class LoopbackSocketGuard:
    attempted_destinations: list[SocketDestination] = field(default_factory=list)
    _original_socket: type[socket.socket] | None = field(default=None, init=False)

    def __enter__(self) -> Self:
        original_socket = socket.socket
        guard = self

        class GuardedSocket(original_socket):
            @override
            def connect(self, address: object) -> None:
                match address:
                    case (str() as host, int() as port):
                        destination = SocketDestination(host=host, port=port)
                        guard.attempted_destinations.append(destination)
                        if not ipaddress.ip_address(destination.host).is_loopback:
                            raise NonLoopbackSocketAttemptError(destination)
                        super().connect((host, port))
                    case (str() as host, int() as port, int(), int()):
                        destination = SocketDestination(host=host, port=port)
                        guard.attempted_destinations.append(destination)
                        if not ipaddress.ip_address(destination.host).is_loopback:
                            raise NonLoopbackSocketAttemptError(destination)
                        super().connect((host, port, 0, 0))
                    case _:
                        destination = SocketDestination(host="non-inet", port=0)
                        guard.attempted_destinations.append(destination)
                        raise NonLoopbackSocketAttemptError(destination)

        self._original_socket = original_socket
        socket.socket = GuardedSocket
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        if self._original_socket is not None:
            socket.socket = self._original_socket
            self._original_socket = None
