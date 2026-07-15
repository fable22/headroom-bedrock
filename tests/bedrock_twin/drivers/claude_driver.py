from __future__ import annotations

import hashlib
import os
import re
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum, unique
from pathlib import Path
from typing import ClassVar, Final, override

from pydantic import BaseModel, ConfigDict, Field, ValidationError

CLAUDE_CODE_VERSION: Final = "2.1.209"
DEFAULT_TIMEOUT_SECONDS: Final = 60.0
_VERSION_PATTERN: Final = re.compile(r"^(?P<version>\d+\.\d+\.\d+) \(Claude Code\)$")
_REMOVED_ENVIRONMENT_KEYS: Final = frozenset(
    {
        "ALL_PROXY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_BEDROCK_BASE_URL",
        "AWS_PROFILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_CONFIG_FILE",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_USE_BEDROCK",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "http_proxy",
        "https_proxy",
    }
)
_MAX_SUBSCRIPTION_ENVIRONMENT_KEYS: Final = frozenset(
    {
        "ALL_PROXY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "COMSPEC",
        "HOME",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "LANG",
        "LANGUAGE",
        "LC_ALL",
        "LC_CTYPE",
        "LOGNAME",
        "NODE_EXTRA_CA_CERTS",
        "NO_PROXY",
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
        "USERPROFILE",
        "WSL_DISTRO_NAME",
        "WSL_INTEROP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "all_proxy",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)
_BEDROCK_INHERITED_ENVIRONMENT_KEYS: Final = (
    _MAX_SUBSCRIPTION_ENVIRONMENT_KEYS - _REMOVED_ENVIRONMENT_KEYS - {"CLAUDE_CODE_OAUTH_TOKEN"}
)


@unique
class ClaudeOutputFormat(StrEnum):
    JSON = "json"
    STREAM_JSON = "stream-json"


@unique
class ClaudeDriverFailure(StrEnum):
    MISSING_BINARY = "missing_binary"
    TIMED_OUT = "timed_out"
    NONZERO_EXIT = "nonzero_exit"
    UNEXPECTED_STDERR = "unexpected_stderr"
    INTERRUPTED = "interrupted"
    VERSION_MISMATCH = "version_mismatch"
    MALFORMED_JSON = "malformed_json"
    MALFORMED_STREAM = "malformed_stream"
    ERROR_RESULT = "error_result"


@dataclass(frozen=True, slots=True)
class CommandReceipt:
    command_sha256: str
    exit_code: int
    stdout_sha256: str
    stderr_sha256: str
    stdout_bytes: int
    stderr_bytes: int


@dataclass(frozen=True, slots=True)
class ClaudeUsage:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_counters_observed: bool = False

    @property
    def observed(self) -> bool:
        return (
            self.input_tokens > 0
            or self.output_tokens > 0
            or self.cache_read_input_tokens > 0
            or self.cache_creation_input_tokens > 0
        )


@dataclass(frozen=True, slots=True)
class ClaudeResult:
    receipt: CommandReceipt
    result_sha256: str
    result_bytes: int
    subtype: str
    num_turns: int
    duration_ms: int
    usage: ClaudeUsage


@dataclass(frozen=True, slots=True)
class ClaudeVersion:
    version: str
    receipt: CommandReceipt


@dataclass(frozen=True, slots=True)
class ClaudeInvocation:
    prompt: str
    model: str
    output_format: ClaudeOutputFormat
    timeout_seconds: float
    working_directory: Path
    environment: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class ClaudeRoute:
    endpoint: str
    model: str
    stream: bool


@dataclass(frozen=True, slots=True)
class IsolatedClaudeEnvironment:
    root: Path
    home: Path
    config_directory: Path
    workspace: Path
    environment: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class IsolatedMaxSubscriptionEnvironment:
    root: Path
    home: Path
    config_directory: Path
    environment: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class PersistenceDigest:
    sha256: str
    file_count: int


@dataclass(frozen=True, slots=True)
class ClaudePersistenceSnapshot:
    credentials: PersistenceDigest
    settings: PersistenceDigest
    history: PersistenceDigest
    transcripts: PersistenceDigest
    sessions: PersistenceDigest
    projects: PersistenceDigest
    user_metadata: PersistenceDigest


@dataclass(frozen=True, slots=True)
class ClaudePreflight:
    version: ClaudeVersion
    result: ClaudeResult
    before: ClaudePersistenceSnapshot
    after: ClaudePersistenceSnapshot
    isolated_before: ClaudePersistenceSnapshot
    isolated_after: ClaudePersistenceSnapshot
    temporary_state_removed: bool


@dataclass(slots=True)
class ClaudeDriverError(Exception):
    reason: ClaudeDriverFailure
    receipt: CommandReceipt | None = None

    @override
    def __str__(self) -> str:
        return f"Claude driver failure: {self.reason.value}"


class _OutputUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cache_read_input_tokens: int = Field(default=0, ge=0)
    cache_creation_input_tokens: int = Field(default=0, ge=0)


class _ModelUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    input_tokens: int = Field(default=0, alias="inputTokens", ge=0)
    output_tokens: int = Field(default=0, alias="outputTokens", ge=0)
    cache_read_input_tokens: int = Field(default=0, alias="cacheReadInputTokens", ge=0)
    cache_creation_input_tokens: int = Field(
        default=0,
        alias="cacheCreationInputTokens",
        ge=0,
    )


class _ResultEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: str = Field(alias="type")
    subtype: str
    is_error: bool
    result: str
    num_turns: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    usage: _OutputUsage = Field(default_factory=_OutputUsage)
    model_usage: Mapping[str, _ModelUsage] = Field(default_factory=dict, alias="modelUsage")


class _StreamEnvelope(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="ignore", frozen=True, strict=True)

    event_type: str = Field(alias="type")


class ClaudeDriver:
    binary: Path

    def __init__(self, binary: Path) -> None:
        self.binary = binary

    def verify_version(
        self, environment: Mapping[str, str], working_directory: Path
    ) -> ClaudeVersion:
        completed = self._execute(
            (str(self.binary), "--version"),
            environment,
            working_directory,
            10.0,
        )
        version = _parse_version(completed.stdout)
        if version != CLAUDE_CODE_VERSION:
            raise ClaudeDriverError(
                reason=ClaudeDriverFailure.VERSION_MISMATCH,
                receipt=completed.receipt,
            )
        return ClaudeVersion(version=version, receipt=completed.receipt)

    def run(self, invocation: ClaudeInvocation) -> ClaudeResult:
        completed = self._execute(
            _command(self.binary, invocation),
            invocation.environment,
            invocation.working_directory,
            invocation.timeout_seconds,
        )
        match invocation.output_format:
            case ClaudeOutputFormat.JSON:
                envelope = _parse_result(completed.stdout, ClaudeDriverFailure.MALFORMED_JSON)
            case ClaudeOutputFormat.STREAM_JSON:
                envelope = _parse_stream(completed.stdout)
        if envelope.is_error:
            raise ClaudeDriverError(
                reason=ClaudeDriverFailure.ERROR_RESULT,
                receipt=completed.receipt,
            )
        if envelope.result == "":
            raise ClaudeDriverError(
                reason=ClaudeDriverFailure.MALFORMED_JSON,
                receipt=completed.receipt,
            )
        model_uncached_input_tokens = sum(
            item.input_tokens for item in envelope.model_usage.values()
        )
        model_output_tokens = sum(item.output_tokens for item in envelope.model_usage.values())
        model_cache_read_input_tokens = sum(
            item.cache_read_input_tokens for item in envelope.model_usage.values()
        )
        model_cache_creation_input_tokens = sum(
            item.cache_creation_input_tokens for item in envelope.model_usage.values()
        )
        model_total_input_tokens = (
            model_uncached_input_tokens
            + model_cache_read_input_tokens
            + model_cache_creation_input_tokens
        )
        aggregate_cache_fields = {
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        }
        aggregate_cache_counters_observed = bool(
            aggregate_cache_fields & envelope.usage.model_fields_set
        )
        model_cache_counters_observed = any(
            bool(aggregate_cache_fields & item.model_fields_set)
            for item in envelope.model_usage.values()
        )
        cache_read_input_tokens = max(
            envelope.usage.cache_read_input_tokens,
            model_cache_read_input_tokens,
        )
        cache_creation_input_tokens = max(
            envelope.usage.cache_creation_input_tokens,
            model_cache_creation_input_tokens,
        )
        aggregate_input_tokens = (
            envelope.usage.input_tokens
            + envelope.usage.cache_read_input_tokens
            + envelope.usage.cache_creation_input_tokens
        )
        usage = ClaudeUsage(
            input_tokens=max(aggregate_input_tokens, model_total_input_tokens),
            output_tokens=envelope.usage.output_tokens or model_output_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_counters_observed=(
                aggregate_cache_counters_observed or model_cache_counters_observed
            ),
        )
        return ClaudeResult(
            receipt=completed.receipt,
            result_sha256=_digest(envelope.result.encode()),
            result_bytes=len(envelope.result.encode()),
            subtype=envelope.subtype,
            num_turns=envelope.num_turns,
            duration_ms=envelope.duration_ms,
            usage=usage,
        )

    def preflight(
        self,
        working_directory: Path,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> ClaudePreflight:
        host_environment = max_subscription_environment(os.environ)
        before = capture_host_persistence(host_environment)
        with isolated_max_subscription_environment(host_environment) as isolation:
            root = isolation.root
            isolated_before = capture_host_persistence(isolation.environment)
            version = self.verify_version(isolation.environment, working_directory)
            result = self.run(
                ClaudeInvocation(
                    prompt="hi",
                    model="",
                    output_format=ClaudeOutputFormat.JSON,
                    timeout_seconds=timeout_seconds,
                    working_directory=working_directory,
                    environment=isolation.environment,
                )
            )
            isolated_after = capture_host_persistence(isolation.environment)
        return ClaudePreflight(
            version=version,
            result=result,
            before=before,
            after=capture_host_persistence(host_environment),
            isolated_before=isolated_before,
            isolated_after=isolated_after,
            temporary_state_removed=not root.exists(),
        )

    def _execute(
        self,
        command: tuple[str, ...],
        environment: Mapping[str, str],
        working_directory: Path,
        timeout_seconds: float,
    ) -> _CompletedCommand:
        executable = _resolve_executable(self.binary, environment)
        if executable is None:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.MISSING_BINARY)
        executable_command = (str(executable), *command[1:])
        try:
            completed = _run_process(
                executable_command,
                environment,
                working_directory,
                timeout_seconds,
            )
        except FileNotFoundError:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.MISSING_BINARY) from None
        except _ProcessTimeoutError as error:
            receipt = _receipt(executable_command, -1, error.stdout, error.stderr)
            raise ClaudeDriverError(reason=ClaudeDriverFailure.TIMED_OUT, receipt=receipt) from None
        receipt = _receipt(
            executable_command,
            completed.exit_code,
            completed.stdout,
            completed.stderr,
        )
        if completed.exit_code < 0:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.INTERRUPTED, receipt=receipt)
        if completed.exit_code != 0:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.NONZERO_EXIT, receipt=receipt)
        if completed.stderr:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.UNEXPECTED_STDERR, receipt=receipt)
        return _CompletedCommand(stdout=completed.stdout, receipt=receipt)


@dataclass(frozen=True, slots=True)
class _CompletedCommand:
    stdout: bytes
    receipt: CommandReceipt


@dataclass(frozen=True, slots=True)
class _ProcessOutput:
    exit_code: int
    stdout: bytes
    stderr: bytes


@dataclass(frozen=True, slots=True)
class _ProcessTimeoutError(Exception):
    stdout: bytes
    stderr: bytes


@contextmanager
def isolated_max_subscription_environment(
    inherited_environment: Mapping[str, str],
) -> Iterator[IsolatedMaxSubscriptionEnvironment]:
    source_home = Path(inherited_environment.get("HOME", str(Path.home())))
    source_config = Path(
        inherited_environment.get("CLAUDE_CONFIG_DIR", str(source_home / ".claude"))
    )
    with tempfile.TemporaryDirectory(prefix="headroom-claude-max-") as temporary:
        root = Path(temporary)
        home = root / "home"
        config_directory = root / "claude-config"
        cache_directory = root / "cache"
        data_directory = root / "data"
        state_directory = root / "state"
        runtime_directory = root / "runtime"
        temporary_directory = root / "tmp"
        for directory in (
            home,
            config_directory,
            cache_directory,
            data_directory,
            state_directory,
            runtime_directory,
            temporary_directory,
        ):
            directory.mkdir()
        source_credentials = source_config / ".credentials.json"
        if source_credentials.is_file():
            credentials = config_directory / ".credentials.json"
            _ = credentials.write_bytes(source_credentials.read_bytes())
            credentials.chmod(0o600)
        environment = max_subscription_environment(inherited_environment)
        environment.update(
            {
                "HOME": str(home),
                "USERPROFILE": str(home),
                "XDG_CACHE_HOME": str(cache_directory),
                "XDG_CONFIG_HOME": str(root / "config"),
                "XDG_DATA_HOME": str(data_directory),
                "XDG_RUNTIME_DIR": str(runtime_directory),
                "XDG_STATE_HOME": str(state_directory),
                "TMPDIR": str(temporary_directory),
                "CLAUDE_CONFIG_DIR": str(config_directory),
            }
        )
        yield IsolatedMaxSubscriptionEnvironment(
            root=root,
            home=home,
            config_directory=config_directory,
            environment=environment,
        )


@contextmanager
def isolated_claude_environment(
    route: ClaudeRoute, inherited_environment: Mapping[str, str]
) -> Iterator[IsolatedClaudeEnvironment]:
    with tempfile.TemporaryDirectory(prefix="headroom-task-10-claude-") as temporary:
        root = Path(temporary)
        home = root / "home"
        config_directory = root / "claude-config"
        workspace = root / "workspace"
        for directory in (home, config_directory, workspace):
            directory.mkdir()
        environment = {
            key: value
            for key, value in inherited_environment.items()
            if key in _BEDROCK_INHERITED_ENVIRONMENT_KEYS
        }
        environment.update(
            {
                "HOME": str(home),
                "USERPROFILE": str(home),
                "XDG_CACHE_HOME": str(home / ".cache"),
                "XDG_CONFIG_HOME": str(home / ".config"),
                "CLAUDE_CONFIG_DIR": str(config_directory),
                "CLAUDE_CODE_USE_BEDROCK": "1",
                "ANTHROPIC_BEDROCK_BASE_URL": route.endpoint,
                "ANTHROPIC_MODEL": route.model,
                "AWS_ACCESS_KEY_ID": "TWINCLAUDEACCESS",
                "AWS_SECRET_ACCESS_KEY": "twin-claude-secret",
                "AWS_SESSION_TOKEN": "twin-claude-session",
                "AWS_REGION": "us-east-1",
                "AWS_DEFAULT_REGION": "us-east-1",
                "AWS_EC2_METADATA_DISABLED": "true",
                "NO_PROXY": "127.0.0.1,localhost",
            }
        )
        if route.stream:
            environment["CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK"] = "1"
        yield IsolatedClaudeEnvironment(
            root=root,
            home=home,
            config_directory=config_directory,
            workspace=workspace,
            environment=environment,
        )


def capture_host_persistence(environment: Mapping[str, str]) -> ClaudePersistenceSnapshot:
    home = Path(environment.get("HOME", str(Path.home())))
    config_directory = Path(environment.get("CLAUDE_CONFIG_DIR", str(home / ".claude")))
    return ClaudePersistenceSnapshot(
        credentials=_path_digest(config_directory / ".credentials.json"),
        settings=_path_digest(config_directory / "settings.json"),
        history=_path_digest(config_directory / "history.jsonl"),
        transcripts=_path_digest(config_directory / "transcripts"),
        sessions=_path_digest(config_directory / "sessions"),
        projects=_path_digest(config_directory / "projects"),
        user_metadata=_path_digest(home / ".claude.json"),
    )


def max_subscription_environment(inherited_environment: Mapping[str, str]) -> dict[str, str]:
    return {
        key: value
        for key, value in inherited_environment.items()
        if key in _MAX_SUBSCRIPTION_ENVIRONMENT_KEYS
    }


def _command(binary: Path, invocation: ClaudeInvocation) -> tuple[str, ...]:
    command = [
        str(binary),
        "--print",
        "--output-format",
        invocation.output_format.value,
        "--no-session-persistence",
        "--exclude-dynamic-system-prompt-sections",
        "--safe-mode",
        "--tools",
        "",
    ]
    if invocation.output_format is ClaudeOutputFormat.STREAM_JSON:
        command.append("--verbose")
    if invocation.model != "":
        command.extend(("--model", invocation.model))
    command.extend(("--", invocation.prompt))
    return tuple(command)


def _parse_version(payload: bytes) -> str:
    try:
        decoded = payload.decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""
    match = _VERSION_PATTERN.fullmatch(decoded)
    return "" if match is None else match.group("version")


def _parse_result(payload: bytes, reason: ClaudeDriverFailure) -> _ResultEnvelope:
    try:
        envelope = _ResultEnvelope.model_validate_json(payload)
    except ValidationError:
        raise ClaudeDriverError(reason=reason) from None
    if envelope.event_type != "result":
        raise ClaudeDriverError(reason=reason)
    return envelope


def _parse_stream(payload: bytes) -> _ResultEnvelope:
    try:
        lines = tuple(line for line in payload.decode("utf-8").splitlines() if line != "")
    except UnicodeDecodeError:
        raise ClaudeDriverError(reason=ClaudeDriverFailure.MALFORMED_STREAM) from None
    terminal: _ResultEnvelope | None = None
    for line in lines:
        try:
            event = _StreamEnvelope.model_validate_json(line)
        except ValidationError:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.MALFORMED_STREAM) from None
        if terminal is not None:
            raise ClaudeDriverError(reason=ClaudeDriverFailure.MALFORMED_STREAM)
        match event.event_type:
            case "result":
                terminal = _parse_result(line.encode(), ClaudeDriverFailure.MALFORMED_STREAM)
            case _:
                pass
    if terminal is None:
        raise ClaudeDriverError(reason=ClaudeDriverFailure.MALFORMED_STREAM)
    return terminal


def _receipt(
    command: tuple[str, ...], exit_code: int, stdout: bytes, stderr: bytes
) -> CommandReceipt:
    return CommandReceipt(
        command_sha256=_digest("\0".join(command).encode()),
        exit_code=exit_code,
        stdout_sha256=_digest(stdout),
        stderr_sha256=_digest(stderr),
        stdout_bytes=len(stdout),
        stderr_bytes=len(stderr),
    )


def _path_digest(path: Path) -> PersistenceDigest:
    digest = hashlib.sha256()
    if path.is_file():
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
        return PersistenceDigest(sha256=digest.hexdigest(), file_count=1)
    if not path.is_dir():
        return PersistenceDigest(sha256=digest.hexdigest(), file_count=0)
    files = tuple(item for item in sorted(path.rglob("*")) if item.is_file())
    for item in files:
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(item.read_bytes())
    return PersistenceDigest(sha256=digest.hexdigest(), file_count=len(files))


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _resolve_executable(binary: Path, environment: Mapping[str, str]) -> Path | None:
    if binary.is_absolute() or "/" in str(binary):
        return binary if binary.is_file() else None
    resolved = shutil.which(str(binary), path=environment.get("PATH"))
    return Path(resolved) if resolved is not None else None


def _run_process(
    command: tuple[str, ...],
    environment: Mapping[str, str],
    working_directory: Path,
    timeout_seconds: float,
) -> _ProcessOutput:
    with subprocess.Popen(  # noqa: S603 - command has no shell and the binary is resolved first
        command,
        cwd=working_directory,
        env=dict(environment),
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            raise _ProcessTimeoutError(stdout=stdout, stderr=stderr) from None
        return _ProcessOutput(exit_code=process.returncode, stdout=stdout, stderr=stderr)
