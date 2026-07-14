from __future__ import annotations

import importlib.metadata
import os
from typing import ClassVar

import httpx
import pytest
from pydantic import BaseModel, ConfigDict

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.drivers import LoopbackSocketGuard
from tests.bedrock_twin.drivers.botocore_driver import DecodedUsage
from tests.bedrock_twin.drivers.litellm_driver import (
    LITELLM_VERSION,
    LiteLLMDriverConfigurationError,
    LiteLLMDriverDecodeError,
    LiteLLMTwinDriver,
    decode_completion_response,
    decode_stream_chunks,
    runtime_environment,
)
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.server import running_server


class _DumpMessage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    content: str | None = None


class _DumpChoice(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    message: _DumpMessage | None = None
    delta: _DumpMessage | None = None


class _DumpUsage(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class _DumpResponse(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    choices: list[_DumpChoice]
    usage: _DumpUsage | None = None


def _ledger(base_url: str) -> LedgerSnapshot:
    with httpx.Client() as client:
        response = client.get(f"{base_url}/__twin/ledger")
    _ = response.raise_for_status()
    return LedgerSnapshot.model_validate_json(response.content)


def test_litellm_driver_interoperability_converse_cache_usage() -> None:
    # Given: a live signed twin and no pre-existing runtime endpoint override.
    original_endpoint = os.environ.pop("AWS_BEDROCK_RUNTIME_ENDPOINT", None)
    try:
        with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
            with LiteLLMTwinDriver(twin.base_url) as driver:
                # When: the pinned public completion API sends the cache-marked request.
                completion = driver.completion()
                runtime_endpoint = driver.runtime_endpoint
            ledger = _ledger(twin.base_url)
    finally:
        if original_endpoint is not None:
            os.environ["AWS_BEDROCK_RUNTIME_ENDPOINT"] = original_endpoint

    # Then: runtime endpoint routing, cache accounting, decoded text, and sockets are exact.
    assert runtime_endpoint == twin.base_url
    assert completion.text == "TWIN_OK"
    assert completion.usage == DecodedUsage(
        input_tokens=12,
        cache_write_input_tokens=1200,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert ledger.request_count == 1
    assert ledger.reports[0].operation == "Converse"
    assert ledger.ledger.events[0].cache_write_tokens == 1200
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)
    assert os.environ.get("AWS_BEDROCK_RUNTIME_ENDPOINT") == original_endpoint


def test_litellm_driver_interoperability_streams_public_completion_with_final_usage() -> None:
    # Given: a signed loopback twin and the public LiteLLM streaming surface.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with LiteLLMTwinDriver(twin.base_url) as driver:
            # When: streaming completion consumes all chunks through the public iterator.
            completion = driver.streaming_completion()
        ledger = _ledger(twin.base_url)

    # Then: the emitted token and terminal usage equal the synthetic ConverseStream contract.
    assert completion.text == "TWIN_OK"
    assert completion.usage == DecodedUsage(
        input_tokens=12,
        cache_write_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=2,
    )
    assert ledger.request_count == 1
    assert ledger.reports[0].operation == "ConverseStream"
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)


def test_litellm_driver_pins_the_local_cost_map_and_declared_runtime_version() -> None:
    # Given: the installed isolated test project.
    # When: the driver exposes its dependency contract before importing LiteLLM.
    installed_version = importlib.metadata.version("litellm")

    # Then: network-free local pricing and the pinned package version are both explicit.
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"
    assert LITELLM_VERSION == installed_version == "1.88.1"


def test_litellm_driver_scopes_matching_runtime_and_control_endpoint_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: ambient Bedrock endpoint settings that must not influence the twin request.
    twin_endpoint = "http://127.0.0.1:49152"
    conflicting_endpoint = "http://203.0.113.1:9"
    monkeypatch.setenv("AWS_BEDROCK_RUNTIME_ENDPOINT", conflicting_endpoint)
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK", conflicting_endpoint)
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", conflicting_endpoint)

    # When / Then: conflicting endpoint controls are rejected before a network call.
    with (
        pytest.raises(LiteLLMDriverConfigurationError, match="conflicting_bedrock_endpoint"),
        runtime_environment(twin_endpoint),
    ):
        pass

    # Then: the caller-owned conflicting controls remain unchanged after rejection.
    assert os.environ["AWS_BEDROCK_RUNTIME_ENDPOINT"] == conflicting_endpoint
    assert os.environ["AWS_ENDPOINT_URL_BEDROCK"] == conflicting_endpoint
    assert os.environ["AWS_ENDPOINT_URL_BEDROCK_RUNTIME"] == conflicting_endpoint


def test_litellm_driver_decodes_stream_usage_from_validated_terminal_chunk() -> None:
    # Given: Pydantic-validated public-stream-shaped chunks with non-fixture terminal usage.
    chunks = iter(
        (
            _DumpResponse(choices=[_DumpChoice(delta=_DumpMessage(content="TWIN_OK"))]),
            _DumpResponse(
                choices=[],
                usage=_DumpUsage(
                    prompt_tokens=99,
                    completion_tokens=7,
                    cache_creation_input_tokens=11,
                    cache_read_input_tokens=3,
                ),
            ),
        )
    )

    # When: the driver consumes the chunks at its Pydantic response boundary.
    completion = decode_stream_chunks(chunks)

    # Then: the validated terminal usage, including cache buckets, is preserved exactly.
    assert completion.text == "TWIN_OK"
    assert completion.usage == DecodedUsage(
        input_tokens=85,
        cache_write_input_tokens=11,
        cache_read_input_tokens=3,
        output_tokens=7,
    )


def test_litellm_driver_rejects_empty_completion_choices_with_typed_decode_error() -> None:
    # Given: a Pydantic-validated public completion dump without a selectable choice.
    response = _DumpResponse(choices=[])

    # When / Then: the response boundary maps it to the driver's typed decode error.
    with pytest.raises(LiteLLMDriverDecodeError, match="invalid_completion_response"):
        _ = decode_completion_response(response)
