from __future__ import annotations

from typing import Final, Literal, TypedDict

import httpx
from litellm import completion

from tests.bedrock_twin.app import TwinConfig
from tests.bedrock_twin.drivers import LoopbackSocketGuard
from tests.bedrock_twin.drivers.botocore_driver import DecodedCompletion
from tests.bedrock_twin.drivers.litellm_driver import (
    MODEL,
    decode_completion_response,
    runtime_environment,
)
from tests.bedrock_twin.reporting import LedgerSnapshot
from tests.bedrock_twin.server import running_server

ISSUE_3_COMMITS = (
    "a7293cacfbfac5cdf0a24478362e8d7886e86ef1",
    "9d41fefd191ee41d0a7d5ed326ab9421c6f08810",
)


class CacheControl(TypedDict):
    type: Literal["ephemeral"]


CACHE_CONTROL: Final[CacheControl] = {"type": "ephemeral"}


def _ledger(base_url: str) -> LedgerSnapshot:
    with httpx.Client() as client:
        response = client.get(f"{base_url}/__twin/ledger")
    _ = response.raise_for_status()
    return LedgerSnapshot.model_validate_json(response.content)


def _issue_3_four_marker_result(runtime_endpoint: str) -> DecodedCompletion:
    return decode_completion_response(
        completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "stable system contract",
                            "cache_control": CACHE_CONTROL,
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "run the compatibility tool",
                            "cache_control": CACHE_CONTROL,
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tool-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "tool-1",
                    "content": [
                        {
                            "type": "text",
                            "text": "tool result",
                            "cache_control": CACHE_CONTROL,
                        }
                    ],
                },
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Look up the compatibility fixture",
                        "parameters": {"type": "object", "properties": {}},
                    },
                    "cache_control": CACHE_CONTROL,
                }
            ],
            max_tokens=2,
            aws_bedrock_runtime_endpoint=runtime_endpoint,
        )
    )


def _issue_3_one_hour_result(runtime_endpoint: str) -> DecodedCompletion:
    return decode_completion_response(
        completion(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": "stable one-hour contract",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                },
                {"role": "user", "content": "repeat the compatibility request"},
            ],
            max_tokens=2,
            aws_bedrock_runtime_endpoint=runtime_endpoint,
        )
    )


def test_issue_3_four_marker_boundary_contract_reaches_twin() -> None:
    # Given: the four-marker OpenAI boundary emitted by the exact issue #3 commits.
    assert ISSUE_3_COMMITS == (
        "a7293cacfbfac5cdf0a24478362e8d7886e86ef1",
        "9d41fefd191ee41d0a7d5ed326ab9421c6f08810",
    )
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with runtime_environment(twin.base_url):
            # When: pinned LiteLLM translates all four markers through Converse.
            result = _issue_3_four_marker_result(twin.base_url)
        ledger = _ledger(twin.base_url)

    # Then: the public surface accepts the marker budget without inventing a fifth.
    assert result.text == "TWIN_OK"
    assert result.usage.cache_write_input_tokens > 0
    assert tuple(report.operation for report in ledger.reports) == ("Converse",)
    assert tuple(event.bucket for event in ledger.ledger.events) == ("write",)
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)


def test_issue_3_one_hour_boundary_replays_as_cache_read() -> None:
    # Given: the issue #3 system marker with its one-hour TTL preserved.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with runtime_environment(twin.base_url):
            # When: pinned LiteLLM repeats the same boundary through Converse.
            first = _issue_3_one_hour_result(twin.base_url)
            second = _issue_3_one_hour_result(twin.base_url)
        ledger = _ledger(twin.base_url)

    # Then: the twin records the deterministic write-to-read transition.
    assert first.text == second.text == "TWIN_OK"
    assert first.usage.cache_write_input_tokens > 0
    assert second.usage.cache_read_input_tokens > 0
    assert tuple(report.operation for report in ledger.reports) == ("Converse", "Converse")
    assert tuple(event.bucket for event in ledger.ledger.events) == ("write", "read")
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)


def test_issue_3_no_marker_boundary_retains_legacy_non_cache_route() -> None:
    # Given: the issue #3 legacy boundary with no cache marker.
    with running_server(TwinConfig()) as twin, LoopbackSocketGuard() as sockets:
        with runtime_environment(twin.base_url):
            # When: pinned LiteLLM sends the flattened message through Converse.
            result = decode_completion_response(
                completion(
                    model=MODEL,
                    messages=[{"role": "user", "content": "legacy request"}],
                    max_tokens=2,
                    aws_bedrock_runtime_endpoint=twin.base_url,
                )
            )
        ledger = _ledger(twin.base_url)

    # Then: the request succeeds without inventing a cache transition.
    assert result.text == "TWIN_OK"
    assert result.usage.cache_write_input_tokens == 0
    assert result.usage.cache_read_input_tokens == 0
    assert tuple(report.operation for report in ledger.reports) == ("Converse",)
    assert ledger.ledger.events == ()
    assert all(destination.host == "127.0.0.1" for destination in sockets.attempted_destinations)
