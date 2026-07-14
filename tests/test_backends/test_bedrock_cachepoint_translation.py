"""cache_control markers surviving Headroom's conversion must become Bedrock cachePoint.

Request-body-level verification of the full marker chain (fork issue #2,
upstream #1345 / #2151): LiteLLMBackend converts Anthropic-schema input to
OpenAI format, then LiteLLM's own Bedrock Converse transforms turn preserved
``cache_control`` markers into ``cachePoint`` blocks. These tests run the
pinned LiteLLM's transform functions directly over the backend's converted
output — no AWS access required — so a LiteLLM bump that changes cachePoint
behaviour fails loudly here.
"""

from __future__ import annotations

from typing import Any

from tests._dotenv import importorskip_no_env_leak

importorskip_no_env_leak("litellm")

from litellm import AmazonConverseConfig  # noqa: E402
from litellm.litellm_core_utils.prompt_templates.factory import (  # noqa: E402
    _bedrock_converse_messages_pt,
    _bedrock_tools_pt,
)

from headroom.backends.litellm import (  # noqa: E402
    LiteLLMBackend,
    _convert_anthropic_tool,
    _system_to_openai_content,
)

CC = {"type": "ephemeral"}
# Region-prefixed, undated id — the shape Claude Code + inference profiles use.
MODEL = "us.anthropic.claude-sonnet-4-6"


def _backend() -> LiteLLMBackend:
    return object.__new__(LiteLLMBackend)  # conversion methods need no state


def _convert(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return LiteLLMBackend._convert_messages_for_litellm(_backend(), messages)


def _to_bedrock(converted: list[dict[str, Any]]) -> list[Any]:
    return _bedrock_converse_messages_pt(
        messages=converted, model=MODEL, llm_provider="bedrock_converse"
    )


def _count_cache_points(obj: Any) -> int:
    """Recursively count cachePoint blocks in a Bedrock payload fragment."""
    if isinstance(obj, dict):
        return ("cachePoint" in obj) + sum(_count_cache_points(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_cache_points(v) for v in obj)
    return 0


class TestSystemMarkerToCachePoint:
    def test_system_block_marker_becomes_system_cachepoint(self) -> None:
        system = [
            {"type": "text", "text": "you are helpful", "cache_control": CC},
            {"type": "text", "text": "suffix"},
        ]
        openai_system = {"role": "system", "content": _system_to_openai_content(system)}
        remaining, system_blocks = AmazonConverseConfig()._transform_system_message(
            [openai_system, {"role": "user", "content": "hi"}], model=MODEL
        )
        assert all(m["role"] != "system" for m in remaining)
        # text("you are helpful"), cachePoint, text("suffix")
        assert [("cachePoint" in b) for b in system_blocks] == [False, True, False]

    def test_system_ttl_survives_headroom_and_reaches_cachepoint(self) -> None:
        # LiteLLM 1.88.1 forwards ttl only for Claude 4.5/4.6/4.7 name patterns
        # (is_claude_4_5_on_bedrock); e.g. opus-4-8 silently degrades to the
        # default 5m. sonnet-4-6 is matched, so ttl must round-trip here.
        cc_1h = {"type": "ephemeral", "ttl": "1h"}
        blocks = _system_to_openai_content([{"type": "text", "text": "s", "cache_control": cc_1h}])
        assert blocks[0]["cache_control"] == cc_1h, "Headroom must preserve ttl verbatim"
        _, system_blocks = AmazonConverseConfig()._transform_system_message(
            [{"role": "system", "content": blocks}, {"role": "user", "content": "hi"}],
            model=MODEL,
        )
        cache_points = [b for b in system_blocks if "cachePoint" in b]
        assert len(cache_points) == 1
        assert cache_points[0]["cachePoint"].get("ttl") == "1h"


class TestMessageMarkerToCachePoint:
    def test_user_text_marker_inserts_cachepoint_after_block(self) -> None:
        converted = _convert(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "big doc", "cache_control": CC},
                        {"type": "text", "text": "question"},
                    ],
                }
            ]
        )
        bedrock = _to_bedrock(converted)
        assert bedrock[0]["role"] == "user"
        flags = [("cachePoint" in b) for b in bedrock[0]["content"]]
        # doc, cachePoint, question — marker position preserved
        assert flags == [False, True, False]

    def test_tool_result_block_marker_lands_in_tool_result_turn(self) -> None:
        converted = _convert(
            [
                {"role": "user", "content": "run ls"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "bash", "input": {"cmd": "ls"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "text", "text": "rows"}],
                            "cache_control": CC,
                        }
                    ],
                },
            ]
        )
        bedrock = _to_bedrock(converted)
        tool_turns = [
            m for m in bedrock if any("toolResult" in b for b in m.get("content", []))
        ]
        assert tool_turns, "expected a toolResult turn"
        assert any("cachePoint" in b for b in tool_turns[-1]["content"])

    def test_tool_result_inner_block_marker_also_lands(self) -> None:
        converted = _convert(
            [
                {"role": "user", "content": "run ls"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t2", "name": "bash", "input": {"cmd": "ls"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t2",
                            "content": [
                                {"type": "text", "text": "rows", "cache_control": CC}
                            ],
                        }
                    ],
                },
            ]
        )
        bedrock = _to_bedrock(converted)
        assert _count_cache_points(bedrock) == 1

    def test_assistant_text_marker_becomes_cachepoint(self) -> None:
        # Empirically verified against LiteLLM 1.88.1: assistant text-block
        # markers ARE translated (cachePoint appended after the text block),
        # same as user blocks. Pinned here so a LiteLLM bump that regresses
        # assistant-side translation fails loudly.
        converted = _convert(
            [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "long answer", "cache_control": CC}],
                },
            ]
        )
        bedrock = _to_bedrock(converted)
        assistant_turn = bedrock[-1]
        assert assistant_turn["role"] == "assistant"
        assert [("cachePoint" in b) for b in assistant_turn["content"]] == [False, True]


class TestToolsMarkerToCachePoint:
    def test_tool_cache_control_appends_cachepoint_tool_block(self) -> None:
        tool = {
            "name": "search",
            "description": "search things",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": CC,
        }
        bedrock_tools = _bedrock_tools_pt([_convert_anthropic_tool(tool)], model=MODEL)
        assert len(bedrock_tools) == 2
        assert "toolSpec" in bedrock_tools[0]
        assert "cachePoint" in bedrock_tools[1]

    def test_tool_without_marker_gets_no_cachepoint(self) -> None:
        tool = {"name": "search", "input_schema": {"type": "object", "properties": {}}}
        bedrock_tools = _bedrock_tools_pt([_convert_anthropic_tool(tool)], model=MODEL)
        assert len(bedrock_tools) == 1


class TestNoMarkerGolden:
    """No-marker requests must keep the legacy flattened forms byte-identical.

    If these joins ever change, every existing deployment's provider cache is
    busted once on upgrade (fork issue #2, principle 2).
    """

    def test_system_join_is_space_separated(self) -> None:
        system = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
        assert _system_to_openai_content(system) == "a b"

    def test_message_join_is_newline_and_no_cachepoint_anywhere(self) -> None:
        converted = _convert(
            [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "r"}]},
            ]
        )
        assert converted[0]["content"] == "x\ny"
        assert _count_cache_points(_to_bedrock(converted)) == 0


class TestMarkerBudget:
    def test_conversion_never_invents_markers_and_four_stay_four(self) -> None:
        # Bedrock allows at most 4 cachePoints per request. Headroom must
        # forward exactly what the client sent — here 4 markers spread over
        # system, tools, a text turn, and the tail tool_result.
        system_blocks_in = [{"type": "text", "text": "sys", "cache_control": CC}]
        tools_in = [
            {
                "name": "bash",
                "input_schema": {"type": "object", "properties": {}},
                "cache_control": CC,
            }
        ]
        messages_in = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "context", "cache_control": CC}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t9", "name": "bash", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t9",
                        "content": "out",
                        "cache_control": CC,
                    }
                ],
            },
        ]

        _, system_blocks = AmazonConverseConfig()._transform_system_message(
            [
                {"role": "system", "content": _system_to_openai_content(system_blocks_in)},
                *_convert(messages_in),
            ],
            model=MODEL,
        )
        bedrock_messages = _to_bedrock(_convert(messages_in))
        bedrock_tools = _bedrock_tools_pt(
            [_convert_anthropic_tool(t) for t in tools_in], model=MODEL
        )

        total = (
            _count_cache_points(system_blocks)
            + _count_cache_points(bedrock_messages)
            + _count_cache_points(bedrock_tools)
        )
        assert total == 4
