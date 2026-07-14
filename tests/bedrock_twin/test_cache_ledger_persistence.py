from __future__ import annotations

import pytest

from tests.bedrock_twin.cache_ledger import (
    CacheLedger,
    CacheLedgerError,
    CacheLedgerErrorReason,
)
from tests.bedrock_twin.cache_policy import CACHE_POLICY


def _event(*, sequence: int, at: int) -> str:
    return (
        f'{{"sequence":{sequence},"bucket":"write","reason":"first_write",'
        f'"at":{at},"expires_at":{at + 300},"cache_read_tokens":0,'
        '"cache_write_tokens":1200}'
    )


def _ledger_payload(events: tuple[str, ...]) -> str:
    return (
        '{"policy_version":"bedrock-cache-policy/v1","entries":[],"events":['
        f'{",".join(events)}]}}'
    )


@pytest.mark.parametrize(
    "events",
    [
        (_event(sequence=2, at=1), _event(sequence=1, at=2)),
        (_event(sequence=1, at=1), _event(sequence=3, at=2)),
        (_event(sequence=1, at=2), _event(sequence=2, at=1)),
    ],
)
def test_reload_rejects_semantically_out_of_order_persisted_events(
    events: tuple[str, ...],
) -> None:
    payload = _ledger_payload(events)

    with pytest.raises(CacheLedgerError) as captured_error:
        _ = CacheLedger.from_json(payload, CACHE_POLICY)

    assert captured_error.value.reason is CacheLedgerErrorReason.MALFORMED_LEDGER
