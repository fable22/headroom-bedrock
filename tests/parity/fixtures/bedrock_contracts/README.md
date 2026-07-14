# Bedrock Contract Fixtures

These committed fixtures define AWS-free, synthetic contract inputs for the
Bedrock contract twin. They are `synthetic-contract` evidence, not recordings,
provider tokenizer results, billing records, or claims about AWS internals.

Each fixture is listed in `manifest.json`, uses schema version
`bedrock-contract/v1`, and cites the applicable tracker:
`https://github.com/fable22/headroom-bedrock/issues/4`.

The two initial routes are deliberately separate:

- `IM-01.json` covers the Claude-native InvokeModel shape. Source:
  https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html
- `CV-01.json` covers the normalized Converse shape. Source:
  https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html

All authorization and security-token placeholders must be `[REDACTED]` and
must appear in the fixture redaction receipt. Prompt text is inert fixture data.
