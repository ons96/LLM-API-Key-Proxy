# Error details: what a caller sees

Two kinds of failure reach a client, and they are handled differently on
purpose. This page records the decision so a future change does not quietly
undo it.

## Provider failures get the provider's sentence

When the provider answers with a status that describes the request (400, 401,
403, 404, 429, 5xx), the gateway passes that status through and the client
reads a fixed phrase for it, from `_FORWARDED_STATUS_DETAILS` in
`src/proxy_app/main.py`:

| Status | What the caller reads |
| --- | --- |
| 400 | the request was rejected by the provider |
| 401 | the provider rejected the credentials |
| 403 | the provider refused access to this model |
| 404 | the provider does not carry this model |
| 429 | the provider rate limited this request |
| 5xx | the provider failed to answer |

A 404 is forwarded rather than flattened to 500 because a model the provider
does not carry is permanent. As a 500 it reads as a transient fault, so clients
retry it and finally report something unrelated ("high demand", "connection
reset").

Provider messages are still forwarded verbatim on the adapter error paths
(`provider_adapter.py`, `outcomes_api.py`, `client.py`) because there the
sentence is the answer: "model not found", "payment required". Removing it
would leave every client, including the harnesses in this workspace, unable to
say why a call failed.

## Gateway failures get a fixed phrase

A 500 raised by this process is a bug here, not an answer from the provider.
`str(exc)` on that path is a `KeyError` repr or an internal file path, which
tells the caller nothing and echoes internals. Those sites answer
`an unexpected error occurred inside the gateway` from `_GATEWAY_ERROR_DETAIL`
and log the exception in this process, where an operator can read it.

Covered endpoints: embeddings fallback, TPS stats, token count, cost estimate.

## Streams fail in-band

After the first SSE chunk the HTTP status cannot change any more. A mid-stream
failure therefore emits an `error` event and a `response.failed` event, both
carrying the same fixed phrase, and closes the stream. An exception at that
point would abort the connection and the client would never learn the cause.

## The rule for new code

- `except` on a provider call: map the status, forward a known phrase, log the
  text.
- `except Exception` around local work: fixed phrase, log the text.
- Never interpolate `str(exc)` into a response body. CodeQL reports it as
  `py/stack-trace-exposure`, and it is the same leak whether or not the scanner
  reaches the line.
