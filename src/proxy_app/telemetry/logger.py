"""TelemetryLogger: LiteLLM CustomLogger capturing TTFT/TPS into SQLite WAL.

Zero req-path latency: async hooks enqueue to asyncio.Queue; single _writer_loop
drains in batches of 50. DB on tmpfs (/dev/shm/telemetry.db) for zero disk I/O.

Registration (in main.py after `import litellm`):
    from proxy_app.telemetry import TelemetryLogger
    litellm.callbacks = [TelemetryLogger()]

TPS formulas:
  streaming:    completion_tokens / ((total_ms - ttft_ms) / 1000)
  non-stream:   completion_tokens / (total_ms / 1000)
"""
import asyncio
import datetime
import logging
import os
import re
import sqlite3
import time
import traceback
from typing import Any, Dict, NamedTuple, Optional

try:
    import litellm  # noqa: F401
    from litellm.integrations.custom_logger import CustomLogger
except ImportError:  # allow import without litellm (e.g. schema inspection)
    class CustomLogger:  # type: ignore
        async def async_log_success_event(self, *a, **kw): pass
        async def async_log_failure_event(self, *a, **kw): pass
        async def async_log_stream_event(self, *a, **kw): pass
        def log_pre_api_call(self, *a, **kw): pass
        def log_post_api_call(self, *a, **kw): pass

log = logging.getLogger("telemetry")
log.setLevel(logging.INFO)
if not log.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(asctime)s [telemetry] %(levelname)s %(message)s"))
    log.addHandler(h)

DB_PATH = os.environ.get("TELEMETRY_DB_PATH", "/dev/shm/telemetry.db")
QUEUE_MAX = 10000
BATCH_SIZE = 50
FLUSH_INTERVAL_S = 2.0

# Streamed chunks carrying any of these finish_reason values mark the FINAL
# chunk of a stream (task-board #484). When we see one, we snapshot the true
# completion time so e2e latency (total_ms) is not collapsed to first-token
# (ttft_ms) for streaming responses.
_STREAM_END_REASONS = frozenset(
    {"stop", "length", "tool_calls", "function_call", "content_filter"}
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    ts_start REAL,
    ts_end REAL,
    ts_first_token REAL,
    model TEXT,
    provider TEXT,
    stream INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    ttft_ms REAL,
    total_ms REAL,
    tps REAL,
    cost_usd REAL,
    caller TEXT,
    agent_session TEXT,
    status TEXT,
    error TEXT,
    concrete_provider TEXT,
    concrete_model TEXT,
    waited_for_429 INTEGER DEFAULT 0,
    wait_duration_s REAL
);
CREATE INDEX IF NOT EXISTS idx_ts_start ON llm_events(ts_start);
CREATE INDEX IF NOT EXISTS idx_model ON llm_events(model);
CREATE INDEX IF NOT EXISTS idx_provider ON llm_events(provider);
-- idx_concrete is created AFTER the ALTER TABLE loop in init_db() so it
-- works on pre-#195 DBs that didn't have concrete_provider/concrete_model.

-- Phase 2.A: prompt-cache affinity state. Rendezvous hash of stable prefix
-- (system prompt + tool schemas) → last-seen (provider, model) that served
-- a cache hit. TTL 300s floor (Anthropic default; conservative). Looked up
-- by router_core._prompt_cache_lookup BEFORE the per-candidate fallback
-- loop so the cache-warm candidate gets bumped to index 0 of the sort.
CREATE TABLE IF NOT EXISTS prefix_cache_state (
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    prefix_hash TEXT NOT NULL,
    last_seen_ts INTEGER NOT NULL,
    last_cached_tokens INTEGER DEFAULT 0,
    PRIMARY KEY (provider, model, prefix_hash)
);
CREATE INDEX IF NOT EXISTS idx_prefix_cache_hash ON prefix_cache_state(prefix_hash);
"""

# Columns added post-launch (June 2026, #195 reorder follow-up). Existing
# telemetry DBs get these via ALTER TABLE below; new DBs get them from _SCHEMA.
# Phase 2.A adds cache_creation_tokens + cached_tokens to track prompt-cache
# usage on Anthropic / OpenAI GPT-5.6+ / DeepSeek / Gemini / Groq / Qwen.
_POST_LAUNCH_COLUMNS = [
    ("concrete_provider", "TEXT"),
    ("concrete_model", "TEXT"),
    ("waited_for_429", "INTEGER DEFAULT 0"),
    ("wait_duration_s", "REAL"),
    # Phase 2.A: prompt-cache telemetry. cached_tokens = cache READ count
    # (0.1x-0.5x cost), cache_creation_tokens = cache WRITE count
    # (Anthropic 1.25x-2x base, DeepSeek 1.0x, others free).
    ("cache_creation_tokens", "INTEGER DEFAULT 0"),
    ("cached_tokens", "INTEGER DEFAULT 0"),
    # #1414: routing-decision attribution for the L4 meta-loop (#1411).
    # prompt_category = request_features.TaskClass the request was classified
    # as; policy_target = what routing_policy.yaml said; resolved_target = what
    # was actually called; decision_reason = why they differ (if they do).
    # Metadata-only: short identifiers, never prompt text (see _decision_field).
    ("prompt_category", "TEXT"),
    ("policy_target", "TEXT"),
    ("resolved_target", "TEXT"),
    ("decision_reason", "TEXT"),
]

# Upper bound on a decision field. These are identifiers ("code-gen",
# "groq/llama-3.3-70b"), so anything longer is a bug or an attempt to smuggle
# prompt text into telemetry.
_MAX_DECISION_LEN = 64

# Identifiers only: letters, digits and the separators a category name, model
# id or reason code actually uses. Prose (i.e. prompt text) never matches, so a
# caller that hands us a prompt gets nothing recorded instead of a truncated
# copy of it - truncation alone would still leak the first 64 characters.
_DECISION_VALUE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]*")

_DECISION_FIELDS = (
    "prompt_category",
    "policy_target",
    "resolved_target",
    "decision_reason",
)


def _decision_field(value: Any) -> Optional[str]:
    """Return `value` if it is a short identifier, else None.

    Anything that is not a single identifier-shaped token (spaces, newlines,
    quotes, braces - all the shapes prompt text comes in) is dropped rather
    than stored, so these columns cannot become a prompt-body side channel.
    """
    if not isinstance(value, str):
        return None
    text = value.strip()[:_MAX_DECISION_LEN]
    if not _DECISION_VALUE_RE.fullmatch(text):
        return None
    return text


def routing_decision_metadata(
    prompt_category: Any = None,
    policy_target: Any = None,
    resolved_target: Any = None,
    decision_reason: Any = None,
) -> Dict[str, str]:
    """Build the metadata fragment the dispatch hook (#1413) stashes.

    Merge it into ``litellm_params["metadata"]``; :meth:`TelemetryLogger._enqueue`
    copies whatever survives sanitising into the decision columns. Unset or
    unusable values are dropped rather than written as empty strings.
    """
    out: Dict[str, str] = {}
    for key, value in zip(
        _DECISION_FIELDS,
        (prompt_category, policy_target, resolved_target, decision_reason),
    ):
        clean = _decision_field(value)
        if clean:
            out[key] = clean
    return out


def init_db(db_path: str = DB_PATH) -> None:
    """Create schema + apply PRAGMAs. Call once at startup."""
    conn = sqlite3.connect(db_path, timeout=5)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA wal_autocheckpoint=1000")
        try:
            conn.execute("PRAGMA auto_vacuum=INCREMENTAL")
        except sqlite3.OperationalError:
            pass  # auto_vacuum must be set before any table creation
        conn.executescript(_SCHEMA)
        # ponytail: idempotent ALTER for post-launch columns. Existing DBs
        # from before #195 reorder follow-up may not have these.
        existing = {row[1] for row in conn.execute("PRAGMA table_info(llm_events)").fetchall()}
        for col, decl in _POST_LAUNCH_COLUMNS:
            if col not in existing:
                conn.execute(f"ALTER TABLE llm_events ADD COLUMN {col} {decl}")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_concrete ON llm_events(concrete_provider, concrete_model)"
        )
        conn.commit()
    finally:
        conn.close()
    log.info("telemetry DB initialized at %s", db_path)


def _now_ms() -> float:
    return time.time() * 1000.0


def _stream_finish_reason(response_obj):
    """Return the finish_reason from a streamed LiteLLM chunk (dict or object).

    LiteLLM delivers streamed chunks as either ModelResponse objects or dicts.
    The FINAL chunk carries a non-None finish_reason (e.g. \"stop\"); earlier
    deltas carry None. Some providers nest it as {\"reason\": ...}. Returns None
    when the chunk does not signal the end of the stream (or it is unparseable),
    so detection is best-effort and never raises on the hot path.
    """
    try:
        if isinstance(response_obj, dict):
            choices = response_obj.get("choices") or []
            if not choices:
                return None
            first = choices[0]
            if isinstance(first, dict):
                return first.get("finish_reason")
            return getattr(first, "finish_reason", None)
        if response_obj is None:
            return None
        choices = getattr(response_obj, "choices", None) or []
        if not choices:
            return None
        first = choices[0]
        if isinstance(first, dict):
            return first.get("finish_reason")
        fin = getattr(first, "finish_reason", None)
        if isinstance(fin, dict):  # some providers wrap: {"reason": "stop"}
            return fin.get("reason")
        return fin
    except Exception:
        return None


class _Event(NamedTuple):
    """One row for ``llm_events`` plus the prefix-cache side channel.

    Field order is the INSERT column order; ``prefix_hash`` is carried last
    because it feeds ``prefix_cache_state`` instead of a column. Named fields
    replace the positional arithmetic this code used to do (which silently
    shifted whenever a column was added - #1408).
    """

    request_id: Any
    ts_start: float
    ts_end: float
    ts_first_token: Optional[float]
    model: str
    provider: str
    stream: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_ms: float
    tps: float
    cost_usd: Optional[float]
    caller: str
    agent_session: str
    status: str
    error: Optional[str]
    concrete_provider: Optional[str]
    concrete_model: Optional[str]
    waited_for_429: int
    wait_duration_s: float
    cache_creation_tokens: int
    cached_tokens: int
    prompt_category: Optional[str]
    policy_target: Optional[str]
    resolved_target: Optional[str]
    decision_reason: Optional[str]
    prefix_hash: str

    def to_row(self) -> tuple:
        """The llm_events columns only (drops ``prefix_hash``)."""
        return tuple(self)[:LLM_EVENT_COLUMN_COUNT]


# llm_events has 27 columns: everything in _Event except prefix_hash.
LLM_EVENT_COLUMN_COUNT = len(_Event._fields) - 1


def _to_ms(t) -> float:
    """Convert datetime | float | int | None to epoch milliseconds."""
    if t is None:
        return _now_ms()
    if isinstance(t, datetime.datetime):
        return t.timestamp() * 1000.0
    if isinstance(t, (int, float)):
        return float(t) * 1000.0
    return _now_ms()


class TelemetryLogger(CustomLogger):
    """LiteLLM callback: capture TTFT/TPS, enqueue to async writer queue."""

    def __init__(self, db_path: str = DB_PATH) -> None:
        self.db_path = db_path
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_MAX)
        self._writer_task: Optional[asyncio.Task] = None
        self._start_times: dict[str, float] = {}
        self._first_token_times: dict[str, float] = {}
        # #484: true stream-end times (epoch ms) keyed by request id. Set on the
        # final streamed chunk (finish_reason fires); used instead of the
        # success-event end_time so e2e latency is recorded, not just TTFT.
        self._stream_end_times: dict[str, float] = {}
        init_db(db_path)
        log.info("TelemetryLogger initialized (db=%s queue_max=%d)", db_path, QUEUE_MAX)

    def _ensure_writer(self) -> None:
        if self._writer_task is None or self._writer_task.done():
            try:
                loop = asyncio.get_running_loop()
                self._writer_task = loop.create_task(self._writer_loop())
            except RuntimeError:
                pass  # no running loop yet; will start on first async hook

    # --- pre/post call hooks (sync, fast) ---
    def log_pre_api_call(self, model, messages, kwargs):
        try:
            rid = kwargs.get("litellm_call_id") or str(id(kwargs))
            self._start_times[rid] = _now_ms()
            stream = kwargs.get("stream", False)
            if stream and rid not in self._first_token_times:
                self._first_token_times[rid] = 0.0
        except Exception:
            pass  # never raise in callback

    def log_post_api_call(self, kwargs, response_obj, start_time, end_time):
        try:
            rid = kwargs.get("litellm_call_id") or str(id(kwargs))
            start = self._start_times.get(rid, _to_ms(start_time))
            end = _to_ms(end_time)
            total = end - start
            ttft = self._first_token_times.get(rid, 0.0)
            if ttft == 0.0:
                ttft = total
        except Exception:
            pass

    # --- streaming first-token capture (async) ---
    async def async_log_stream_event(self, kwargs, response_obj, start_time, end_time):
        try:
            rid = kwargs.get("litellm_call_id") or str(id(kwargs))
            if rid in self._first_token_times and self._first_token_times[rid] == 0.0:
                self._first_token_times[rid] = _now_ms()
            # #484: snapshot true stream completion once the final chunk
            # (finish_reason) arrives, so total_ms reflects end-to-end latency
            # instead of collapsing to ttft_ms.
            if _stream_finish_reason(response_obj) in _STREAM_END_REASONS:
                self._stream_end_times[rid] = _now_ms()
        except Exception:
            pass

    # --- async success hook (non-blocking) ---
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        try:
            self._ensure_writer()
            await self._enqueue(kwargs, response_obj, start_time, end_time, status="ok", error=None)
        except Exception:
            log.error("async_log_success_event failed: %s", traceback.format_exc())

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        # #1493: LiteLLM's async failure hook always passes response_obj=None; the
        # real error only exists in kwargs. Keep one extraction for both the
        # telemetry row and the penalty classifier below.
        error_text = _failure_text(kwargs, response_obj)
        try:
            self._ensure_writer()
            await self._enqueue(kwargs, response_obj, start_time, end_time, status="error",
                                error=error_text)
        except Exception:
            log.error("async_log_failure_event failed: %s", traceback.format_exc())
        # ponytail: best-effort penalty recording for #196. Lazy import avoids
        # circular dep; failure here must never break the request path.
        # Health probes are skipped: their outcome is already the health
        # state recorded separately (update_provider_health).
        if _is_health_check(kwargs):
            return
        try:
            from ..penalty_store import PenaltyStore, classify_failure
            model_id = kwargs.get("model", "unknown")
            provider, model = _split_provider_model(model_id)
            exc = kwargs.get("exception")
            status_code = _failure_status(kwargs, response_obj)
            exception_type = type(exc if exc is not None else response_obj).__name__
            failure_type = classify_failure(status_code, error_text, exception_type)
            await PenaltyStore.get().arecord_failure(provider, model, failure_type)
        except Exception:
            log.debug("penalty recording skipped: %s", traceback.format_exc())

    async def _enqueue(self, kwargs, response_obj, start_time, end_time, status, error):
        rid = kwargs.get("litellm_call_id") or str(id(kwargs))
        start_ms = self._start_times.pop(rid, _to_ms(start_time))
        stream = 1 if kwargs.get("stream") else 0
        if stream:
            # #484: for streams prefer the true stream-end snapshot captured on
            # the final chunk so total_ms reflects end-to-end latency instead of
            # collapsing to ttft_ms. Fall back to the success event's end_time
            # when no final chunk was observed (defensive).
            end_ms = self._stream_end_times.pop(rid, _to_ms(end_time))
        else:
            end_ms = _to_ms(end_time)
        total_ms = end_ms - start_ms
        ttft_ms = self._first_token_times.pop(rid, total_ms)

        usage = getattr(response_obj, "usage", None) or {}
        prompt_tokens = getattr(usage, "prompt_tokens", None) or (usage.get("prompt_tokens", 0) if isinstance(usage, dict) else 0)
        completion_tokens = getattr(usage, "completion_tokens", None) or (usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0)

        # Phase 2.A: prompt-cache telemetry. OpenAI-compat exposes
        # usage.prompt_tokens_details.cached_tokens (cache READ); Anthropic
        # also exposes usage.cache_creation_input_tokens (cache WRITE).
        # Both as either attrs or dict keys. Default 0 (no cache used).
        cached_tokens = 0
        cache_creation_tokens = 0
        try:
            ptd = getattr(usage, "prompt_tokens_details", None)
            if ptd is None and isinstance(usage, dict):
                ptd = usage.get("prompt_tokens_details") or {}
            if isinstance(ptd, dict):
                cached_tokens = int(ptd.get("cached_tokens", 0) or 0)
            elif ptd is not None:
                cached_tokens = int(getattr(ptd, "cached_tokens", 0) or 0)
            ccv = getattr(usage, "cache_creation_input_tokens", None)
            if ccv is None and isinstance(usage, dict):
                ccv = usage.get("cache_creation_input_tokens", 0) or 0
            if ccv:
                cache_creation_tokens = int(ccv)
        except Exception:
            pass  # cache token parsing must never break telemetry write

        if stream and completion_tokens and (total_ms - ttft_ms) > 0:
            tps = completion_tokens / ((total_ms - ttft_ms) / 1000.0)
        elif completion_tokens and total_ms > 0:
            tps = completion_tokens / (total_ms / 1000.0)
        else:
            tps = 0.0

        model = kwargs.get("model", "unknown")
        # Concrete (provider, model) pair so reorder_chains can match chain
        # entries on the actual provider+model used (not the user-facing alias).
        # provider comes from litellm_params.custom_llm_provider (set in
        # rotator_library/client.py + provider_adapter.py), model comes from
        # response_obj.model (the upstream's bare model name).
        litellm_params = kwargs.get("litellm_params", {}) or {}
        custom_provider = ""
        if isinstance(litellm_params, dict):
            custom_provider = litellm_params.get("custom_llm_provider", "") or ""
        # #1443: dispatch sites stash the REAL gateway provider in metadata
        # (custom_llm_provider is the litellm transport label, almost always
        # "openai"). Prefer it so concrete_provider matches fallback-chain
        # keys used by reorder_chains.
        _meta0 = litellm_params.get("metadata") if isinstance(litellm_params, dict) else None
        if isinstance(_meta0, dict):
            _dp = _decision_field(_meta0.get("dispatch_provider"))
            if _dp:
                custom_provider = _dp
        response_model = getattr(response_obj, "model", None) or ""
        # Strip any "provider/" prefix from response_model since we want just
        # the model name (e.g. "llama-3.3-70b-versatile", not "groq/llama-...").
        if "/" in response_model:
            _, _, response_model = response_model.partition("/")
        concrete_provider = custom_provider or None
        concrete_model = response_model or None
        # Keep `model` = what litellm was called with (after alias resolution,
        # usually the concrete model name). For backward compat the `provider`
        # column is the custom_llm_provider when available, else falls back to
        # the model name (matches pre-#195 behavior on the legacy column).
        if custom_provider:
            provider = custom_provider
        else:
            provider = response_model or model
        metadata = litellm_params.get("metadata", {}) if isinstance(litellm_params, dict) else {}
        caller = metadata.get("caller", "unknown") if isinstance(metadata, dict) else "unknown"
        agent_session = metadata.get("agent_session", "") if isinstance(metadata, dict) else ""
        waited_for_429 = int(metadata.get("waited_for_429", 0)) if isinstance(metadata, dict) else 0
        wait_duration_s = float(metadata.get("wait_duration_s", 0.0)) if isinstance(metadata, dict) else 0.0
        # Phase 2.A: router_core stashes the stable-prefix sha1 here so we
        # can upsert prefix_cache_state when the upstream returns cached
        # tokens. Absent on pre-Phase-2.A codepaths → no upsert performed.
        prefix_hash = metadata.get("prefix_hash") if isinstance(metadata, dict) else None
        # #1414: routing-decision attribution, set by the dispatch hook (#1413)
        # via routing_decision_metadata(). Absent until that hook runs, so every
        # existing caller keeps writing NULLs here.
        decision = {
            key: _decision_field(metadata.get(key)) if isinstance(metadata, dict) else None
            for key in _DECISION_FIELDS
        }
        hidden = getattr(response_obj, "_hidden_params", None)
        raw_cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
        # #1415: a call that reports no cost stores NULL, not 0.0, so "unpriced"
        # stays distinguishable from "genuinely free" in a single query. A
        # reported 0.0 (free tier) is preserved as 0.0.
        cost = None if raw_cost is None else float(raw_cost)

        event = _Event(
            rid, start_ms / 1000.0, end_ms / 1000.0,
            (start_ms + ttft_ms) / 1000.0 if ttft_ms else None,
            model, str(provider), stream,
            int(prompt_tokens or 0), int(completion_tokens or 0),
            float(ttft_ms), float(total_ms), float(tps),
            cost, caller, agent_session, status, error,
            concrete_provider, concrete_model,
            waited_for_429, wait_duration_s,
            int(cache_creation_tokens or 0), int(cached_tokens or 0),
            decision["prompt_category"], decision["policy_target"],
            decision["resolved_target"], decision["decision_reason"],
            prefix_hash or "",
        )

        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(event)
                log.warning("telemetry queue full, dropped oldest event")
            except Exception:
                pass

    async def _writer_loop(self) -> None:
        """Drain queue in batches, bulk insert single transaction."""
        log.info("telemetry writer loop started")
        while True:
            try:
                batch = []
                try:
                    first = await asyncio.wait_for(self._queue.get(), timeout=FLUSH_INTERVAL_S)
                    batch.append(first)
                except asyncio.TimeoutError:
                    continue

                while len(batch) < BATCH_SIZE and not self._queue.empty():
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break

                if not batch:
                    continue

                await self._bulk_insert(batch)
            except Exception:
                log.error("writer_loop error: %s", traceback.format_exc())
                await asyncio.sleep(1.0)

    async def _bulk_insert(self, batch: list) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._sync_bulk_insert, batch)

    def _sync_bulk_insert(self, batch: list) -> None:
        conn = sqlite3.connect(self.db_path, timeout=5)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
            # Phase 2.A: split the prefix_hash (event[-1]) off the event
            # tuple before llm_events INSERT (column count unchanged),
            # then upsert prefix_cache_state when the upstream returned
            # cached tokens for that prefix. POSTGRES-style UPSERT via
            # INSERT OR REPLACE (sqlite native).
            llm_rows = [ev.to_row() for ev in batch]
            cache_rows = []
            now_ts = int(time.time())
            for ev in batch:
                prefix_hash = ev.prefix_hash
                if prefix_hash and (ev.cached_tokens or ev.cache_creation_tokens):
                    # Use the concrete pair when present, else fall back to the
                    # (provider, model) legacy columns.
                    cp = ev.concrete_provider or ev.provider
                    cm = ev.concrete_model or ev.model
                    if cp and cm:
                        cache_rows.append(
                            (cp, cm, prefix_hash, now_ts, int(ev.cached_tokens or 0))
                        )
                        if ev.cached_tokens:
                            prompt_toks = int(ev.prompt_tokens or 0)
                            ratio = (
                                min(1.0, ev.cached_tokens / prompt_toks)
                                if prompt_toks
                                else 0.0
                            )
                            est_saved_ms = round(float(ev.ttft_ms or 0.0) * ratio)
                            log.info(
                                "cache_hit provider=%s model=%s cached_tokens=%d "
                                "prompt_tokens=%d ratio=%.2f est_saved_ms=%d",
                                cp,
                                cm,
                                int(ev.cached_tokens),
                                prompt_toks,
                                ratio,
                                est_saved_ms,
                            )
            conn.executemany(
                """INSERT INTO llm_events
                   (request_id, ts_start, ts_end, ts_first_token, model, provider, stream,
                    prompt_tokens, completion_tokens, ttft_ms, total_ms, tps, cost_usd,
                    caller, agent_session, status, error,
                    concrete_provider, concrete_model,
                    waited_for_429, wait_duration_s,
                    cache_creation_tokens, cached_tokens,
                    prompt_category, policy_target, resolved_target, decision_reason)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                llm_rows,
            )
            if cache_rows:
                conn.executemany(
                    """INSERT OR REPLACE INTO prefix_cache_state
                       (provider, model, prefix_hash, last_seen_ts, last_cached_tokens)
                       VALUES (?, ?, ?, ?, ?)""",
                    cache_rows,
                )
            conn.commit()
        except Exception:
            log.error("bulk insert failed: %s", traceback.format_exc())
        finally:
            conn.close()


# Upper bound on the stored error text: one line, no stack traces, no bodies.
_ERROR_MAX_CHARS = 300

# Provider auth errors sometimes echo the credential ("Bearer sk-..."). The
# telemetry DB is not a secret store, so strip it before the text is written.
_SECRET_RE = re.compile(
    r"(?i)(api[_ -]?key|token|bearer|authorization)[=: ]+[A-Za-z0-9_./+=:-]+"
)


def _is_health_check(kwargs: Any) -> bool:
    """True when the failed call was a gateway health probe.

    Probes are labelled ``metadata.caller == "health_check"`` by
    HealthChecker._probe_model. Probe failures must not feed the penalty
    store: a dead-key provider is already recorded via the health state,
    and probe noise would drown real-traffic penalties.
    """
    if not isinstance(kwargs, dict):
        return False
    params = kwargs.get("litellm_params")
    if not isinstance(params, dict):
        return False
    metadata = params.get("metadata")
    return isinstance(metadata, dict) and metadata.get("caller") == "health_check"


def _first_str(*values: Any) -> str:
    for v in values:
        if isinstance(v, str) and v.strip():
            return v
    return ""


def _first_int(*values: Any) -> Optional[int]:
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, int):
            return v
        if isinstance(v, str) and v.strip().isdigit():
            return int(v.strip())
    return None


def _failure_status(kwargs: Any, response_obj: Any = None) -> Optional[int]:
    """Best-effort HTTP status for a failure LiteLLM reported through kwargs."""
    info: Any = {}
    if isinstance(kwargs, dict):
        std = kwargs.get("standard_logging_object")
        if isinstance(std, dict):
            info = std.get("error_information") or {}
    exc = kwargs.get("exception") if isinstance(kwargs, dict) else None
    values = []
    # The exception is the most specific source; the logging payload is derived
    # from it, so it is only a fallback.
    for obj in (exc, response_obj):
        values.append(getattr(obj, "status_code", None))
        values.append(getattr(getattr(obj, "response", None), "status_code", None))
    if isinstance(info, dict):
        values.append(info.get("error_code"))
    return _first_int(*values)


def _failure_text(kwargs: Any, response_obj: Any = None) -> str:
    """Real error text for a LiteLLM failure hook call (#1493).

    LiteLLM's ``async_log_failure_event`` is invoked with ``response_obj=None``
    and the failure payload inside ``kwargs`` (see litellm_logging.py
    ``_failure_handler_helper_fn``): ``standard_logging_object`` carries the
    cleaned ``error_information`` and ``exception`` holds the original object.
    Reading ``response_obj`` alone is why every production row read "unknown".
    """
    text = ""
    if isinstance(kwargs, dict):
        std = kwargs.get("standard_logging_object")
        info = std.get("error_information") if isinstance(std, dict) else None
        if isinstance(info, dict):
            message = _first_str(info.get("error_message"), info.get("error_str"),
                                 info.get("message"), info.get("detail"))
            error_class = _first_str(info.get("error_class"))
            if message:
                text = message
                if error_class and error_class.lower() not in message.lower():
                    text = "%s: %s" % (error_class, message)
        exc = kwargs.get("exception")
        if not text and isinstance(exc, BaseException):
            text = _exception_text(exc)
        if not text:
            text = _first_str(kwargs.get("error_str"), kwargs.get("error"))
    if not text:
        text = _failure_message(response_obj)
    return _clean_error_text(text)


def _clean_error_text(text: str) -> str:
    """One line, no credentials, bounded length."""
    text = _SECRET_RE.sub(r"\1=[REDACTED]", text or "")
    return " ".join(text.split())[:_ERROR_MAX_CHARS]


def _failure_message(response_obj: Any) -> str:
    """Best-effort one-line error text from a failure response object.

    LiteLLM hands this hook ``None`` in practice; treat that as "no text" so
    the caller can fall back to ``kwargs`` instead of storing "NoneType".

    Deliberately does NOT stringify arbitrary dicts/objects: a dumped request
    body would copy prompt text (and user data) into the telemetry database.
    Only known error fields, exception text, and the status code are used.
    """
    if response_obj is None:
        return ""
    text = ""
    if isinstance(response_obj, dict):
        err = response_obj.get("error")
        if isinstance(err, dict):
            text = _first_str(err.get("message"), err.get("detail"),
                              err.get("type"), err.get("code"))
        else:
            text = _first_str(err, response_obj.get("message"),
                              response_obj.get("detail"))
    else:
        text = _first_str(getattr(response_obj, "message", None))
        if not text:
            inner = getattr(response_obj, "error", None)
            if isinstance(inner, dict):
                text = _first_str(inner.get("message"), inner.get("detail"),
                                  inner.get("type"), inner.get("code"))
            elif isinstance(inner, str):
                text = inner
            elif isinstance(inner, BaseException):
                text = _exception_text(inner)
        if not text and isinstance(response_obj, BaseException):
            text = _exception_text(response_obj)
    if not text:
        status = getattr(response_obj, "status_code", None)
        text = type(response_obj).__name__
        if status:
            text += " status=%s" % status
    return _clean_error_text(text)


def _exception_text(exc: BaseException) -> str:
    detail = str(exc).strip()
    name = type(exc).__name__
    return "%s: %s" % (name, detail) if detail else name


def _split_provider_model(model_id: str) -> tuple[str, str]:
    """Split 'groq/llama-3.3-70b' → ('groq', 'llama-3.3-70b').
    Plain 'llama-3.3-70b' → ('unknown', 'llama-3.3-70b')."""
    if "/" in model_id:
        provider, _, model = model_id.partition("/")
        return provider, model
    return "unknown", model_id
