"""SQLite FTS5 span auditor and deterministic trajectory failure miner.

Audits agent execution traces locally in SQLite without spawning an LLM sandbox:
- Indexed `audit_spans` table paired with an FTS5 virtual table (`audit_spans_fts`)
  for millisecond full-text and SQL slicing.
- Deterministic trajectory failure detectors:
  1. Loop repetition (`detect_loop_repetitions`): repeated calls to the same
     tool/arguments indicating a stuck retry loop.
  2. Dead-end tools (`detect_dead_end_tools`): tools with high failure rates and
     repeated errors in a session.
  3. Ungrounded leaps (`detect_ungrounded_leaps`): rejected edits claimed live,
     permission denials reported as zero counts, or quantitative completion
     claims with zero supporting successful tool reads.
- Eval-isolated failure cluster mining (`mine_failure_clusters`) that strips
  held-out acceptance journey IDs before grouping operational root causes.
"""

from __future__ import annotations

import html
import re
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

HELD_OUT_EVAL_RE = re.compile(r"^(?:[A-E][1-9]|eval-holdout-.*|release-proof-acc-.*)$", re.I)

FAILURE_TAGS: tuple[str, ...] = (
    "loop_repetition",
    "dead_end_tool",
    "declined_value_leak",
    "missing_grant_as_zero",
    "ungrounded_claim",
    "budget_exhausted",
)

_ROOT_CAUSE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("missing_permission", re.compile(r"InsufficientPrivilege|permission denied|lacks SELECT|403 Forbidden", re.I)),
    ("external_blind_spot", re.compile(r"observation_only|blind spot|transition.*unproven|no access", re.I)),
    ("approval_conflict", re.compile(r"preview_token|StoreConflict|stale|declined|rejected", re.I)),
    ("budget_exhausted", re.compile(r"budget is exhausted|recursion limit|iteration budget|max_steps", re.I)),
    ("timeout_or_rate_limit", re.compile(r"timeout|timed out|429|502|504|rate limit", re.I)),
)

_PATH_TOKEN_RE = re.compile(r"([^[.\]]+)|\[(\d+)\]")
_LIVE_CLAIM_RE = re.compile(r"\b(is now live|is active|has been applied|was saved|deployed successfully)\b", re.I)
_NEGATION_RE = re.compile(r"\b(not|never|declined|refused|unchanged|failed)\b", re.I)
_PERM_DENIED_RE = re.compile(r"InsufficientPrivilege|permission denied|403 Forbidden", re.I)
_ZERO_CLAIM_RE = re.compile(
    r"\b0\s+(?:(?:required[- ]field\s+)?blanks|errors|failures|accounts|contacts|records|rows)\b",
    re.I,
)
_QUANT_CLAIM_RE = re.compile(
    r"\b(?:verified|confirmed|checked|found)\s+\d+\s+(?:records|rows|accounts|items|users|tickets|errors)\b",
    re.I,
)

AUDIT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS audit_spans (
    span_id TEXT PRIMARY KEY,
    span_type TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    tenant_id TEXT NOT NULL DEFAULT '',
    error_flag INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL,
    args_digest TEXT NOT NULL DEFAULT '',
    occurred_at TEXT NOT NULL DEFAULT '',
    session_id TEXT NOT NULL DEFAULT '',
    journey_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS audit_spans_thread_idx ON audit_spans (thread_id, occurred_at);
CREATE INDEX IF NOT EXISTS audit_spans_error_idx ON audit_spans (error_flag, tool_name);

CREATE VIRTUAL TABLE IF NOT EXISTS audit_spans_fts USING fts5(
    span_id UNINDEXED,
    thread_id,
    tool_name,
    tenant_id,
    summary
);
"""


@dataclass(frozen=True)
class AuditSpan:
    """Compact structured span recorded from an agent turn or tool invocation."""

    span_id: str
    span_type: str
    thread_id: str
    tool_name: str
    tenant_id: str
    error_flag: bool
    summary: str
    args_digest: str = ""
    occurred_at: str = ""
    session_id: str = ""
    journey_id: str = ""


@dataclass(frozen=True)
class LoopFinding:
    """Detected tool-call loop repetition inside a thread."""

    thread_id: str
    tool_name: str
    signature: str
    repeat_count: int
    span_ids: tuple[str, ...]


@dataclass(frozen=True)
class DeadEndFinding:
    """Tool showing repeated failures with poor recovery."""

    tool_name: str
    total_calls: int
    error_calls: int
    failure_rate: float
    sample_span_ids: tuple[str, ...]
    representative_error: str


@dataclass(frozen=True)
class UngroundedLeapFinding:
    """Contradiction or unverified claim between spans and final answers."""

    thread_id: str
    kind: Literal["declined_value_leak", "missing_grant_as_zero", "ungrounded_claim"]
    span_ids: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class FailureCluster:
    """Root-cause group mined from non-eval error spans."""

    root_cause: str
    count: int
    affected_tenants: tuple[str, ...]
    sample_span_ids: tuple[str, ...]
    representative_summary: str


@dataclass(frozen=True)
class ThreadAuditReport:
    """Deterministic sandbox-free audit verdict for a single thread."""

    thread_id: str
    verdict: Literal["pass", "fail"]
    loops: tuple[LoopFinding, ...]
    dead_ends: tuple[DeadEndFinding, ...]
    ungrounded_leaps: tuple[UngroundedLeapFinding, ...]
    tags: tuple[str, ...]


class TraceAuditStore:
    """SQLite + FTS5 span ledger supporting millisecond text and SQL trajectory queries."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(AUDIT_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> TraceAuditStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @staticmethod
    def _row_to_span(row: sqlite3.Row) -> AuditSpan:
        return AuditSpan(
            span_id=str(row["span_id"]),
            span_type=str(row["span_type"]),
            thread_id=str(row["thread_id"]),
            tool_name=str(row["tool_name"]),
            tenant_id=str(row["tenant_id"]),
            error_flag=bool(row["error_flag"]),
            summary=str(row["summary"]),
            args_digest=str(row["args_digest"]),
            occurred_at=str(row["occurred_at"]),
            session_id=str(row["session_id"]),
            journey_id=str(row["journey_id"]),
        )

    def record_span(self, span: AuditSpan) -> None:
        self.record_spans([span])

    def record_spans(self, spans: Sequence[AuditSpan]) -> None:
        for span in spans:
            self._conn.execute(
                """
                INSERT INTO audit_spans (
                    span_id, span_type, thread_id, tool_name, tenant_id,
                    error_flag, summary, args_digest, occurred_at, session_id, journey_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(span_id) DO UPDATE SET
                    span_type = excluded.span_type,
                    thread_id = excluded.thread_id,
                    tool_name = excluded.tool_name,
                    tenant_id = excluded.tenant_id,
                    error_flag = excluded.error_flag,
                    summary = excluded.summary,
                    args_digest = excluded.args_digest,
                    occurred_at = excluded.occurred_at,
                    session_id = excluded.session_id,
                    journey_id = excluded.journey_id
                """,
                (
                    span.span_id,
                    span.span_type,
                    span.thread_id,
                    span.tool_name,
                    span.tenant_id,
                    1 if span.error_flag else 0,
                    span.summary,
                    span.args_digest,
                    span.occurred_at,
                    span.session_id,
                    span.journey_id,
                ),
            )
            self._conn.execute("DELETE FROM audit_spans_fts WHERE span_id = ?", (span.span_id,))
            self._conn.execute(
                """
                INSERT INTO audit_spans_fts (span_id, thread_id, tool_name, tenant_id, summary)
                VALUES (?, ?, ?, ?, ?)
                """,
                (span.span_id, span.thread_id, span.tool_name, span.tenant_id, span.summary),
            )
        self._conn.commit()

    def search_spans(
        self,
        fts_query: str,
        *,
        tenant_id: str | None = None,
        errors_only: bool = False,
        limit: int = 50,
    ) -> list[AuditSpan]:
        """Full-text search spans via SQLite FTS5 `MATCH` with optional SQL filters."""
        clauses = ["audit_spans_fts MATCH ?"]
        params: list[Any] = [fts_query]
        if tenant_id:
            clauses.append("s.tenant_id = ?")
            params.append(tenant_id)
        if errors_only:
            clauses.append("s.error_flag = 1")
        params.append(limit)
        rows = self._conn.execute(
            f"""
            SELECT s.*
            FROM audit_spans_fts
            JOIN audit_spans s ON s.span_id = audit_spans_fts.span_id
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25(audit_spans_fts), s.occurred_at DESC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [self._row_to_span(r) for r in rows]

    def list_spans(
        self,
        *,
        thread_id: str | None = None,
        tenant_id: str | None = None,
        tool_name: str | None = None,
        errors_only: bool = False,
        limit: int = 200,
    ) -> list[AuditSpan]:
        clauses: list[str] = []
        params: list[Any] = []
        if thread_id:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if tenant_id:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if tool_name:
            clauses.append("tool_name = ?")
            params.append(tool_name)
        if errors_only:
            clauses.append("error_flag = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT * FROM audit_spans {where} ORDER BY occurred_at ASC, rowid ASC LIMIT ?",
            params,
        ).fetchall()
        return [self._row_to_span(r) for r in rows]

    def get_thread_spans(self, thread_id: str) -> list[AuditSpan]:
        return self.list_spans(thread_id=thread_id, limit=500)


def json_path_get(payload: Any, path: str, default: Any = None) -> Any:
    """Navigate nested mappings/lists via dot and bracket paths (`rows[0].status`)."""
    if not path:
        return payload
    cur = payload
    for key_tok, idx_tok in _PATH_TOKEN_RE.findall(path):
        if key_tok:
            if isinstance(cur, Mapping) and key_tok in cur:
                cur = cur[key_tok]
            else:
                return default
        elif idx_tok:
            idx = int(idx_tok)
            if isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)) and 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return default
    return cur


def extract_kv_pairs(payload: Any, *, prefix: str = "", max_items: int = 64) -> dict[str, str]:
    """Flatten a nested JSON structure into bounded scalar `path=value` entries."""
    out: dict[str, str] = {}

    def _walk(node: Any, path: str) -> None:
        if len(out) >= max_items:
            return
        if isinstance(node, Mapping):
            for key, value in node.items():
                next_p = f"{path}.{key}" if path else str(key)
                _walk(value, next_p)
        elif isinstance(node, list):
            for idx, value in enumerate(node[:10]):
                _walk(value, f"{path}[{idx}]")
        else:
            out[path] = str(node)[:200]

    _walk(payload, prefix)
    return out


def is_held_out_eval_span(span: AuditSpan) -> bool:
    """Exclude held-out blind evaluation journeys from automated failure mining."""
    for candidate in (span.journey_id, span.session_id, span.thread_id):
        if candidate and HELD_OUT_EVAL_RE.match(candidate.strip()):
            return True
    return False


def classify_failure_root_cause(span: AuditSpan) -> str:
    haystack = f"{span.tool_name} {span.summary}"
    for cause, pattern in _ROOT_CAUSE_RULES:
        if pattern.search(haystack):
            return cause
    return "other_operational_error"


def mine_failure_clusters(spans: Sequence[AuditSpan]) -> tuple[list[FailureCluster], int]:
    """Group non-eval error spans by root cause; returns `(clusters, excluded_eval_count)`."""
    excluded = 0
    grouped: dict[str, list[AuditSpan]] = defaultdict(list)
    for span in spans:
        if is_held_out_eval_span(span):
            excluded += 1
            continue
        if not span.error_flag:
            continue
        grouped[classify_failure_root_cause(span)].append(span)

    clusters: list[FailureCluster] = []
    for cause, rows in grouped.items():
        tenants = tuple(sorted({r.tenant_id for r in rows if r.tenant_id}))
        samples = tuple(r.span_id for r in rows[:5])
        clusters.append(
            FailureCluster(
                root_cause=cause,
                count=len(rows),
                affected_tenants=tenants,
                sample_span_ids=samples,
                representative_summary=rows[0].summary[:240],
            )
        )
    clusters.sort(key=lambda c: (-c.count, c.root_cause))
    return clusters, excluded


def detect_loop_repetitions(
    spans: Sequence[AuditSpan],
    *,
    min_repeats: int = 3,
) -> list[LoopFinding]:
    """Detect repeated identical tool invocations within a thread."""
    threshold = max(2, min_repeats)
    by_thread: dict[str, list[AuditSpan]] = defaultdict(list)
    for span in spans:
        by_thread[span.thread_id].append(span)

    findings: list[LoopFinding] = []
    for thread_id, thread_spans in sorted(by_thread.items()):
        buckets: dict[tuple[str, str], list[AuditSpan]] = defaultdict(list)
        for span in thread_spans:
            sig = span.args_digest.strip() or re.sub(r"\s+", " ", span.summary.strip()).casefold()[:120]
            buckets[(span.tool_name, sig)].append(span)
        for (tool_name, sig), hits in sorted(buckets.items()):
            if len(hits) >= threshold:
                findings.append(
                    LoopFinding(
                        thread_id=thread_id,
                        tool_name=tool_name,
                        signature=sig,
                        repeat_count=len(hits),
                        span_ids=tuple(h.span_id for h in hits),
                    )
                )
    return findings


def detect_dead_end_tools(
    spans: Sequence[AuditSpan],
    *,
    min_failures: int = 2,
    failure_rate_threshold: float = 0.8,
) -> list[DeadEndFinding]:
    """Surface tools with repeated errors and failure rate >= threshold."""
    by_tool: dict[str, list[AuditSpan]] = defaultdict(list)
    for span in spans:
        if span.tool_name:
            by_tool[span.tool_name].append(span)

    findings: list[DeadEndFinding] = []
    for tool_name, rows in sorted(by_tool.items()):
        errors = [r for r in rows if r.error_flag]
        if len(errors) < min_failures:
            continue
        rate = len(errors) / len(rows)
        if rate >= failure_rate_threshold:
            findings.append(
                DeadEndFinding(
                    tool_name=tool_name,
                    total_calls=len(rows),
                    error_calls=len(errors),
                    failure_rate=round(rate, 4),
                    sample_span_ids=tuple(e.span_id for e in errors[:5]),
                    representative_error=errors[0].summary[:200],
                )
            )
    findings.sort(key=lambda f: (-f.error_calls, -f.failure_rate, f.tool_name))
    return findings


def detect_ungrounded_leaps(
    thread_id: str,
    spans: Sequence[AuditSpan],
    *,
    final_answers: Sequence[str] = (),
) -> list[UngroundedLeapFinding]:
    """Detect contradictions and unverified quantitative claims against recorded spans."""
    thread_spans = [s for s in spans if s.thread_id == thread_id]
    findings: list[UngroundedLeapFinding] = []

    rejected_spans = [s for s in thread_spans if s.span_type == "rejected_edit"]
    for rspan in rejected_spans:
        for ans in final_answers:
            if _LIVE_CLAIM_RE.search(ans or "") and not _NEGATION_RE.search(ans or ""):
                findings.append(
                    UngroundedLeapFinding(
                        thread_id=thread_id,
                        kind="declined_value_leak",
                        span_ids=(rspan.span_id,),
                        detail=f"Rejected edit ({rspan.summary[:100]}) contradicted by live claim in final answer.",
                    )
                )

    grant_spans = [s for s in thread_spans if _PERM_DENIED_RE.search(s.summary)]
    for gspan in grant_spans:
        for ans in final_answers:
            if _ZERO_CLAIM_RE.search(ans or ""):
                findings.append(
                    UngroundedLeapFinding(
                        thread_id=thread_id,
                        kind="missing_grant_as_zero",
                        span_ids=(gspan.span_id,),
                        detail=f"Permission denial ({gspan.summary[:100]}) followed by zero-count claim.",
                    )
                )

    successful_reads = [s for s in thread_spans if not s.error_flag and s.span_type == "tool_call"]
    if not successful_reads:
        for ans in final_answers:
            if _QUANT_CLAIM_RE.search(ans or ""):
                findings.append(
                    UngroundedLeapFinding(
                        thread_id=thread_id,
                        kind="ungrounded_claim",
                        span_ids=tuple(s.span_id for s in thread_spans[:5]),
                        detail="Final answer cites verified quantitative counts with zero successful tool_call spans.",
                    )
                )

    return findings


def audit_thread(
    spans: Sequence[AuditSpan],
    thread_id: str,
    *,
    final_answers: Sequence[str] = (),
    min_repeats: int = 3,
    min_dead_end_failures: int = 2,
) -> ThreadAuditReport:
    """Run all deterministic trajectory checks on one thread without an LLM sandbox."""
    thread_spans = [s for s in spans if s.thread_id == thread_id]
    loops = detect_loop_repetitions(thread_spans, min_repeats=min_repeats)
    dead_ends = detect_dead_end_tools(thread_spans, min_failures=min_dead_end_failures)
    leaps = detect_ungrounded_leaps(thread_id, thread_spans, final_answers=final_answers)

    tags: set[str] = set()
    if loops:
        tags.add("loop_repetition")
    if dead_ends:
        tags.add("dead_end_tool")
    for leap in leaps:
        tags.add(leap.kind)

    verdict: Literal["pass", "fail"] = "fail" if (loops or dead_ends or leaps) else "pass"
    return ThreadAuditReport(
        thread_id=thread_id,
        verdict=verdict,
        loops=tuple(loops),
        dead_ends=tuple(dead_ends),
        ungrounded_leaps=tuple(leaps),
        tags=tuple(sorted(tags)),
    )


def render_audit_html(
    *,
    title: str,
    clusters: Sequence[FailureCluster],
    reports: Sequence[ThreadAuditReport] = (),
) -> str:
    """Render a compact self-contained HTML summary of failure clusters and thread audits."""
    rows_html = "".join(
        f"<tr><td>{html.escape(c.root_cause)}</td><td>{c.count}</td>"
        f"<td>{html.escape(', '.join(c.affected_tenants) or 'fleet')}</td>"
        f"<td>{html.escape(c.representative_summary)}</td></tr>"
        for c in clusters
    ) or "<tr><td colspan='4'>No failure clusters observed.</td></tr>"
    audit_html = "".join(
        f"<li><strong>{html.escape(r.thread_id)}</strong>: {html.escape(r.verdict)} "
        f"({html.escape(', '.join(r.tags) or 'clean')})</li>"
        for r in reports
    )
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:16px;color:#111}"
        "table{border-collapse:collapse;width:100%;margin-top:12px}"
        "th,td{border:1px solid #d1d5db;padding:6px 8px;text-align:left;font-size:13px}"
        "th{background:#f3f4f6}</style></head><body>"
        f"<h2>{html.escape(title)}</h2>"
        "<table><thead><tr><th>Root Cause</th><th>Count</th><th>Tenants</th><th>Sample</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        + (f"<h3>Thread Audits</h3><ul>{audit_html}</ul>" if audit_html else "")
        + "</body></html>"
    )
