"""Per-user DM-only persistent goals, attention budgets, and nightly quiet dreaming.

Stores user goals, buffered DM observations, consolidated topic memory, and
proactive run audits in SQLite with zero external dependencies.

Core invariants:
- Direct-message boundary: personal goals and memory are readable and writable
  only inside a user's private direct message (`ChannelContext.is_direct_message`).
- Secret admission boundary: credentials, tokens, and private keys are rejected
  before reaching SQLite.
- Explicit finish lines: every active goal carries a verifiable `finish_line`
  and moves through `active | completed | paused | expired`.
- Quiet dreaming: nightly consolidation deduplicates observations, expires stale
  goals, distills durable topic facts, and always returns `[quiet]` without
  messaging the user.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

QUIET_TOKEN = "[quiet]"

GoalStatus = Literal["active", "completed", "paused", "expired"]
GOAL_STATUSES: frozenset[str] = frozenset({"active", "completed", "paused", "expired"})

RunKind = Literal["heartbeat", "dreaming"]
RunOutcome = Literal["quiet", "notified", "consolidated", "error"]

MAX_NOTE_CHARS = 1200
MAX_FIELD_CHARS = 1500
MAX_TOPIC_SUMMARY_CHARS = 2400
MAX_PROMPT_CHARS = 1800

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")
_TOPIC_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:sk-|sk-proj-|sk-or-v1-|ghp_|gho_|github_pat_|xox[abprs]-)[A-Za-z0-9_-]{12,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^/\s:@]+:[^/\s@]+@", re.I),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{12,}"),
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_goals (
    actor_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL DEFAULT '',
    slug TEXT NOT NULL,
    title TEXT NOT NULL,
    finish_line TEXT NOT NULL,
    context TEXT NOT NULL DEFAULT '',
    current_state TEXT NOT NULL DEFAULT '',
    next_step TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'completed', 'paused', 'expired')),
    target_ref TEXT NOT NULL DEFAULT '',
    next_check_at TEXT,
    expires_at TEXT,
    last_heartbeat_at TEXT,
    last_notified_at TEXT,
    last_digest TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (actor_user_id, slug)
);
CREATE INDEX IF NOT EXISTS user_goals_active_idx
    ON user_goals (status, next_check_at);

CREATE TABLE IF NOT EXISTS user_memory_buffer (
    note_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_user_id TEXT NOT NULL,
    workspace_id TEXT NOT NULL DEFAULT '',
    topic TEXT NOT NULL DEFAULT 'general',
    note TEXT NOT NULL,
    source_ref TEXT NOT NULL DEFAULT '',
    recorded_at TEXT NOT NULL,
    consolidated_at TEXT
);
CREATE INDEX IF NOT EXISTS user_memory_buffer_pending_idx
    ON user_memory_buffer (actor_user_id, recorded_at)
    WHERE consolidated_at IS NULL;

CREATE TABLE IF NOT EXISTS user_memory (
    actor_user_id TEXT NOT NULL,
    topic TEXT NOT NULL,
    summary TEXT NOT NULL,
    fact_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (actor_user_id, topic)
);

CREATE TABLE IF NOT EXISTS proactive_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor_user_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('heartbeat', 'dreaming')),
    outcome TEXT NOT NULL CHECK (outcome IN ('quiet', 'notified', 'consolidated', 'error')),
    summary TEXT NOT NULL DEFAULT '',
    ran_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS proactive_runs_recent_idx
    ON proactive_runs (kind, actor_user_id, ran_at DESC);
"""


class AccessDeniedError(PermissionError):
    """Raised when a caller attempts to access personal goals or memory outside a private DM."""


class SecretRejectedError(ValueError):
    """Raised when input contains a credential, API key, or private key shape."""


@dataclass(frozen=True)
class ChannelContext:
    """Verified messaging context bounding who may read or mutate personal state."""

    actor_user_id: str
    channel_id: str
    is_direct_message: bool
    workspace_id: str = ""

    def require_direct_message(self) -> None:
        if not self.actor_user_id.strip():
            raise AccessDeniedError("A verified actor_user_id is required for personal goals and memory.")
        if not self.is_direct_message:
            raise AccessDeniedError(
                "Personal goals and memory are private to direct messages and cannot be accessed in shared channels."
            )


@dataclass(frozen=True)
class AttentionBudget:
    """Rate limit and quiet-hour policy protecting operator attention."""

    max_nudges_per_day: int = 3
    cooldown_hours: float = 4.0
    quiet_hours_start: int | None = 22
    quiet_hours_end: int | None = 7
    timezone_name: str = "UTC"

    def __post_init__(self) -> None:
        if self.max_nudges_per_day < 0:
            raise ValueError("max_nudges_per_day must be >= 0")
        if self.cooldown_hours < 0:
            raise ValueError("cooldown_hours must be >= 0")
        if (self.quiet_hours_start is None) != (self.quiet_hours_end is None):
            raise ValueError("quiet_hours_start and quiet_hours_end must both be set or both be None")
        if self.quiet_hours_start is not None and not (0 <= self.quiet_hours_start <= 23):
            raise ValueError("quiet_hours_start must be in 0..23")
        if self.quiet_hours_end is not None and not (0 <= self.quiet_hours_end <= 23):
            raise ValueError("quiet_hours_end must be in 0..23")
        ZoneInfo(self.timezone_name)

    def is_quiet_hour(self, instant: datetime) -> bool:
        """Return True when `instant` falls inside the configured quiet-hour window."""
        if self.quiet_hours_start is None or self.quiet_hours_end is None:
            return False
        utc = ensure_utc(instant)
        local_hour = utc.astimezone(ZoneInfo(self.timezone_name)).hour
        start = self.quiet_hours_start
        end = self.quiet_hours_end
        if start == end:
            return False
        if start < end:
            return start <= local_hour < end
        return local_hour >= start or local_hour < end


@dataclass(frozen=True)
class Goal:
    """Persistent user outcome with an explicit finish line and lifecycle state."""

    actor_user_id: str
    slug: str
    title: str
    finish_line: str
    status: GoalStatus = "active"
    context: str = ""
    current_state: str = ""
    next_step: str = ""
    target_ref: str = ""
    next_check_at: str | None = None
    expires_at: str | None = None
    last_heartbeat_at: str | None = None
    last_notified_at: str | None = None
    last_digest: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class BufferedNote:
    """Dated observation captured in a DM turn awaiting nightly consolidation."""

    note_id: int
    actor_user_id: str
    topic: str
    note: str
    source_ref: str
    recorded_at: str
    consolidated_at: str | None = None


@dataclass(frozen=True)
class TopicMemory:
    """Consolidated durable facts for one user and topic."""

    actor_user_id: str
    topic: str
    summary: str
    fact_count: int
    updated_at: str


@dataclass(frozen=True)
class DreamReport:
    """Result of one nightly quiet dreaming consolidation pass."""

    actor_user_id: str
    outcome: Literal["consolidated", "quiet"]
    token: str
    topics_updated: tuple[str, ...]
    notes_consolidated: int
    duplicates_removed: int
    goals_expired: tuple[str, ...]


def ensure_utc(instant: datetime | None = None) -> datetime:
    """Normalize a datetime to timezone-aware UTC."""
    dt = instant if instant is not None else datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc(instant: datetime | None) -> str | None:
    if instant is None:
        return None
    return ensure_utc(instant).isoformat(timespec="seconds")


def parse_utc(raw: str | None) -> datetime | None:
    clean = (raw or "").strip()
    if not clean:
        return None
    parsed = datetime.fromisoformat(clean.replace("Z", "+00:00"))
    return ensure_utc(parsed)


def normalize_slug(raw: str, *, fallback: str = "goal") -> str:
    cleaned = _SLUG_CLEAN_RE.sub("-", (raw or "").strip().lower()).strip("-")
    return cleaned[:64] or fallback


def normalize_topic(raw: str) -> str:
    cleaned = _TOPIC_CLEAN_RE.sub("-", (raw or "").strip().lower()).strip("-_")
    return cleaned[:48] or "general"


def contains_secret(text: str) -> bool:
    """Return True when text matches a credential, token, or private key pattern."""
    sample = text or ""
    return any(pattern.search(sample) for pattern in _SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    """Replace matched secret shapes with `[redacted]` before prompt or notification output."""
    cleaned = text or ""
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[redacted]", cleaned)
    return cleaned


def compute_content_digest(payload: str) -> str:
    """Compute a stable 24-character SHA-256 prefix for duplicate-nudge suppression."""
    return hashlib.sha256((payload or "").encode("utf-8")).hexdigest()[:24]


def _reject_secrets(fields: dict[str, str]) -> None:
    for name, value in fields.items():
        if contains_secret(value):
            raise SecretRejectedError(f"Field {name!r} contains a secret or credential shape and was rejected.")


def _dedupe_memory_lines(
    existing_summary: str,
    new_entries: list[tuple[str, str]],
) -> tuple[str, int, int]:
    """Merge existing facts and dated buffer entries deterministically.

    Returns ``(merged_summary, fact_count, duplicates_removed)``.
    Duplicate observations preserve the newest dated phrasing while dropping
    redundant lines and capping total summary length.
    """
    ordered: list[str] = []
    seen_norm: dict[str, int] = {}
    duplicates_removed = 0

    def _norm(text: str) -> str:
        stripped = re.sub(r"^-\s*(\[\d{4}-\d{2}-\d{2}\]\s*)?", "", text.strip())
        return re.sub(r"\s+", " ", stripped).casefold()

    for line in (existing_summary or "").splitlines():
        clean = line.strip()
        if not clean:
            continue
        if not clean.startswith("- "):
            clean = f"- {clean}"
        key = _norm(clean)
        if not key:
            continue
        if key in seen_norm:
            duplicates_removed += 1
            ordered[seen_norm[key]] = clean
        else:
            seen_norm[key] = len(ordered)
            ordered.append(clean)

    for stamp, note in new_entries:
        clean_note = re.sub(r"\s+", " ", (note or "").strip())
        if not clean_note:
            continue
        bullet = f"- [{stamp}] {clean_note}" if stamp else f"- {clean_note}"
        key = _norm(bullet)
        if not key:
            continue
        if key in seen_norm:
            duplicates_removed += 1
            ordered[seen_norm[key]] = bullet
        else:
            seen_norm[key] = len(ordered)
            ordered.append(bullet)

    kept: list[str] = []
    total_chars = 0
    for bullet in reversed(ordered):
        cost = len(bullet) + 1
        if kept and total_chars + cost > MAX_TOPIC_SUMMARY_CHARS:
            break
        kept.append(bullet)
        total_chars += cost
    kept.reverse()
    return "\n".join(kept), len(kept), duplicates_removed


def _parse_goal_status(raw: str) -> GoalStatus:
    if raw == "completed":
        return "completed"
    if raw == "paused":
        return "paused"
    if raw == "expired":
        return "expired"
    return "active"


class ProactiveMemoryStore:
    """SQLite-backed store for DM-private goals, buffered observations, and quiet dreaming."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ProactiveMemoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @staticmethod
    def _row_to_goal(row: sqlite3.Row) -> Goal:
        return Goal(
            actor_user_id=str(row["actor_user_id"]),
            slug=str(row["slug"]),
            title=str(row["title"]),
            finish_line=str(row["finish_line"]),
            status=_parse_goal_status(str(row["status"])),
            context=str(row["context"]),
            current_state=str(row["current_state"]),
            next_step=str(row["next_step"]),
            target_ref=str(row["target_ref"]),
            next_check_at=str(row["next_check_at"]) if row["next_check_at"] is not None else None,
            expires_at=str(row["expires_at"]) if row["expires_at"] is not None else None,
            last_heartbeat_at=str(row["last_heartbeat_at"]) if row["last_heartbeat_at"] is not None else None,
            last_notified_at=str(row["last_notified_at"]) if row["last_notified_at"] is not None else None,
            last_digest=str(row["last_digest"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def upsert_goal(
        self,
        ctx: ChannelContext,
        *,
        title: str,
        finish_line: str,
        slug: str = "",
        context: str = "",
        current_state: str = "",
        next_step: str = "",
        target_ref: str = "",
        next_check_at: datetime | None = None,
        expires_at: datetime | None = None,
        status: GoalStatus = "active",
        now: datetime | None = None,
    ) -> Goal:
        """Create or update a DM-private goal with an explicit finish line."""
        ctx.require_direct_message()
        clean_title = title.strip()[:200]
        clean_finish = finish_line.strip()[:MAX_FIELD_CHARS]
        if not clean_title or not clean_finish:
            raise ValueError("Upserting a goal requires both a non-empty title and a verifiable finish_line.")
        if status not in GOAL_STATUSES:
            raise ValueError(f"Unsupported goal status {status!r}; expected one of {sorted(GOAL_STATUSES)}.")
        _reject_secrets(
            {
                "title": clean_title,
                "finish_line": clean_finish,
                "context": context,
                "current_state": current_state,
                "next_step": next_step,
            }
        )

        clean_slug = normalize_slug(slug or clean_title)
        clean_target = normalize_slug(target_ref, fallback="") if target_ref.strip() else ""
        stamp = format_utc(ensure_utc(now))
        assert stamp is not None
        next_check_str = format_utc(next_check_at)
        expires_str = format_utc(expires_at)

        self._conn.execute(
            """
            INSERT INTO user_goals (
                actor_user_id, workspace_id, slug, title, finish_line,
                context, current_state, next_step, status, target_ref,
                next_check_at, expires_at, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(actor_user_id, slug) DO UPDATE SET
                workspace_id = CASE WHEN excluded.workspace_id <> '' THEN excluded.workspace_id ELSE user_goals.workspace_id END,
                title = excluded.title,
                finish_line = excluded.finish_line,
                context = CASE WHEN excluded.context <> '' THEN excluded.context ELSE user_goals.context END,
                current_state = CASE WHEN excluded.current_state <> '' THEN excluded.current_state ELSE user_goals.current_state END,
                next_step = CASE WHEN excluded.next_step <> '' THEN excluded.next_step ELSE user_goals.next_step END,
                status = excluded.status,
                target_ref = CASE WHEN excluded.target_ref <> '' THEN excluded.target_ref ELSE user_goals.target_ref END,
                next_check_at = COALESCE(excluded.next_check_at, user_goals.next_check_at),
                expires_at = COALESCE(excluded.expires_at, user_goals.expires_at),
                updated_at = excluded.updated_at
            """,
            (
                ctx.actor_user_id.strip(),
                ctx.workspace_id.strip()[:64],
                clean_slug,
                clean_title,
                clean_finish,
                context.strip()[:MAX_FIELD_CHARS],
                current_state.strip()[:MAX_FIELD_CHARS],
                next_step.strip()[:MAX_FIELD_CHARS],
                status,
                clean_target,
                next_check_str,
                expires_str,
                stamp,
                stamp,
            ),
        )
        self._conn.commit()
        goal = self.get_goal(ctx, clean_slug)
        assert goal is not None
        return goal

    def get_goal(self, ctx: ChannelContext, slug: str) -> Goal | None:
        ctx.require_direct_message()
        clean_slug = normalize_slug(slug)
        row = self._conn.execute(
            "SELECT * FROM user_goals WHERE actor_user_id = ? AND slug = ?",
            (ctx.actor_user_id.strip(), clean_slug),
        ).fetchone()
        return self._row_to_goal(row) if row is not None else None

    def list_goals(self, ctx: ChannelContext, *, include_closed: bool = False) -> list[Goal]:
        """List a user's private goals (active and paused by default)."""
        ctx.require_direct_message()
        if include_closed:
            rows = self._conn.execute(
                """
                SELECT * FROM user_goals
                WHERE actor_user_id = ?
                ORDER BY CASE status WHEN 'active' THEN 0 WHEN 'paused' THEN 1 ELSE 2 END, updated_at DESC
                LIMIT 100
                """,
                (ctx.actor_user_id.strip(),),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM user_goals
                WHERE actor_user_id = ? AND status IN ('active', 'paused')
                ORDER BY CASE status WHEN 'active' THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 100
                """,
                (ctx.actor_user_id.strip(),),
            ).fetchall()
        return [self._row_to_goal(r) for r in rows]

    def transition_goal(
        self,
        ctx: ChannelContext,
        slug: str,
        status: GoalStatus,
        *,
        current_state: str = "",
        next_step: str = "",
        next_check_at: datetime | None = None,
        now: datetime | None = None,
    ) -> Goal | None:
        """Transition a goal across `active | completed | paused | expired`."""
        ctx.require_direct_message()
        if status not in GOAL_STATUSES:
            raise ValueError(f"Unsupported goal status {status!r}; expected one of {sorted(GOAL_STATUSES)}.")
        _reject_secrets({"current_state": current_state, "next_step": next_step})
        clean_slug = normalize_slug(slug)
        stamp = format_utc(ensure_utc(now))
        clean_state = current_state.strip()[:MAX_FIELD_CHARS]
        clean_next = next_step.strip()[:MAX_FIELD_CHARS]
        cur = self._conn.execute(
            """
            UPDATE user_goals
            SET status = ?,
                current_state = CASE WHEN ? <> '' THEN ? ELSE current_state END,
                next_step = CASE WHEN ? <> '' THEN ? ELSE next_step END,
                next_check_at = COALESCE(?, next_check_at),
                updated_at = ?
            WHERE actor_user_id = ? AND slug = ?
            """,
            (
                status,
                clean_state,
                clean_state,
                clean_next,
                clean_next,
                format_utc(next_check_at),
                stamp,
                ctx.actor_user_id.strip(),
                clean_slug,
            ),
        )
        self._conn.commit()
        if cur.rowcount == 0:
            return None
        return self.get_goal(ctx, clean_slug)

    def list_due_active_goals(
        self,
        *,
        now: datetime,
        actor_user_id: str | None = None,
        limit: int = 100,
    ) -> list[Goal]:
        """Return active goals whose next_check_at is due and that are not expired."""
        stamp = format_utc(ensure_utc(now))
        assert stamp is not None
        params: list[Any] = [stamp, stamp]
        actor_clause = ""
        if actor_user_id:
            actor_clause = "AND actor_user_id = ?"
            params.append(actor_user_id.strip())
        params.append(limit)
        rows = self._conn.execute(
            f"""
            SELECT * FROM user_goals
            WHERE status = 'active'
              AND (next_check_at IS NULL OR next_check_at <= ?)
              AND (expires_at IS NULL OR expires_at > ?)
              {actor_clause}
            ORDER BY actor_user_id ASC, updated_at ASC
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [self._row_to_goal(r) for r in rows]

    def mark_goal_heartbeat(
        self,
        actor_user_id: str,
        slug: str,
        *,
        checked_at: datetime,
        notified: bool = False,
        digest: str | None = None,
        current_state: str | None = None,
        next_step: str | None = None,
    ) -> None:
        """Persist heartbeat timestamps and deduplication digest for one goal."""
        stamp = format_utc(ensure_utc(checked_at))
        if notified:
            self._conn.execute(
                """
                UPDATE user_goals
                SET last_heartbeat_at = ?,
                    last_notified_at = ?,
                    last_digest = COALESCE(?, last_digest),
                    current_state = CASE WHEN ? IS NOT NULL AND ? <> '' THEN ? ELSE current_state END,
                    next_step = CASE WHEN ? IS NOT NULL AND ? <> '' THEN ? ELSE next_step END,
                    updated_at = ?
                WHERE actor_user_id = ? AND slug = ?
                """,
                (
                    stamp,
                    stamp,
                    digest,
                    current_state,
                    current_state,
                    (current_state or "")[:MAX_FIELD_CHARS],
                    next_step,
                    next_step,
                    (next_step or "")[:MAX_FIELD_CHARS],
                    stamp,
                    actor_user_id.strip(),
                    normalize_slug(slug),
                ),
            )
        else:
            self._conn.execute(
                """
                UPDATE user_goals
                SET last_heartbeat_at = ?
                WHERE actor_user_id = ? AND slug = ?
                """,
                (stamp, actor_user_id.strip(), normalize_slug(slug)),
            )
        self._conn.commit()

    def buffer_note(
        self,
        ctx: ChannelContext,
        *,
        note: str,
        topic: str = "general",
        source_ref: str = "",
        now: datetime | None = None,
    ) -> BufferedNote:
        """Append one dated observation to the user's private DM memory buffer."""
        ctx.require_direct_message()
        clean_note = note.strip()
        if not clean_note or len(clean_note) > MAX_NOTE_CHARS:
            raise ValueError(f"note must be 1..{MAX_NOTE_CHARS} characters.")
        _reject_secrets({"note": clean_note, "source_ref": source_ref})
        clean_topic = normalize_topic(topic)
        stamp = format_utc(ensure_utc(now))
        assert stamp is not None
        cur = self._conn.execute(
            """
            INSERT INTO user_memory_buffer (
                actor_user_id, workspace_id, topic, note, source_ref, recorded_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                ctx.actor_user_id.strip(),
                ctx.workspace_id.strip()[:64],
                clean_topic,
                clean_note,
                source_ref.strip()[:240],
                stamp,
            ),
        )
        self._conn.commit()
        return BufferedNote(
            note_id=int(cur.lastrowid or 0),
            actor_user_id=ctx.actor_user_id.strip(),
            topic=clean_topic,
            note=clean_note,
            source_ref=source_ref.strip()[:240],
            recorded_at=stamp,
            consolidated_at=None,
        )

    def read_memory(self, ctx: ChannelContext, *, topic: str = "") -> dict[str, Any]:
        """Read one user's consolidated topic memory and unconsolidated buffer entries."""
        ctx.require_direct_message()
        actor = ctx.actor_user_id.strip()
        clean_topic = normalize_topic(topic) if topic.strip() else ""
        if clean_topic:
            topic_rows = self._conn.execute(
                "SELECT * FROM user_memory WHERE actor_user_id = ? AND topic = ? ORDER BY topic",
                (actor, clean_topic),
            ).fetchall()
            buf_rows = self._conn.execute(
                """
                SELECT * FROM user_memory_buffer
                WHERE actor_user_id = ? AND consolidated_at IS NULL AND topic = ?
                ORDER BY recorded_at DESC, note_id DESC
                LIMIT 50
                """,
                (actor, clean_topic),
            ).fetchall()
        else:
            topic_rows = self._conn.execute(
                "SELECT * FROM user_memory WHERE actor_user_id = ? ORDER BY updated_at DESC LIMIT 50",
                (actor,),
            ).fetchall()
            buf_rows = self._conn.execute(
                """
                SELECT * FROM user_memory_buffer
                WHERE actor_user_id = ? AND consolidated_at IS NULL
                ORDER BY recorded_at DESC, note_id DESC
                LIMIT 50
                """,
                (actor,),
            ).fetchall()
        return {
            "topics": [
                TopicMemory(
                    actor_user_id=str(r["actor_user_id"]),
                    topic=str(r["topic"]),
                    summary=str(r["summary"]),
                    fact_count=int(r["fact_count"]),
                    updated_at=str(r["updated_at"]),
                )
                for r in topic_rows
            ],
            "pending_buffer": [
                BufferedNote(
                    note_id=int(r["note_id"]),
                    actor_user_id=str(r["actor_user_id"]),
                    topic=str(r["topic"]),
                    note=str(r["note"]),
                    source_ref=str(r["source_ref"]),
                    recorded_at=str(r["recorded_at"]),
                    consolidated_at=None,
                )
                for r in buf_rows
            ],
        }

    def forget_memory(self, ctx: ChannelContext, *, topic: str = "") -> dict[str, int]:
        """Delete one topic or all personal memory and pending buffer notes for a user."""
        ctx.require_direct_message()
        actor = ctx.actor_user_id.strip()
        clean_topic = normalize_topic(topic) if topic.strip() else ""
        if clean_topic:
            c1 = self._conn.execute(
                "DELETE FROM user_memory WHERE actor_user_id = ? AND topic = ?",
                (actor, clean_topic),
            )
            c2 = self._conn.execute(
                "DELETE FROM user_memory_buffer WHERE actor_user_id = ? AND topic = ?",
                (actor, clean_topic),
            )
        else:
            c1 = self._conn.execute("DELETE FROM user_memory WHERE actor_user_id = ?", (actor,))
            c2 = self._conn.execute("DELETE FROM user_memory_buffer WHERE actor_user_id = ?", (actor,))
        self._conn.commit()
        return {"topics_deleted": int(c1.rowcount or 0), "buffer_deleted": int(c2.rowcount or 0)}

    def render_dm_prompt_note(self, ctx: ChannelContext, *, max_chars: int = MAX_PROMPT_CHARS) -> str:
        """Render a compact DM-only prompt addendum; returns empty string outside DMs."""
        if not ctx.is_direct_message or not ctx.actor_user_id.strip():
            return ""
        snapshot = self.read_memory(ctx)
        goals = self.list_goals(ctx, include_closed=False)
        parts: list[str] = []

        topics: list[TopicMemory] = snapshot["topics"]
        pending: list[BufferedNote] = snapshot["pending_buffer"]
        if topics or pending:
            lines = ["Private DM memory (visible only to this user in DMs):"]
            for topic_mem in topics[:6]:
                lines.append(f"[{topic_mem.topic}]\n{redact_secrets(topic_mem.summary)[:450]}")
            for buf in pending[:5]:
                lines.append(f"- [buffered:{buf.topic}] {redact_secrets(buf.note)[:180]}")
            parts.append("\n".join(lines))

        active_goals = [g for g in goals if g.status == "active"]
        if active_goals:
            glines = ["Active DM goals (tracking context only; never grants external write permission):"]
            for g in active_goals[:5]:
                next_s = f" | next: {redact_secrets(g.next_step)[:120]}" if g.next_step else ""
                ref_s = f" ({g.target_ref})" if g.target_ref else ""
                glines.append(
                    f"- {g.slug}{ref_s}: {redact_secrets(g.title)[:100]} -> {redact_secrets(g.finish_line)[:120]}{next_s}"
                )
            parts.append("\n".join(glines))

        if not parts:
            return ""
        return ("\n\n".join(parts))[:max_chars]

    def record_run(
        self,
        actor_user_id: str,
        *,
        kind: RunKind,
        outcome: RunOutcome,
        summary: str,
        ran_at: datetime | None = None,
    ) -> int:
        stamp = format_utc(ensure_utc(ran_at))
        cur = self._conn.execute(
            """
            INSERT INTO proactive_runs (actor_user_id, kind, outcome, summary, ran_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (actor_user_id.strip(), kind, outcome, summary[:400], stamp),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def list_runs(
        self,
        actor_user_id: str | None = None,
        *,
        kind: RunKind | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if actor_user_id:
            clauses.append("actor_user_id = ?")
            params.append(actor_user_id.strip())
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = self._conn.execute(
            f"SELECT * FROM proactive_runs {where} ORDER BY ran_at DESC, run_id DESC LIMIT ?",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def nudges_sent_today(
        self,
        actor_user_id: str,
        *,
        now: datetime,
        timezone_name: str = "UTC",
    ) -> int:
        """Count proactive heartbeat notifications delivered during the user's local calendar day."""
        tz = ZoneInfo(timezone_name)
        local_now = ensure_utc(now).astimezone(tz)
        day_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
        day_end = (day_start + timedelta(days=1))
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM proactive_runs
            WHERE actor_user_id = ?
              AND kind = 'heartbeat'
              AND outcome = 'notified'
              AND ran_at >= ?
              AND ran_at < ?
            """,
            (actor_user_id.strip(), format_utc(day_start), format_utc(day_end)),
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def dream_consolidate(
        self,
        actor_user_id: str,
        *,
        now: datetime | None = None,
        stale_goal_days: int = 30,
        dry_run: bool = False,
    ) -> DreamReport:
        """Nightly quiet dreaming: deduplicate notes, distill facts, and expire stale goals.

        Never sends a user notification and always returns ``token = "[quiet]"``.
        """
        actor = actor_user_id.strip()
        instant = ensure_utc(now)
        stamp = format_utc(instant)
        assert stamp is not None
        stale_cutoff = instant - timedelta(days=max(1, stale_goal_days))

        pending_rows = self._conn.execute(
            """
            SELECT note_id, topic, note, source_ref, recorded_at
            FROM user_memory_buffer
            WHERE actor_user_id = ? AND consolidated_at IS NULL
            ORDER BY recorded_at ASC, note_id ASC
            LIMIT 200
            """,
            (actor,),
        ).fetchall()

        active_rows = self._conn.execute(
            """
            SELECT slug, expires_at, updated_at, last_heartbeat_at
            FROM user_goals
            WHERE actor_user_id = ? AND status = 'active'
            """,
            (actor,),
        ).fetchall()

        expired_slugs: list[str] = []
        for row in active_rows:
            exp_dt = parse_utc(row["expires_at"])
            updated_dt = parse_utc(row["updated_at"])
            last_hb_dt = parse_utc(row["last_heartbeat_at"])
            latest_activity = max(
                (dt for dt in (updated_dt, last_hb_dt) if dt is not None),
                default=None,
            )
            if (exp_dt is not None and exp_dt <= instant) or (
                latest_activity is not None and latest_activity <= stale_cutoff
            ):
                expired_slugs.append(str(row["slug"]))

        if not pending_rows and not expired_slugs:
            return DreamReport(
                actor_user_id=actor,
                outcome="quiet",
                token=QUIET_TOKEN,
                topics_updated=(),
                notes_consolidated=0,
                duplicates_removed=0,
                goals_expired=(),
            )

        by_topic: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in pending_rows:
            by_topic[normalize_topic(str(row["topic"] or "general"))].append(row)

        topics_updated: list[str] = []
        consolidated_ids: list[int] = []
        total_dupes = 0

        for topic, items in sorted(by_topic.items()):
            existing_row = self._conn.execute(
                "SELECT summary FROM user_memory WHERE actor_user_id = ? AND topic = ?",
                (actor, topic),
            ).fetchone()
            existing_summary = str(existing_row["summary"]) if existing_row is not None else ""
            entries: list[tuple[str, str]] = []
            for item in items:
                date_prefix = str(item["recorded_at"] or "")[:10]
                note_text = str(item["note"]).strip()
                src = str(item["source_ref"] or "").strip()
                if src:
                    note_text = f"{note_text} ({src})"
                entries.append((date_prefix, note_text))

            merged, fact_count, dupes = _dedupe_memory_lines(existing_summary, entries)
            total_dupes += dupes
            topics_updated.append(topic)
            consolidated_ids.extend(int(item["note_id"]) for item in items)

            if not dry_run:
                self._conn.execute(
                    """
                    INSERT INTO user_memory (actor_user_id, topic, summary, fact_count, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(actor_user_id, topic) DO UPDATE SET
                        summary = excluded.summary,
                        fact_count = excluded.fact_count,
                        updated_at = excluded.updated_at
                    """,
                    (actor, topic, merged, fact_count, stamp),
                )

        if not dry_run:
            if consolidated_ids:
                placeholders = ",".join("?" for _ in consolidated_ids)
                self._conn.execute(
                    f"UPDATE user_memory_buffer SET consolidated_at = ? WHERE note_id IN ({placeholders})",
                    [stamp, *consolidated_ids],
                )
            for slug in expired_slugs:
                self._conn.execute(
                    """
                    UPDATE user_goals
                    SET status = 'expired', updated_at = ?
                    WHERE actor_user_id = ? AND slug = ? AND status = 'active'
                    """,
                    (stamp, actor, slug),
                )
            summary_parts: list[str] = []
            if consolidated_ids:
                summary_parts.append(
                    f"consolidated {len(consolidated_ids)} note(s) across {', '.join(topics_updated)} "
                    f"(deduped {total_dupes})"
                )
            if expired_slugs:
                summary_parts.append(f"expired {len(expired_slugs)} stale goal(s): {', '.join(expired_slugs)}")
            self._conn.execute(
                """
                INSERT INTO proactive_runs (actor_user_id, kind, outcome, summary, ran_at)
                VALUES (?, 'dreaming', 'consolidated', ?, ?)
                """,
                (actor, f"{QUIET_TOKEN} " + "; ".join(summary_parts), stamp),
            )
            self._conn.commit()

        return DreamReport(
            actor_user_id=actor,
            outcome="consolidated",
            token=QUIET_TOKEN,
            topics_updated=tuple(topics_updated),
            notes_consolidated=len(consolidated_ids),
            duplicates_removed=total_dupes,
            goals_expired=tuple(sorted(expired_slugs)),
        )

    def dream_all(
        self,
        *,
        now: datetime | None = None,
        stale_goal_days: int = 30,
        dry_run: bool = False,
    ) -> list[DreamReport]:
        """Run quiet dreaming for every user with pending notes or active goals."""
        actor_rows = self._conn.execute(
            """
            SELECT actor_user_id FROM user_memory_buffer WHERE consolidated_at IS NULL
            UNION
            SELECT actor_user_id FROM user_goals WHERE status = 'active'
            ORDER BY actor_user_id ASC
            """
        ).fetchall()
        reports: list[DreamReport] = []
        for row in actor_rows:
            reports.append(
                self.dream_consolidate(
                    str(row["actor_user_id"]),
                    now=now,
                    stale_goal_days=stale_goal_days,
                    dry_run=dry_run,
                )
            )
        return reports
