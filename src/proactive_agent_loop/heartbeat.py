"""Read-only scheduled heartbeat evaluator with quiet attention budgets.

Evaluates active user goals against fresh read-only probes while enforcing:
1. Quiet hours (emits `[quiet]` without waking the user).
2. Daily attention budgets (`max_nudges_per_day` counted from persisted run logs).
3. Per-goal cooldown windows (`cooldown_hours`).
4. Duplicate suppression via SHA-256 content digests (`last_digest`).
5. Explicit `[quiet]` no-op token whenever nothing actionable changed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo

from proactive_agent_loop.memory import (
    QUIET_TOKEN,
    AttentionBudget,
    DreamReport,
    Goal,
    ProactiveMemoryStore,
    compute_content_digest,
    ensure_utc,
    parse_utc,
    redact_secrets,
)


@dataclass(frozen=True)
class ProbeResult:
    """Structured output from a strictly read-only goal probe."""

    signals: tuple[str, ...] = ()
    current_state: str = ""
    next_step: str = ""


ReadOnlyProbe = Callable[[Goal], ProbeResult | Sequence[str]]


@dataclass(frozen=True)
class NotificationPayload:
    """Concise, read-only notification dispatched only when a goal has new state."""

    actor_user_id: str
    goal_slug: str
    title: str
    finish_line: str
    signals: tuple[str, ...]
    next_step: str
    content_digest: str
    text: str


Notifier = Callable[[NotificationPayload], tuple[bool, str]]


@dataclass(frozen=True)
class HeartbeatDecision:
    """Outcome for a single evaluated goal during a heartbeat pass."""

    actor_user_id: str
    goal_slug: str
    outcome: Literal["notified", "quiet", "error"]
    token: str
    reason: str
    digest: str = ""
    signals: tuple[str, ...] = ()


@dataclass(frozen=True)
class HeartbeatPassReport:
    """Aggregate result of one heartbeat evaluation pass."""

    checked: int
    notified: int
    quiet: int
    errors: int
    decisions: tuple[HeartbeatDecision, ...] = ()


def build_notification_payload(
    goal: Goal,
    signals: Sequence[str],
    *,
    digest: str,
    next_step_override: str = "",
) -> NotificationPayload:
    """Format a concise, secret-redacted read-only heartbeat update."""
    clean_signals = tuple(redact_secrets(str(s).strip())[:240] for s in signals if str(s).strip())
    title = redact_secrets(goal.title)[:140]
    finish_line = redact_secrets(goal.finish_line)[:220]
    next_step = redact_secrets(next_step_override or goal.next_step)[:220]
    lines = [
        f"Goal: {title} ({goal.slug})",
        f"Finish line: {finish_line}",
        "Observed changes:",
        *(f"- {sig}" for sig in clean_signals[:4]),
    ]
    if next_step:
        lines.append(f"Next step: {next_step}")
    lines.append("Read-only heartbeat check. No external action was taken.")
    return NotificationPayload(
        actor_user_id=goal.actor_user_id,
        goal_slug=goal.slug,
        title=title,
        finish_line=finish_line,
        signals=clean_signals,
        next_step=next_step,
        content_digest=digest,
        text="\n".join(lines),
    )


def _normalize_probe_output(raw: ProbeResult | Sequence[str]) -> ProbeResult:
    if isinstance(raw, ProbeResult):
        cleaned = tuple(str(s).strip() for s in raw.signals if str(s).strip())
        return ProbeResult(signals=cleaned, current_state=raw.current_state, next_step=raw.next_step)
    cleaned = tuple(str(s).strip() for s in raw if str(s).strip())
    return ProbeResult(signals=cleaned)


def _default_noop_notifier(payload: NotificationPayload) -> tuple[bool, str]:
    return True, f"accepted:{payload.content_digest}"


class HeartbeatEvaluator:
    """Scheduled read-only evaluator guarding operator attention with `[quiet]` suppression."""

    def __init__(
        self,
        store: ProactiveMemoryStore,
        probe: ReadOnlyProbe,
        *,
        budget: AttentionBudget | None = None,
        notifier: Notifier | None = None,
    ) -> None:
        self.store = store
        self.probe = probe
        self.budget = budget or AttentionBudget()
        self.notifier = notifier or _default_noop_notifier

    def evaluate_pass(
        self,
        *,
        now: datetime | None = None,
        dry_run: bool = False,
        actor_user_id: str | None = None,
    ) -> HeartbeatPassReport:
        """Inspect due active goals and notify only on unseen, within-budget state changes."""
        instant = ensure_utc(now)
        due_goals = self.store.list_due_active_goals(now=instant, actor_user_id=actor_user_id)

        checked = 0
        notified = 0
        quiet = 0
        errors = 0
        decisions: list[HeartbeatDecision] = []
        in_quiet_hours = self.budget.is_quiet_hour(instant)
        dry_run_nudges: dict[str, int] = {}

        for goal in due_goals:
            checked += 1
            actor = goal.actor_user_id

            if in_quiet_hours:
                quiet += 1
                if not dry_run:
                    self.store.mark_goal_heartbeat(actor, goal.slug, checked_at=instant, notified=False)
                    self.store.record_run(
                        actor,
                        kind="heartbeat",
                        outcome="quiet",
                        summary=f"{QUIET_TOKEN} {goal.slug}: quiet hours active",
                        ran_at=instant,
                    )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="quiet",
                        token=QUIET_TOKEN,
                        reason="quiet_hours",
                    )
                )
                continue

            probe_res = _normalize_probe_output(self.probe(goal))
            if not probe_res.signals:
                quiet += 1
                if not dry_run:
                    self.store.mark_goal_heartbeat(actor, goal.slug, checked_at=instant, notified=False)
                    self.store.record_run(
                        actor,
                        kind="heartbeat",
                        outcome="quiet",
                        summary=f"{QUIET_TOKEN} {goal.slug}: no new signals",
                        ran_at=instant,
                    )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="quiet",
                        token=QUIET_TOKEN,
                        reason="no_new_signals",
                    )
                )
                continue

            digest = compute_content_digest("|".join([goal.slug, *probe_res.signals]))
            if digest == goal.last_digest:
                quiet += 1
                if not dry_run:
                    self.store.mark_goal_heartbeat(actor, goal.slug, checked_at=instant, notified=False)
                    self.store.record_run(
                        actor,
                        kind="heartbeat",
                        outcome="quiet",
                        summary=f"{QUIET_TOKEN} {goal.slug}: duplicate content digest {digest}",
                        ran_at=instant,
                    )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="quiet",
                        token=QUIET_TOKEN,
                        reason="duplicate_digest",
                        digest=digest,
                        signals=probe_res.signals,
                    )
                )
                continue

            last_notified = parse_utc(goal.last_notified_at)
            if (
                last_notified is not None
                and self.budget.cooldown_hours > 0
                and (instant - last_notified) < timedelta(hours=self.budget.cooldown_hours)
            ):
                quiet += 1
                if not dry_run:
                    self.store.mark_goal_heartbeat(actor, goal.slug, checked_at=instant, notified=False)
                    self.store.record_run(
                        actor,
                        kind="heartbeat",
                        outcome="quiet",
                        summary=f"{QUIET_TOKEN} {goal.slug}: cooldown active",
                        ran_at=instant,
                    )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="quiet",
                        token=QUIET_TOKEN,
                        reason="cooldown_active",
                        digest=digest,
                        signals=probe_res.signals,
                    )
                )
                continue

            sent_today = self.store.nudges_sent_today(
                actor,
                now=instant,
                timezone_name=self.budget.timezone_name,
            ) + dry_run_nudges.get(actor, 0)
            if sent_today >= self.budget.max_nudges_per_day:
                quiet += 1
                if not dry_run:
                    self.store.mark_goal_heartbeat(actor, goal.slug, checked_at=instant, notified=False)
                    self.store.record_run(
                        actor,
                        kind="heartbeat",
                        outcome="quiet",
                        summary=(
                            f"{QUIET_TOKEN} {goal.slug}: daily attention budget exhausted "
                            f"({sent_today}/{self.budget.max_nudges_per_day})"
                        ),
                        ran_at=instant,
                    )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="quiet",
                        token=QUIET_TOKEN,
                        reason="budget_exhausted",
                        digest=digest,
                        signals=probe_res.signals,
                    )
                )
                continue

            payload = build_notification_payload(
                goal,
                probe_res.signals,
                digest=digest,
                next_step_override=probe_res.next_step,
            )
            if dry_run:
                notified += 1
                dry_run_nudges[actor] = dry_run_nudges.get(actor, 0) + 1
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="notified",
                        token=payload.text,
                        reason="dry_run",
                        digest=digest,
                        signals=payload.signals,
                    )
                )
                continue

            ok, info = self.notifier(payload)
            if ok:
                notified += 1
                state_summary = probe_res.current_state or "; ".join(payload.signals)
                self.store.mark_goal_heartbeat(
                    actor,
                    goal.slug,
                    checked_at=instant,
                    notified=True,
                    digest=digest,
                    current_state=state_summary,
                    next_step=probe_res.next_step,
                )
                self.store.record_run(
                    actor,
                    kind="heartbeat",
                    outcome="notified",
                    summary=f"Notified {goal.slug}: {payload.signals[0][:180]}",
                    ran_at=instant,
                )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="notified",
                        token=payload.text,
                        reason="delivered",
                        digest=digest,
                        signals=payload.signals,
                    )
                )
            else:
                errors += 1
                self.store.record_run(
                    actor,
                    kind="heartbeat",
                    outcome="error",
                    summary=f"Notification failed for {goal.slug}: {info[:180]}",
                    ran_at=instant,
                )
                decisions.append(
                    HeartbeatDecision(
                        actor_user_id=actor,
                        goal_slug=goal.slug,
                        outcome="error",
                        token=QUIET_TOKEN,
                        reason=f"notifier_error:{info[:120]}",
                        digest=digest,
                        signals=payload.signals,
                    )
                )

        return HeartbeatPassReport(
            checked=checked,
            notified=notified,
            quiet=quiet,
            errors=errors,
            decisions=tuple(decisions),
        )


class ProactiveScheduler:
    """Tick coordinator combining periodic heartbeats and once-nightly quiet dreaming."""

    def __init__(
        self,
        evaluator: HeartbeatEvaluator,
        *,
        heartbeat_seconds: int = 3600,
        dream_hour: int = 2,
        stale_goal_days: int = 30,
    ) -> None:
        self.evaluator = evaluator
        self.heartbeat_seconds = max(60, int(heartbeat_seconds))
        self.dream_hour = max(0, min(23, int(dream_hour)))
        self.stale_goal_days = max(1, int(stale_goal_days))
        self._next_heartbeat_mono = 0.0
        self._last_dream_date: str | None = None

    def tick(
        self,
        *,
        now_mono: float | None = None,
        now_utc: datetime | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run due heartbeat and once-per-day quiet dreaming passes."""
        mono = time.monotonic() if now_mono is None else now_mono
        instant = ensure_utc(now_utc)
        tz = ZoneInfo(self.evaluator.budget.timezone_name)
        local_dt = instant.astimezone(tz)
        today = local_dt.strftime("%Y-%m-%d")

        need_heartbeat = mono >= self._next_heartbeat_mono
        need_dream = local_dt.hour >= self.dream_hour and self._last_dream_date != today
        if not need_heartbeat and not need_dream:
            return {"status": "ok", "skipped": True, "token": QUIET_TOKEN}

        result: dict[str, Any] = {"status": "ok", "skipped": False}
        if need_heartbeat:
            hb_report = self.evaluator.evaluate_pass(now=instant, dry_run=dry_run)
            result["heartbeat"] = hb_report
            self._next_heartbeat_mono = mono + self.heartbeat_seconds
        if need_dream:
            dream_reports: list[DreamReport] = self.evaluator.store.dream_all(
                now=instant,
                stale_goal_days=self.stale_goal_days,
                dry_run=dry_run,
            )
            result["dreaming"] = dream_reports
            self._last_dream_date = today
        return result
