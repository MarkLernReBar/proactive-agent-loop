from __future__ import annotations

from datetime import datetime, timedelta, timezone

from proactive_agent_loop.heartbeat import (
    HeartbeatEvaluator,
    NotificationPayload,
    ProactiveScheduler,
    ProbeResult,
)
from proactive_agent_loop.memory import (
    QUIET_TOKEN,
    AttentionBudget,
    ChannelContext,
    Goal,
    ProactiveMemoryStore,
)


def _dm(user: str = "u_ops") -> ChannelContext:
    return ChannelContext(actor_user_id=user, channel_id="D_OPS", is_direct_message=True)


def test_heartbeat_notifies_once_then_suppresses_duplicate_digest() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Watch build", finish_line="All checks green", slug="watch-build", now=t0)

    sent: list[NotificationPayload] = []

    def probe(_goal: Goal) -> ProbeResult:
        return ProbeResult(signals=("Build #42 passed integration tests",), current_state="Build #42 green")

    evaluator = HeartbeatEvaluator(
        store,
        probe,
        budget=AttentionBudget(max_nudges_per_day=5, cooldown_hours=0.0, quiet_hours_start=None, quiet_hours_end=None),
        notifier=lambda p: (sent.append(p) is None, "ok"),
    )

    first = evaluator.evaluate_pass(now=t0)
    assert first.checked == 1 and first.notified == 1 and first.quiet == 0
    assert first.decisions[0].reason == "delivered"
    assert len(sent) == 1

    # Same signal again -> duplicate content hash suppressed with [quiet]
    second = evaluator.evaluate_pass(now=t0 + timedelta(hours=1))
    assert second.checked == 1 and second.notified == 0 and second.quiet == 1
    assert second.decisions[0].token == QUIET_TOKEN
    assert second.decisions[0].reason == "duplicate_digest"
    assert len(sent) == 1


def test_heartbeat_emits_quiet_when_probe_returns_no_signals() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Monitor queue", finish_line="Backlog empty", now=t0)

    sent: list[NotificationPayload] = []
    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: (),
        budget=AttentionBudget(quiet_hours_start=None, quiet_hours_end=None),
        notifier=lambda p: (sent.append(p) is None, "ok"),
    )

    report = evaluator.evaluate_pass(now=t0)
    assert report.notified == 0 and report.quiet == 1
    assert report.decisions[0].token == QUIET_TOKEN
    assert report.decisions[0].reason == "no_new_signals"
    assert sent == []


def test_heartbeat_enforces_quiet_hours_without_calling_probe_or_notifier() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    night = datetime(2026, 6, 15, 23, 15, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Overnight check", finish_line="No alerts", now=night - timedelta(hours=5))

    probe_calls = 0
    sent: list[NotificationPayload] = []

    def probe(_g: Goal) -> ProbeResult:
        nonlocal probe_calls
        probe_calls += 1
        return ProbeResult(signals=("Urgent change",))

    evaluator = HeartbeatEvaluator(
        store,
        probe,
        budget=AttentionBudget(quiet_hours_start=22, quiet_hours_end=7, timezone_name="UTC"),
        notifier=lambda p: (sent.append(p) is None, "ok"),
    )

    report = evaluator.evaluate_pass(now=night)
    assert report.quiet == 1 and report.notified == 0
    assert report.decisions[0].token == QUIET_TOKEN
    assert report.decisions[0].reason == "quiet_hours"
    assert probe_calls == 0
    assert sent == []


def test_heartbeat_enforces_per_goal_cooldown_and_resumes_after() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Track latency", finish_line="p99 < 150ms", now=t0)

    current_signal = ["p99 dropped to 210ms"]
    sent: list[NotificationPayload] = []
    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: current_signal,
        budget=AttentionBudget(max_nudges_per_day=10, cooldown_hours=4.0, quiet_hours_start=None, quiet_hours_end=None),
        notifier=lambda p: (sent.append(p) is None, "ok"),
    )

    p1 = evaluator.evaluate_pass(now=t0)
    assert p1.notified == 1

    # Brand new signal 2 hours later is still inside 4h cooldown
    current_signal[0] = "p99 dropped to 180ms"
    p2 = evaluator.evaluate_pass(now=t0 + timedelta(hours=2))
    assert p2.notified == 0 and p2.quiet == 1
    assert p2.decisions[0].reason == "cooldown_active"
    assert p2.decisions[0].token == QUIET_TOKEN

    # 4 hours later cooldown has elapsed -> notification goes through
    p3 = evaluator.evaluate_pass(now=t0 + timedelta(hours=4))
    assert p3.notified == 1
    assert len(sent) == 2


def test_heartbeat_exhausts_daily_attention_budget_and_resets_next_day() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    day1 = datetime(2026, 6, 15, 10, 0, tzinfo=timezone.utc)
    for idx in range(3):
        store.upsert_goal(
            dm,
            title=f"Goal {idx}",
            finish_line=f"Finish {idx}",
            slug=f"goal-{idx}",
            now=day1 + timedelta(seconds=idx),
        )

    sent: list[NotificationPayload] = []
    evaluator = HeartbeatEvaluator(
        store,
        lambda g: [f"Update for {g.slug}"],
        budget=AttentionBudget(max_nudges_per_day=2, cooldown_hours=0.0, quiet_hours_start=None, quiet_hours_end=None),
        notifier=lambda p: (sent.append(p) is None, "ok"),
    )

    r1 = evaluator.evaluate_pass(now=day1 + timedelta(minutes=5))
    assert r1.checked == 3
    assert r1.notified == 2
    assert r1.quiet == 1
    assert r1.decisions[2].reason == "budget_exhausted"
    assert r1.decisions[2].token == QUIET_TOKEN
    assert len(sent) == 2

    # Next UTC day resets budget so goal-2 delivers
    day2 = datetime(2026, 6, 16, 10, 0, tzinfo=timezone.utc)
    r2 = evaluator.evaluate_pass(now=day2)
    assert r2.notified == 1
    assert [d.goal_slug for d in r2.decisions if d.outcome == "notified"] == ["goal-2"]


def test_notifier_failure_records_error_without_poisoning_digest() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Watch invoice", finish_line="Paid", slug="watch-invoice", now=t0)

    should_fail = [True]

    def flaky_notifier(_p: NotificationPayload) -> tuple[bool, str]:
        if should_fail[0]:
            return False, "webhook 503"
        return True, "delivered"

    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: ["Invoice marked paid"],
        budget=AttentionBudget(quiet_hours_start=None, quiet_hours_end=None),
        notifier=flaky_notifier,
    )

    failed = evaluator.evaluate_pass(now=t0)
    assert failed.errors == 1 and failed.notified == 0
    assert failed.decisions[0].outcome == "error"
    assert failed.decisions[0].token == QUIET_TOKEN

    # Digest was NOT saved on error, so retry succeeds once notifier recovers
    should_fail[0] = False
    recovered = evaluator.evaluate_pass(now=t0 + timedelta(minutes=5))
    assert recovered.notified == 1 and recovered.errors == 0


def test_dry_run_previews_notifications_without_mutating_state() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Dry test", finish_line="Done", now=t0)

    called = 0

    def notifier(_p: NotificationPayload) -> tuple[bool, str]:
        nonlocal called
        called += 1
        return True, "ok"

    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: ["Fresh state"],
        budget=AttentionBudget(quiet_hours_start=None, quiet_hours_end=None),
        notifier=notifier,
    )

    preview = evaluator.evaluate_pass(now=t0, dry_run=True)
    assert preview.notified == 1
    assert preview.decisions[0].reason == "dry_run"
    assert called == 0
    assert store.list_runs(dm.actor_user_id) == []


def test_paused_completed_and_future_goals_are_skipped() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Paused", finish_line="Done", slug="g-paused", status="paused", now=t0)
    store.upsert_goal(dm, title="Completed", finish_line="Done", slug="g-done", status="completed", now=t0)
    store.upsert_goal(
        dm,
        title="Future",
        finish_line="Done",
        slug="g-future",
        next_check_at=t0 + timedelta(hours=3),
        now=t0,
    )

    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: ["Change"],
        budget=AttentionBudget(quiet_hours_start=None, quiet_hours_end=None),
    )
    report = evaluator.evaluate_pass(now=t0)
    assert report.checked == 0 and report.notified == 0


def test_proactive_scheduler_runs_heartbeat_and_once_daily_quiet_dream() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t_dream = datetime(2026, 6, 15, 3, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Check SLA", finish_line="SLA 99.9%", now=t_dream - timedelta(hours=1))
    store.buffer_note(dm, topic="sla", note="Region us-east has tighter error budget", now=t_dream - timedelta(minutes=30))

    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: ["SLA steady at 99.95%"],
        budget=AttentionBudget(quiet_hours_start=22, quiet_hours_end=7, timezone_name="UTC"),
    )
    scheduler = ProactiveScheduler(evaluator, heartbeat_seconds=3600, dream_hour=2)

    tick1 = scheduler.tick(now_mono=100.0, now_utc=t_dream)
    assert tick1["skipped"] is False
    assert tick1["heartbeat"].quiet == 1  # 03:00 UTC is in quiet hours
    assert len(tick1["dreaming"]) == 1
    assert tick1["dreaming"][0].token == QUIET_TOKEN
    assert tick1["dreaming"][0].notes_consolidated == 1

    # Immediate second tick skips both heartbeat and dreaming
    tick2 = scheduler.tick(now_mono=110.0, now_utc=t_dream + timedelta(seconds=10))
    assert tick2["skipped"] is True and tick2["token"] == QUIET_TOKEN
