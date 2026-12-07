from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from proactive_agent_loop.memory import (
    QUIET_TOKEN,
    AccessDeniedError,
    AttentionBudget,
    ChannelContext,
    ProactiveMemoryStore,
    SecretRejectedError,
)


def _dm(user: str = "u_alice", channel: str = "D_ALICE") -> ChannelContext:
    return ChannelContext(actor_user_id=user, channel_id=channel, is_direct_message=True)


def _shared(user: str = "u_alice", channel: str = "C_TEAM") -> ChannelContext:
    return ChannelContext(actor_user_id=user, channel_id=channel, is_direct_message=False)


def test_shared_channel_access_is_denied_everywhere() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    shared = _shared()
    store.upsert_goal(dm, title="Track deploy", finish_line="v2 healthy")
    store.buffer_note(dm, topic="ops", note="Prefer morning rollouts")

    with pytest.raises(AccessDeniedError):
        store.upsert_goal(shared, title="Leak", finish_line="Never")
    with pytest.raises(AccessDeniedError):
        store.list_goals(shared)
    with pytest.raises(AccessDeniedError):
        store.buffer_note(shared, topic="ops", note="Should fail")
    with pytest.raises(AccessDeniedError):
        store.read_memory(shared)
    with pytest.raises(AccessDeniedError):
        store.forget_memory(shared)

    assert store.render_dm_prompt_note(shared) == ""
    dm_note = store.render_dm_prompt_note(dm)
    assert "Track deploy" in dm_note
    assert "Prefer morning rollouts" in dm_note


def test_users_are_strictly_isolated_in_store() -> None:
    store = ProactiveMemoryStore()
    alice = _dm("u_alice", "D_1")
    bob = _dm("u_bob", "D_2")

    store.upsert_goal(alice, title="Alice rollout", finish_line="Alice finished")
    store.buffer_note(alice, topic="prefs", note="Alice prefers concise tables")

    assert store.list_goals(bob) == []
    assert store.read_memory(bob) == {"topics": [], "pending_buffer": []}
    assert store.render_dm_prompt_note(bob) == ""


def test_secret_shapes_rejected_in_goals_and_notes() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    fake_api_key = "sk-" + "synthetic0123456789abcdef"
    fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"

    with pytest.raises(SecretRejectedError):
        store.upsert_goal(
            dm,
            title="Rotate key",
            finish_line=f"Replace {fake_api_key} everywhere",
        )
    with pytest.raises(SecretRejectedError):
        store.buffer_note(
            dm,
            topic="db",
            note="DSN is postgresql://admin:syntheticpass@db.example.com/prod",
        )
    with pytest.raises(SecretRejectedError):
        store.buffer_note(
            dm,
            topic="keys",
            note=fake_pem,
        )


def test_goal_lifecycle_transitions_and_validation() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        store.upsert_goal(dm, title="Missing finish", finish_line="   ")

    goal = store.upsert_goal(dm, title="Upgrade cluster", finish_line="All nodes on 1.32", now=t0)
    assert goal.slug == "upgrade-cluster"
    assert goal.status == "active"

    paused = store.transition_goal(dm, goal.slug, "paused", current_state="Waiting on window", now=t0 + timedelta(hours=1))
    assert paused is not None and paused.status == "paused"
    assert len(store.list_goals(dm, include_closed=False)) == 1

    completed = store.transition_goal(dm, goal.slug, "completed", current_state="All 6 nodes upgraded", now=t0 + timedelta(hours=2))
    assert completed is not None and completed.status == "completed"
    assert store.list_goals(dm, include_closed=False) == []
    assert len(store.list_goals(dm, include_closed=True)) == 1


def test_nightly_dreaming_dedupes_notes_and_expires_stale_goals() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 5, 1, 10, 0, tzinfo=timezone.utc)
    dream_time = datetime(2026, 6, 15, 2, 30, tzinfo=timezone.utc)

    store.upsert_goal(
        dm,
        title="Stale abandoned migration",
        finish_line="Cutover complete",
        slug="stale-migration",
        now=t0,
    )
    store.upsert_goal(
        dm,
        title="Explicitly expired ticket",
        finish_line="Closed before June 10",
        slug="expired-ticket",
        expires_at=datetime(2026, 6, 10, 0, 0, tzinfo=timezone.utc),
        now=datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc),
    )
    store.upsert_goal(
        dm,
        title="Fresh active goal",
        finish_line="Shipped",
        slug="fresh-goal",
        now=dream_time - timedelta(days=2),
    )

    store.buffer_note(dm, topic="deploy", note="Drain worker queue before restart", now=dream_time - timedelta(hours=5))
    store.buffer_note(dm, topic="deploy", note="Drain  worker queue before restart", now=dream_time - timedelta(hours=3))
    store.buffer_note(dm, topic="deploy", note="Verify checksum after restart", source_ref="run-12", now=dream_time - timedelta(hours=1))

    report = store.dream_consolidate(dm.actor_user_id, now=dream_time, stale_goal_days=30)
    assert report.outcome == "consolidated"
    assert report.token == QUIET_TOKEN
    assert report.notes_consolidated == 3
    assert report.duplicates_removed == 1
    assert report.topics_updated == ("deploy",)
    assert set(report.goals_expired) == {"stale-migration", "expired-ticket"}

    mem = store.read_memory(dm, topic="deploy")
    assert mem["pending_buffer"] == []
    assert len(mem["topics"]) == 1
    assert mem["topics"][0].fact_count == 2
    assert "Drain worker queue before restart" in mem["topics"][0].summary
    assert "Verify checksum after restart (run-12)" in mem["topics"][0].summary

    # Fresh goal stays active; stale and expired goals moved to expired
    assert store.get_goal(dm, "fresh-goal").status == "active"  # type: ignore[union-attr]
    assert store.get_goal(dm, "stale-migration").status == "expired"  # type: ignore[union-attr]
    assert store.get_goal(dm, "expired-ticket").status == "expired"  # type: ignore[union-attr]

    # Second run is idempotent and quiet
    second = store.dream_consolidate(dm.actor_user_id, now=dream_time + timedelta(minutes=5), stale_goal_days=30)
    assert second.outcome == "quiet"
    assert second.token == QUIET_TOKEN
    assert second.notes_consolidated == 0
    assert second.goals_expired == ()


def test_dreaming_dry_run_does_not_mutate_store() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    t0 = datetime(2026, 6, 1, 10, 0, tzinfo=timezone.utc)
    store.buffer_note(dm, topic="alerts", note="Ignore maintenance bursts on Sunday", now=t0)
    store.upsert_goal(dm, title="Old task", finish_line="Done", expires_at=t0 - timedelta(days=1), now=t0 - timedelta(days=2))

    dry = store.dream_consolidate(dm.actor_user_id, now=t0, dry_run=True)
    assert dry.outcome == "consolidated"
    assert dry.notes_consolidated == 1
    assert dry.goals_expired == ("old-task",)

    mem = store.read_memory(dm)
    assert len(mem["pending_buffer"]) == 1
    assert mem["topics"] == []
    assert store.get_goal(dm, "old-task").status == "active"  # type: ignore[union-attr]


def test_forget_memory_single_topic_and_all() -> None:
    store = ProactiveMemoryStore()
    dm = _dm()
    store.buffer_note(dm, topic="alpha", note="Keep alpha concise")
    store.buffer_note(dm, topic="beta", note="Keep beta detailed")
    store.dream_consolidate(dm.actor_user_id)

    deleted_alpha = store.forget_memory(dm, topic="alpha")
    assert deleted_alpha["topics_deleted"] == 1
    remaining = store.read_memory(dm)
    assert [t.topic for t in remaining["topics"]] == ["beta"]

    deleted_all = store.forget_memory(dm)
    assert deleted_all["topics_deleted"] == 1
    assert store.read_memory(dm) == {"topics": [], "pending_buffer": []}


def test_attention_budget_quiet_hours_wrap_and_daytime() -> None:
    overnight = AttentionBudget(quiet_hours_start=22, quiet_hours_end=7, timezone_name="America/New_York")
    # 03:00 UTC is 23:00 EDT (in quiet hours)
    assert overnight.is_quiet_hour(datetime(2026, 6, 15, 3, 0, tzinfo=timezone.utc)) is True
    # 10:30 UTC is 06:30 EDT (in quiet hours)
    assert overnight.is_quiet_hour(datetime(2026, 6, 15, 10, 30, tzinfo=timezone.utc)) is True
    # 11:00 UTC is 07:00 EDT (exclusive end -> outside quiet hours)
    assert overnight.is_quiet_hour(datetime(2026, 6, 15, 11, 0, tzinfo=timezone.utc)) is False

    daytime = AttentionBudget(quiet_hours_start=13, quiet_hours_end=15, timezone_name="UTC")
    assert daytime.is_quiet_hour(datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)) is True
    assert daytime.is_quiet_hour(datetime(2026, 6, 15, 15, 0, tzinfo=timezone.utc)) is False


def test_sqlite_file_persistence_across_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "proactive.sqlite"
    dm = _dm()
    with ProactiveMemoryStore(db_file) as store:
        store.upsert_goal(dm, title="Ship release", finish_line="Tag v1.0 pushed")
        store.buffer_note(dm, topic="release", note="Sign wheel before upload")
        store.dream_consolidate(dm.actor_user_id)

    with ProactiveMemoryStore(db_file) as reopened:
        goals = reopened.list_goals(dm)
        assert len(goals) == 1
        assert goals[0].slug == "ship-release"
        mem = reopened.read_memory(dm, topic="release")
        assert len(mem["topics"]) == 1
        assert "Sign wheel before upload" in mem["topics"][0].summary
