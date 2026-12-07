from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from proactive_agent_loop._frontmatter import FrontmatterError, format_yaml_scalar, parse_frontmatter
from proactive_agent_loop.heartbeat import HeartbeatEvaluator, NotificationPayload
from proactive_agent_loop.learning_loop import CandidateRefusal, LearningLoopStore
from proactive_agent_loop.memory import (
    MAX_TOPIC_SUMMARY_CHARS,
    AttentionBudget,
    ChannelContext,
    ProactiveMemoryStore,
)


def test_frontmatter_parser_handles_block_scalars_inline_lists_and_rejects_malformed() -> None:
    doc = (
        "---\n"
        "name: edge-case\n"
        "description: |\n"
        "  First line.\n"
        "  Second line.\n"
        'tags: ["alpha, beta", gamma]\n'
        "enabled: true\n"
        "count: 4\n"
        "# comment line\n"
        "---\n"
        "Body text.\n"
    )
    meta, body = parse_frontmatter(doc)
    assert meta["name"] == "edge-case"
    assert meta["description"] == "First line.\nSecond line."
    assert meta["tags"] == ["alpha, beta", "gamma"]
    assert meta["enabled"] is True
    assert meta["count"] == 4
    assert body.strip() == "Body text."

    assert format_yaml_scalar("a: b") == '"a: b"'
    assert format_yaml_scalar(None) == "null"

    for bad in (
        "---\nname: unclosed\n",
        "---\nname: \"unclosed quote\n---\n",
        "---\n  indented_top: bad\n---\n",
        "---\nmissing_colon_line\n---\n",
    ):
        with pytest.raises(FrontmatterError):
            parse_frontmatter(bad)


def test_attention_budget_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="max_nudges_per_day"):
        AttentionBudget(max_nudges_per_day=-1)
    with pytest.raises(ValueError, match="both be set"):
        AttentionBudget(quiet_hours_start=22, quiet_hours_end=None)
    with pytest.raises(ValueError, match="0..23"):
        AttentionBudget(quiet_hours_start=24, quiet_hours_end=7)
    with pytest.raises(Exception):
        AttentionBudget(timezone_name="Not/A_Real_Zone")


def test_dreaming_caps_topic_summary_and_processes_multiple_users() -> None:
    store = ProactiveMemoryStore()
    u1 = ChannelContext(actor_user_id="u_one", channel_id="D1", is_direct_message=True)
    u2 = ChannelContext(actor_user_id="u_two", channel_id="D2", is_direct_message=True)
    t0 = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)

    for idx in range(25):
        store.buffer_note(
            u1,
            topic="ops",
            note=f"Observation {idx:02d}: " + ("x" * 160),
            now=t0,
        )
    store.buffer_note(u2, topic="ops", note="User two durable preference", now=t0)

    reports = store.dream_all(now=t0)
    assert [r.actor_user_id for r in reports] == ["u_one", "u_two"]

    u1_mem = store.read_memory(u1, topic="ops")
    summary = u1_mem["topics"][0].summary
    assert len(summary) <= MAX_TOPIC_SUMMARY_CHARS
    assert "Observation 24:" in summary


def test_learning_loop_trace_anomaly_and_invalid_correction_verdict(tmp_path: Path) -> None:
    store = LearningLoopStore(tmp_path / "proposals")
    path = store.ingest_trace_anomaly(
        thread_id="th-77",
        anomaly_kind="loop_repetition",
        observed_behavior="Retried fetch_page 4 times on 504.",
        expected_behavior="Back off after 2 timeouts and report degraded upstream.",
        proposed_diff="+ stop retry loop after 2 consecutive 504 errors",
        target_file="skills/http-fetch/SKILL.md",
        evidence=("sp-1", "sp-2", "sp-3"),
    )
    assert path.is_file()

    with pytest.raises(CandidateRefusal, match="verdict"):
        store.ingest_user_correction(
            message_id="m1",
            actor="u1",
            verdict="unknown",  # type: ignore[arg-type]
            observed_behavior="x",
            expected_behavior="y",
            proposed_diff="+z",
            target_file="skills/a/SKILL.md",
            evidence=("e1",),
        )


def test_heartbeat_redacts_secret_shapes_emitted_by_probe() -> None:
    store = ProactiveMemoryStore()
    dm = ChannelContext(actor_user_id="u_sec", channel_id="D_SEC", is_direct_message=True)
    t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
    store.upsert_goal(dm, title="Check webhook", finish_line="Healthy", now=t0)

    fake_key = "sk-" + "synthetic0123456789abcdef"
    delivered: list[NotificationPayload] = []
    evaluator = HeartbeatEvaluator(
        store,
        lambda _g: [f"Error with key {fake_key} in header"],
        budget=AttentionBudget(quiet_hours_start=None, quiet_hours_end=None),
        notifier=lambda p: (delivered.append(p) is None, "ok"),
    )
    res = evaluator.evaluate_pass(now=t0)
    assert res.notified == 1
    assert fake_key not in delivered[0].text
    assert "[redacted]" in delivered[0].text
