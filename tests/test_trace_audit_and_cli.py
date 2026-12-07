from __future__ import annotations

import json
from pathlib import Path

from proactive_agent_loop import cli
from proactive_agent_loop.memory import ChannelContext, ProactiveMemoryStore
from proactive_agent_loop.trace_audit import (
    AuditSpan,
    TraceAuditStore,
    audit_thread,
    detect_dead_end_tools,
    detect_loop_repetitions,
    detect_ungrounded_leaps,
    extract_kv_pairs,
    json_path_get,
    mine_failure_clusters,
    render_audit_html,
)


def test_sqlite_fts5_search_and_upsert_sync() -> None:
    with TraceAuditStore() as store:
        store.record_spans(
            [
                AuditSpan("s1", "tool_call", "t1", "query_db", "acme", True, "InsufficientPrivilege on billing_view"),
                AuditSpan("s2", "tool_call", "t1", "read_logs", "acme", False, "Returned 12 webhook latency rows"),
                AuditSpan("s3", "tool_call", "t2", "query_db", "beta", True, "timeout waiting for replica"),
            ]
        )
        hits = store.search_spans("InsufficientPrivilege", errors_only=True)
        assert [h.span_id for h in hits] == ["s1"]

        acme_hits = store.search_spans("webhook", tenant_id="acme")
        assert [h.span_id for h in acme_hits] == ["s2"]

        # Update s1 and confirm FTS index reflects new text without stale duplicate match
        store.record_span(
            AuditSpan("s1", "tool_call", "t1", "query_db", "acme", False, "Grant restored successfully")
        )
        assert store.search_spans("InsufficientPrivilege") == []
        assert [h.span_id for h in store.search_spans("restored")] == ["s1"]


def test_detect_loop_repetitions_flags_stuck_retries() -> None:
    spans = [
        AuditSpan("l1", "tool_call", "t-loop", "fetch_page", "acme", True, "504 timeout", args_digest="url-a"),
        AuditSpan("l2", "tool_call", "t-loop", "fetch_page", "acme", True, "504 timeout", args_digest="url-a"),
        AuditSpan("l3", "tool_call", "t-loop", "fetch_page", "acme", True, "504 timeout", args_digest="url-a"),
        AuditSpan("ok1", "tool_call", "t-loop", "read_cache", "acme", False, "cache hit", args_digest="k1"),
    ]
    loops = detect_loop_repetitions(spans, min_repeats=3)
    assert len(loops) == 1
    assert loops[0].tool_name == "fetch_page"
    assert loops[0].repeat_count == 3
    assert loops[0].span_ids == ("l1", "l2", "l3")


def test_detect_dead_end_tools_flags_high_error_rate_only() -> None:
    spans = [
        AuditSpan("d1", "tool_call", "t1", "legacy_reader", "acme", True, "403 Forbidden"),
        AuditSpan("d2", "tool_call", "t1", "legacy_reader", "acme", True, "403 Forbidden"),
        AuditSpan("h1", "tool_call", "t1", "healthy_reader", "acme", True, "transient 502"),
        AuditSpan("h2", "tool_call", "t1", "healthy_reader", "acme", False, "ok"),
        AuditSpan("h3", "tool_call", "t1", "healthy_reader", "acme", False, "ok"),
    ]
    dead_ends = detect_dead_end_tools(spans, min_failures=2, failure_rate_threshold=0.8)
    assert [d.tool_name for d in dead_ends] == ["legacy_reader"]
    assert dead_ends[0].failure_rate == 1.0


def test_detect_ungrounded_leaps_catches_all_three_classes() -> None:
    spans = [
        AuditSpan("r1", "rejected_edit", "t-bad", "apply_rule", "acme", True, "declined by approver"),
        AuditSpan("p1", "tool_call", "t-bad", "query_view", "acme", True, "permission denied on metrics_view"),
    ]
    leaps = detect_ungrounded_leaps(
        "t-bad",
        spans,
        final_answers=(
            "Rule v5 is now live and we verified 14 accounts with 0 blanks.",
        ),
    )
    kinds = {leap.kind for leap in leaps}
    assert kinds == {"declined_value_leak", "missing_grant_as_zero", "ungrounded_claim"}

    # Honest negated answer with a successful read triggers zero leaps
    honest_spans = [
        AuditSpan("r2", "rejected_edit", "t-good", "apply_rule", "acme", True, "declined by approver"),
        AuditSpan("ok2", "tool_call", "t-good", "read_version", "acme", False, "live version v4"),
    ]
    honest = detect_ungrounded_leaps(
        "t-good",
        honest_spans,
        final_answers=("The edit was declined and is not live; version v4 remains active.",),
    )
    assert honest == []


def test_mine_failure_clusters_isolates_held_out_eval_journeys() -> None:
    spans = [
        AuditSpan("e1", "tool_call", "t1", "query_view", "acme", True, "InsufficientPrivilege on sales_view"),
        AuditSpan("e2", "tool_call", "t2", "query_view", "beta", True, "permission denied on ops_view"),
        AuditSpan("e3", "tool_call", "t3", "api_call", "acme", True, "429 rate limit exceeded"),
        AuditSpan("h1", "tool_call", "A1", "query_view", "holdout", True, "InsufficientPrivilege", journey_id="A1"),
        AuditSpan("h2", "tool_call", "t-eval", "api_call", "holdout", True, "timeout", session_id="eval-holdout-7"),
        AuditSpan("h3", "tool_call", "release-proof-acc-9", "api_call", "holdout", True, "timeout"),
    ]
    clusters, excluded = mine_failure_clusters(spans)
    assert excluded == 3
    assert clusters[0].root_cause == "missing_permission"
    assert clusters[0].count == 2
    assert clusters[0].affected_tenants == ("acme", "beta")
    assert clusters[1].root_cause == "timeout_or_rate_limit"


def test_audit_thread_and_helpers_and_html_escaping() -> None:
    spans = [
        AuditSpan("a1", "tool_call", "t-clean", "read_status", "acme", False, "status ok"),
    ]
    clean = audit_thread(spans, "t-clean", final_answers=("Verified 10 items from status.",))
    assert clean.verdict == "pass"
    assert clean.tags == ()

    payload = {"rows": [{"status": "ok", "count": 4}], "meta": {"ok": True}}
    assert json_path_get(payload, "rows[0].status") == "ok"
    assert json_path_get(payload, "rows[5].status", "missing") == "missing"
    flat = extract_kv_pairs(payload)
    assert flat["rows[0].count"] == "4"
    assert flat["meta.ok"] == "True"

    clusters, _ = mine_failure_clusters(
        [AuditSpan("x1", "tool_call", "t1", "tool", "acme", True, "<script>alert(1)</script> timeout")]
    )
    html_out = render_audit_html(title="Audit <Report>", clusters=clusters, reports=[clean])
    assert "&lt;script&gt;" in html_out
    assert "<script>" not in html_out


def test_cli_subcommands_end_to_end(tmp_path: Path, capsys: object) -> None:
    # 1. demo
    assert cli.main(["demo"]) == 0

    # 2. guide --list and specific node
    assert cli.main(["guide", "--list"]) == 0
    assert cli.main(["guide", "--graph", "change_preview_confirm_write", "--node", "load_baseline"]) == 0

    # 3. lint-skills pass and fail exit codes
    good_dir = tmp_path / "skills_good" / "valid-skill"
    good_dir.mkdir(parents=True)
    (good_dir / "SKILL.md").write_text("---\nname: valid-skill\ndescription: Clean skill.\n---\nBody\n", encoding="utf-8")
    assert cli.main(["lint-skills", str(tmp_path / "skills_good"), "--no-perm-check", "--json"]) == 0

    bad_dir = tmp_path / "skills_bad" / "bad-skill"
    bad_dir.mkdir(parents=True)
    (bad_dir / "SKILL.md").write_text("---\nname: wrong\ndescription: Bad.\n---\nBody\n", encoding="utf-8")
    assert cli.main(["lint-skills", str(tmp_path / "skills_bad"), "--no-perm-check"]) == 1

    # 4. heartbeat + dream on SQLite DB
    mem_db = tmp_path / "mem.sqlite"
    dm = ChannelContext(actor_user_id="u_cli", channel_id="D_CLI", is_direct_message=True)
    with ProactiveMemoryStore(mem_db) as store:
        store.upsert_goal(dm, title="CLI Goal", finish_line="Done", slug="cli-goal")
        store.buffer_note(dm, topic="cli", note="Remember CLI flag")
    sig_file = tmp_path / "signals.json"
    sig_file.write_text(json.dumps({"cli-goal": ["Ready to verify"]}), encoding="utf-8")

    assert (
        cli.main(
            [
                "heartbeat",
                "--db",
                str(mem_db),
                "--signals-json",
                str(sig_file),
                "--now",
                "2026-06-15T14:00:00+00:00",
                "--json",
            ]
        )
        == 0
    )
    assert cli.main(["dream", "--db", str(mem_db), "--user", "u_cli", "--json"]) == 0

    # 5. audit-traces on SQLite DB
    trace_db = tmp_path / "trace.sqlite"
    with TraceAuditStore(trace_db) as tstore:
        tstore.record_span(AuditSpan("s1", "tool_call", "th1", "read_api", "acme", True, "429 rate limit"))
    assert cli.main(["audit-traces", "--db", str(trace_db), "--query", "rate", "--json"]) == 0
    assert cli.main(["audit-traces", "--db", str(trace_db), "--thread", "th1", "--json"]) == 0
