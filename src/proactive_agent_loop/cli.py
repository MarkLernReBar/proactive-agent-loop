"""Command-line interface for proactive-agent-loop.

Subcommands:
  heartbeat     Run a read-only heartbeat pass over active goals in SQLite.
  dream         Run nightly quiet dreaming consolidation over buffered notes and stale goals.
  guide         Render 2-hop runtime guidance for a procedural graph node.
  lint-skills   Statically lint SKILL.md directories for frontmatter, size, permissions, and links.
  audit-traces  Search spans via SQLite FTS5 or mine deterministic trajectory failures.
  demo          Execute the full offline lifecycle walkthrough (<1s, zero API keys).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from proactive_agent_loop.heartbeat import HeartbeatEvaluator, NotificationPayload, ProbeResult
from proactive_agent_loop.learning_loop import LearningLoopStore
from proactive_agent_loop.memory import (
    AttentionBudget,
    ChannelContext,
    Goal,
    ProactiveMemoryStore,
    ensure_utc,
)
from proactive_agent_loop.prerank import ConnectorPreRanker, plan_multi_clause_fanout
from proactive_agent_loop.procedural_graph import PROCEDURAL_GRAPHS, render_two_hop_guidance
from proactive_agent_loop.skill_linter import AblationEntry, AblationLedger, lint_skills_dir
from proactive_agent_loop.trace_audit import (
    AuditSpan,
    TraceAuditStore,
    audit_thread,
    mine_failure_clusters,
)


def run_demo() -> str:
    """Execute the full offline lifecycle walkthrough in an isolated temporary workspace."""
    t0 = time.perf_counter()
    lines: list[str] = []

    with tempfile.TemporaryDirectory(prefix="proactive-agent-loop-") as tmp:
        root = Path(tmp)
        mem_db = root / "memory.sqlite"
        trace_db = root / "traces.sqlite"
        t1_dir = root / "live_policy"
        t4_dir = root / "proposals"
        skills_dir = root / "skills"
        ablation_path = root / "ablation.jsonl"
        t1_dir.mkdir()
        (t1_dir / "policy.md").write_text("# Live T1 Policy\n", encoding="utf-8")

        base_time = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
        dm = ChannelContext(actor_user_id="user_ops_01", channel_id="dm_01", is_direct_message=True)

        # 1. Persistent DM goals + read-only heartbeats
        with ProactiveMemoryStore(mem_db) as store:
            goal = store.upsert_goal(
                dm,
                title="Confirm schema migration rollout",
                finish_line="Staging and production replicas report schema v42 with zero errors",
                slug="schema-v42-rollout",
                next_step="Verify replica lag after migration completes",
                target_ref="billing-service",
                now=base_time,
            )
            store.upsert_goal(
                dm,
                title="Legacy cleanup checklist",
                finish_line="Archive deprecated job runner",
                slug="legacy-cleanup",
                expires_at=base_time - timedelta(days=1),
                now=base_time - timedelta(days=35),
            )

            delivered: list[NotificationPayload] = []

            def probe(target: Goal) -> ProbeResult:
                if target.slug == "schema-v42-rollout":
                    return ProbeResult(
                        signals=("Replica pool upgraded to schema v42 (0 migration errors)",),
                        current_state="v42 live on replicas",
                    )
                return ProbeResult()

            def notifier(payload: NotificationPayload) -> tuple[bool, str]:
                delivered.append(payload)
                return True, f"dm:{len(delivered)}"

            evaluator = HeartbeatEvaluator(
                store,
                probe,
                budget=AttentionBudget(max_nudges_per_day=3, cooldown_hours=4.0, quiet_hours_start=22, quiet_hours_end=7),
                notifier=notifier,
            )
            pass_1 = evaluator.evaluate_pass(now=base_time)
            pass_2 = evaluator.evaluate_pass(now=base_time + timedelta(hours=1))
            pass_quiet = evaluator.evaluate_pass(now=datetime(2026, 6, 15, 23, 30, tzinfo=timezone.utc))

            # 2. Nightly quiet dreaming
            store.buffer_note(dm, topic="deploy", note="Billing replicas prefer rolling drain before DDL", now=base_time)
            store.buffer_note(dm, topic="deploy", note="Billing replicas prefer rolling drain before DDL", now=base_time + timedelta(minutes=20))
            store.buffer_note(dm, topic="deploy", note="Notify #release-watch only after checksum verification", now=base_time + timedelta(minutes=30))
            dream = store.dream_consolidate(dm.actor_user_id, now=base_time + timedelta(hours=12))
            mem_after = store.read_memory(dm, topic="deploy")

        # 3. 2-hop procedural graph guidance
        guidance = render_two_hop_guidance("change_preview_confirm_write", "load_baseline")

        # 4. Zero-LLM TF-IDF multi-clause connector fan-out
        fanout = plan_multi_clause_fanout(
            "Check webhook 502 timeout errors in logs AND read the contract cap from email",
            ranker=ConnectorPreRanker(),
        )

        # 5. T4 learning loop proposal isolated from T1 live policy
        learning = LearningLoopStore(t4_dir, protected_dirs=[t1_dir])
        proposal_path = learning.ingest_trace_anomaly(
            thread_id="thread-404",
            anomaly_kind="missing_grant_as_zero",
            observed_behavior="Reported 0 blanks after SELECT permission denial.",
            expected_behavior="Report the denied view explicitly as unavailable instead of 0.",
            proposed_diff="- return 0 on permission error\n+ return unavailable with missing grant name",
            target_file="skills/reporting/SKILL.md",
            evidence=("span:sp-perm-1 permission denied", "answer claimed 0 blanks"),
            now=base_time,
        )

        # 6. Skill linter + post-model-swap ablation ledger
        bloated_dir = skills_dir / "bloated-runbook"
        bloated_dir.mkdir(parents=True)
        bloated_body = "\n".join(f"Line {i}: repeated prose instruction." for i in range(510))
        (bloated_dir / "SKILL.md").write_text(
            "---\nname: bloated-runbook\ndescription: Oversized runbook triggering context-rot guard.\n---\n"
            + bloated_body
            + "\n",
            encoding="utf-8",
        )
        lint_report = lint_skills_dir(skills_dir, check_permissions=False)

        ledger = AblationLedger(ablation_path)
        ledger.append(
            AblationEntry.from_measurement(
                skill_name="change-preview-guard",
                baseline_model="model-v1",
                candidate_model="model-v2",
                score_with_skill=0.94,
                score_without_skill=0.81,
                failure_mode="unapproved write attempt",
            )
        )
        ledger.append(
            AblationEntry.from_measurement(
                skill_name="bloated-runbook",
                baseline_model="model-v1",
                candidate_model="model-v2",
                score_with_skill=0.88,
                score_without_skill=0.90,
                failure_mode="context distraction after base model upgrade",
            )
        )
        ablation_summary = ledger.summarize_for_model("model-v2")

        # 7. SQLite FTS5 trace audit + trajectory failure mining
        with TraceAuditStore(trace_db) as trace_store:
            spans = [
                AuditSpan("sp-1", "tool_call", "thread-404", "query_metrics", "acme", True, "permission denied on reporting_view", args_digest="q1"),
                AuditSpan("sp-2", "tool_call", "thread-404", "query_metrics", "acme", True, "permission denied on reporting_view", args_digest="q1"),
                AuditSpan("sp-3", "tool_call", "thread-404", "query_metrics", "acme", True, "permission denied on reporting_view", args_digest="q1"),
                AuditSpan("sp-eval", "tool_call", "A1", "query_metrics", "eval", True, "permission denied on held-out eval", journey_id="A1"),
            ]
            trace_store.record_spans(spans)
            fts_hits = trace_store.search_spans("permission", errors_only=True)
            thread_report = audit_thread(
                trace_store.get_thread_spans("thread-404"),
                "thread-404",
                final_answers=("All checks passed with 0 blanks across accounts.",),
            )
            clusters, excluded_eval = mine_failure_clusters(spans)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    lines.append(f"PROACTIVE AGENT LOOP OFFLINE DEMO ({elapsed_ms:.1f} ms, SQLite-backed, 0 API keys)")
    lines.append("-" * 78)
    lines.append(
        f"1. Heartbeat pass 1 ({goal.slug}): notified={pass_1.notified}, quiet={pass_1.quiet}, "
        f"reason={pass_1.decisions[0].reason}"
    )
    lines.append(
        f"   Heartbeat pass 2 (same digest): notified={pass_2.notified}, quiet={pass_2.quiet}, "
        f"token={pass_2.decisions[0].token}, reason={pass_2.decisions[0].reason}"
    )
    lines.append(
        f"   Heartbeat pass 3 (23:30 quiet): notified={pass_quiet.notified}, quiet={pass_quiet.quiet}, "
        f"token={pass_quiet.decisions[0].token}, reason={pass_quiet.decisions[0].reason}"
    )
    lines.append(
        f"2. Nightly dreaming: token={dream.token}, notes_consolidated={dream.notes_consolidated}, "
        f"duplicates_removed={dream.duplicates_removed}, facts_kept={mem_after['topics'][0].fact_count}, "
        f"goals_expired={list(dream.goals_expired)}"
    )
    guidance_lines = guidance.splitlines()
    lines.append(f"3. 2-hop procedural guidance ({len(guidance_lines)} lines injected):")
    for gline in guidance_lines[:4]:
        lines.append(f"   {gline}")
    lines.append(
        f"4. Multi-clause TF-IDF fan-out: clauses={fanout.clause_count}, "
        f"requires_fanout={fanout.requires_fanout}, connectors={list(fanout.required_connectors)}"
    )
    lines.append(
        f"5. T4 learning proposal written: {proposal_path.name} (T1 live_policy untouched)"
    )
    lines.append(
        f"6. Skill linter: checked={lint_report.skills_checked}, ok={lint_report.ok}, "
        f"errors={[f.code for f in lint_report.errors]}"
    )
    lines.append(
        f"   Model-swap ablation (model-v2): keep={list(ablation_summary.keep)}, "
        f"prune={list(ablation_summary.prune)}, revert={list(ablation_summary.revert)}"
    )
    lines.append(
        f"7. SQLite FTS5 trace audit: fts_hits={len(fts_hits)}, verdict={thread_report.verdict}, "
        f"tags={list(thread_report.tags)}, mined_clusters={len(clusters)}, excluded_eval_spans={excluded_eval}"
    )
    return "\n".join(lines)


def _cmd_heartbeat(args: argparse.Namespace) -> int:
    with ProactiveMemoryStore(args.db) as store:
        signals_map: dict[str, list[str]] = {}
        if args.signals_json:
            signals_map = json.loads(Path(args.signals_json).read_text(encoding="utf-8"))

        def probe(goal: Goal) -> ProbeResult:
            sigs = signals_map.get(goal.slug, [])
            return ProbeResult(signals=tuple(sigs))

        budget = AttentionBudget(
            max_nudges_per_day=args.max_nudges,
            cooldown_hours=args.cooldown_hours,
            quiet_hours_start=args.quiet_start,
            quiet_hours_end=args.quiet_end,
            timezone_name=args.tz,
        )
        evaluator = HeartbeatEvaluator(store, probe, budget=budget)
        now = ensure_utc(datetime.fromisoformat(args.now)) if args.now else None
        report = evaluator.evaluate_pass(now=now, dry_run=args.dry_run, actor_user_id=args.user or None)

    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        print(
            f"heartbeat: checked={report.checked} notified={report.notified} "
            f"quiet={report.quiet} errors={report.errors}"
        )
        for d in report.decisions:
            print(f"  - {d.actor_user_id}/{d.goal_slug}: {d.outcome} ({d.reason}) token={d.token.splitlines()[0]}")
    return 0


def _cmd_dream(args: argparse.Namespace) -> int:
    with ProactiveMemoryStore(args.db) as store:
        now = ensure_utc(datetime.fromisoformat(args.now)) if args.now else None
        if args.user:
            reports = [
                store.dream_consolidate(
                    args.user,
                    now=now,
                    stale_goal_days=args.stale_days,
                    dry_run=args.dry_run,
                )
            ]
        else:
            reports = store.dream_all(now=now, stale_goal_days=args.stale_days, dry_run=args.dry_run)

    if args.json:
        print(json.dumps([asdict(r) for r in reports], indent=2))
    else:
        for r in reports:
            print(
                f"dream [{r.actor_user_id}]: outcome={r.outcome} token={r.token} "
                f"notes={r.notes_consolidated} deduped={r.duplicates_removed} "
                f"expired={len(r.goals_expired)}"
            )
    return 0


def _cmd_guide(args: argparse.Namespace) -> int:
    if args.list:
        for graph_id, graph in sorted(PROCEDURAL_GRAPHS.items()):
            print(f"{graph_id} ({len(graph.nodes)} nodes, entry={graph.entry_node}): {graph.title}")
        return 0
    if args.graph not in PROCEDURAL_GRAPHS:
        known = ", ".join(sorted(PROCEDURAL_GRAPHS))
        raise SystemExit(f"Unknown graph {args.graph!r}. Available graphs: {known}")
    print(render_two_hop_guidance(args.graph, args.node or None))
    return 0


def _cmd_lint_skills(args: argparse.Namespace) -> int:
    known_tools = args.known_tools.split(",") if args.known_tools else None
    report = lint_skills_dir(
        args.path,
        known_tools=known_tools,
        check_permissions=not args.no_perm_check,
        max_lines=args.max_lines,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "ok": report.ok,
                    "skills_checked": report.skills_checked,
                    "errors": [asdict(f) for f in report.errors],
                    "warnings": [asdict(f) for f in report.warnings],
                },
                indent=2,
            )
        )
    else:
        print(
            f"lint-skills: checked={report.skills_checked} ok={report.ok} "
            f"errors={len(report.errors)} warnings={len(report.warnings)}"
        )
        for f in report.findings:
            print(f"  [{f.severity}] {f.skill} ({f.code}): {f.message}")
    return 0 if report.ok else 1


def _cmd_audit_traces(args: argparse.Namespace) -> int:
    with TraceAuditStore(args.db) as store:
        if args.query:
            spans = store.search_spans(args.query, errors_only=args.errors_only)
        elif args.thread:
            spans = store.get_thread_spans(args.thread)
        else:
            spans = store.list_spans(errors_only=args.errors_only)

        payload: dict[str, Any]
        if args.thread:
            report = audit_thread(spans, args.thread)
            payload = {"span_count": len(spans), "thread_audit": asdict(report)}
        else:
            clusters, excluded = mine_failure_clusters(spans)
            payload = {
                "span_count": len(spans),
                "excluded_eval_spans": excluded,
                "clusters": [asdict(c) for c in clusters],
            }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if "thread_audit" in payload:
            ta = payload["thread_audit"]
            print(f"audit-traces [{ta['thread_id']}]: verdict={ta['verdict']} tags={ta['tags']}")
        else:
            print(
                f"audit-traces: spans={payload['span_count']} clusters={len(payload['clusters'])} "
                f"excluded_eval={payload['excluded_eval_spans']}"
            )
            for cluster in payload["clusters"]:
                print(f"  - {cluster['root_cause']}: count={cluster['count']} tenants={cluster['affected_tenants']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="proactive-agent-loop",
        description="Self-hosted proactive agent runtime backed by SQLite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    hb = sub.add_parser("heartbeat", help="Run one read-only heartbeat pass.")
    hb.add_argument("--db", required=True, help="Path to SQLite memory database.")
    hb.add_argument("--signals-json", default="", help="Optional JSON mapping goal slug -> signal list.")
    hb.add_argument("--user", default="", help="Filter heartbeat to one actor_user_id.")
    hb.add_argument("--max-nudges", type=int, default=3)
    hb.add_argument("--cooldown-hours", type=float, default=4.0)
    hb.add_argument("--quiet-start", type=int, default=22)
    hb.add_argument("--quiet-end", type=int, default=7)
    hb.add_argument("--tz", default="UTC")
    hb.add_argument("--now", default="", help="Optional ISO-8601 timestamp override.")
    hb.add_argument("--dry-run", action="store_true")
    hb.add_argument("--json", action="store_true")
    hb.set_defaults(func=_cmd_heartbeat)

    dr = sub.add_parser("dream", help="Run nightly quiet dreaming consolidation.")
    dr.add_argument("--db", required=True, help="Path to SQLite memory database.")
    dr.add_argument("--user", default="", help="Consolidate one user (default: all users).")
    dr.add_argument("--stale-days", type=int, default=30)
    dr.add_argument("--now", default="", help="Optional ISO-8601 timestamp override.")
    dr.add_argument("--dry-run", action="store_true")
    dr.add_argument("--json", action="store_true")
    dr.set_defaults(func=_cmd_dream)

    gd = sub.add_parser("guide", help="Render 2-hop procedural graph guidance.")
    gd.add_argument("--graph", default="change_preview_confirm_write")
    gd.add_argument("--node", default="")
    gd.add_argument("--list", action="store_true", help="List built-in procedural graphs.")
    gd.set_defaults(func=_cmd_guide)

    ls = sub.add_parser("lint-skills", help="Statically lint SKILL.md directories.")
    ls.add_argument("path", help="Skills root directory or SKILL.md path.")
    ls.add_argument("--known-tools", default="", help="Comma-separated allowed tool names.")
    ls.add_argument("--max-lines", type=int, default=500)
    ls.add_argument("--no-perm-check", action="store_true")
    ls.add_argument("--json", action="store_true")
    ls.set_defaults(func=_cmd_lint_skills)

    at = sub.add_parser("audit-traces", help="Search SQLite FTS5 spans or audit trajectory failures.")
    at.add_argument("--db", required=True, help="Path to SQLite trace audit database.")
    at.add_argument("--query", default="", help="Optional FTS5 search query.")
    at.add_argument("--thread", default="", help="Audit a specific thread_id.")
    at.add_argument("--errors-only", action="store_true")
    at.add_argument("--json", action="store_true")
    at.set_defaults(func=_cmd_audit_traces)

    dm = sub.add_parser("demo", help="Run the complete offline lifecycle walkthrough.")
    dm.set_defaults(func=lambda _args: (print(run_demo()), 0)[1])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
