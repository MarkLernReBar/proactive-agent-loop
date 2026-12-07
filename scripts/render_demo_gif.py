#!/usr/bin/env python3
"""Render a crisp 960x560 dark-theme terminal demo GIF and poster PNG from live output."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from proactive_agent_loop.heartbeat import (  # noqa: E402
    HeartbeatEvaluator,
    NotificationPayload,
    ProbeResult,
)
from proactive_agent_loop.learning_loop import (  # noqa: E402
    LearningLoopStore,
    TierViolationError,
)
from proactive_agent_loop.memory import (  # noqa: E402
    AttentionBudget,
    ChannelContext,
    Goal,
    ProactiveMemoryStore,
)
from proactive_agent_loop.prerank import (  # noqa: E402
    ConnectorPreRanker,
    plan_multi_clause_fanout,
)
from proactive_agent_loop.procedural_graph import render_two_hop_guidance  # noqa: E402
from proactive_agent_loop.skill_linter import (  # noqa: E402
    AblationEntry,
    AblationLedger,
    lint_skills_dir,
)
from proactive_agent_loop.trace_audit import (  # noqa: E402
    AuditSpan,
    TraceAuditStore,
    audit_thread,
    mine_failure_clusters,
)

WIDTH = 960
HEIGHT = 560

BG_OUTER = (9, 13, 22)
BG_WINDOW = (15, 20, 32)
BG_CHROME = (21, 28, 44)
BG_CARD = (20, 27, 43)
BORDER_WINDOW = (38, 49, 71)
BORDER_CARD = (45, 58, 84)
BORDER_ACCENT = (46, 114, 150)

TEXT_PRIMARY = (226, 232, 240)
TEXT_BRIGHT = (248, 250, 252)
TEXT_MUTED = (148, 163, 184)
TEXT_DIM = (100, 116, 139)

CYAN = (56, 189, 248)
INDIGO = (165, 180, 252)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)

DOT_RED = (255, 95, 86)
DOT_YELLOW = (255, 189, 46)
DOT_GREEN = (39, 201, 63)

Span = tuple[str, tuple[int, int, int], bool]
FontSet = tuple[
    ImageFont.FreeTypeFont,
    ImageFont.FreeTypeFont,
    ImageFont.FreeTypeFont,
    ImageFont.FreeTypeFont,
]


def _load_fonts() -> FontSet:
    candidates = [
        ("/System/Library/Fonts/Menlo.ttc", 0, 1),
        ("/System/Library/Fonts/SFNSMono.ttf", 0, 0),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0, 0),
    ]
    for path, reg_idx, bold_idx in candidates:
        if Path(path).is_file():
            reg = ImageFont.truetype(path, 13, index=reg_idx)
            bold = ImageFont.truetype(path, 13, index=bold_idx)
            small = ImageFont.truetype(path, 11, index=reg_idx)
            small_bold = ImageFont.truetype(path, 11, index=bold_idx)
            return reg, bold, small, small_bold
    raise FileNotFoundError("No monospace TrueType font found for GIF rendering")


def _capture_real_outputs() -> dict[str, Any]:
    """Execute the real offline SQLite lifecycle and return live observed metrics."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="proactive-agent-loop-gif-") as tmp:
        root = Path(tmp)
        mem_db = root / "memory.sqlite"
        trace_db = root / "traces.sqlite"
        t1_dir = root / "live_policy"
        t4_dir = root / "proposals"
        skills_dir = root / "skills"
        ablation_path = root / "ablation.jsonl"
        t1_dir.mkdir()
        t1_policy = t1_dir / "policy.md"
        t1_policy.write_text("# Live T1 Policy\n", encoding="utf-8")
        t1_before = t1_policy.read_text(encoding="utf-8")

        base_time = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)
        dm = ChannelContext(actor_user_id="user_ops_01", channel_id="dm_01", is_direct_message=True)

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
                budget=AttentionBudget(
                    max_nudges_per_day=3,
                    cooldown_hours=4.0,
                    quiet_hours_start=22,
                    quiet_hours_end=7,
                ),
                notifier=notifier,
            )
            pass_1 = evaluator.evaluate_pass(now=base_time)
            pass_2 = evaluator.evaluate_pass(now=base_time + timedelta(hours=1))
            pass_quiet = evaluator.evaluate_pass(
                now=datetime(2026, 6, 15, 23, 30, tzinfo=timezone.utc)
            )

            store.buffer_note(
                dm,
                topic="deploy",
                note="Billing replicas prefer rolling drain before DDL",
                now=base_time,
            )
            store.buffer_note(
                dm,
                topic="deploy",
                note="Billing replicas prefer rolling drain before DDL",
                now=base_time + timedelta(minutes=20),
            )
            store.buffer_note(
                dm,
                topic="deploy",
                note="Notify #release-watch only after checksum verification",
                now=base_time + timedelta(minutes=30),
            )
            dream = store.dream_consolidate(dm.actor_user_id, now=base_time + timedelta(hours=12))
            mem_after = store.read_memory(dm, topic="deploy")

        guidance = render_two_hop_guidance("change_preview_confirm_write", "load_baseline")
        fanout = plan_multi_clause_fanout(
            "Check webhook 502 timeout errors in logs AND read the contract cap from email",
            ranker=ConnectorPreRanker(),
        )

        t1_blocked = False
        try:
            LearningLoopStore(t1_dir, protected_dirs=[t1_dir])
        except TierViolationError:
            t1_blocked = True

        learning = LearningLoopStore(t4_dir, protected_dirs=[t1_dir])
        proposal_path = learning.ingest_trace_anomaly(
            thread_id="thread-404",
            anomaly_kind="missing_grant_as_zero",
            observed_behavior="Reported 0 blanks after SELECT permission denial.",
            expected_behavior="Report the denied view explicitly as unavailable instead of 0.",
            proposed_diff="- return 0 on permission error\n+ return unavailable with grant name",
            target_file="skills/reporting/SKILL.md",
            evidence=("span:sp-perm-1 permission denied", "answer claimed 0 blanks"),
            now=base_time,
        )
        t1_untouched = t1_policy.read_text(encoding="utf-8") == t1_before

        bloated_dir = skills_dir / "bloated-runbook"
        bloated_dir.mkdir(parents=True)
        bloated_body = "\n".join(f"Line {i}: repeated prose instruction." for i in range(510))
        bloated_text = (
            "---\n"
            "name: bloated-runbook\n"
            "description: Oversized runbook triggering context-rot guard.\n"
            "---\n"
            + bloated_body
            + "\n"
        )
        (bloated_dir / "SKILL.md").write_text(bloated_text, encoding="utf-8")
        bloated_line_count = len(bloated_text.splitlines())
        lint_report = lint_skills_dir(skills_dir, check_permissions=False)

        ledger = AblationLedger(ablation_path)
        entry_keep = AblationEntry.from_measurement(
            skill_name="change-preview-guard",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.94,
            score_without_skill=0.81,
            failure_mode="unapproved write attempt",
        )
        entry_revert = AblationEntry.from_measurement(
            skill_name="bloated-runbook",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.88,
            score_without_skill=0.90,
            failure_mode="context distraction after base model upgrade",
        )
        ledger.append(entry_keep)
        ledger.append(entry_revert)
        ablation_summary = ledger.summarize_for_model("model-v2")

        with TraceAuditStore(trace_db) as trace_store:
            spans = [
                AuditSpan(
                    "sp-1",
                    "tool_call",
                    "thread-404",
                    "query_metrics",
                    "acme",
                    True,
                    "permission denied on reporting_view",
                    args_digest="q1",
                ),
                AuditSpan(
                    "sp-2",
                    "tool_call",
                    "thread-404",
                    "query_metrics",
                    "acme",
                    True,
                    "permission denied on reporting_view",
                    args_digest="q1",
                ),
                AuditSpan(
                    "sp-3",
                    "tool_call",
                    "thread-404",
                    "query_metrics",
                    "acme",
                    True,
                    "permission denied on reporting_view",
                    args_digest="q1",
                ),
                AuditSpan(
                    "sp-eval",
                    "tool_call",
                    "A1",
                    "query_metrics",
                    "eval",
                    True,
                    "permission denied on held-out eval",
                    journey_id="A1",
                ),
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

    return {
        "elapsed_ms": elapsed_ms,
        "goal_slug": goal.slug,
        "pass_1": {
            "notified": pass_1.notified,
            "quiet": pass_1.quiet,
            "reason": pass_1.decisions[0].reason,
            "delivery": "dm:1" if delivered else "none",
            "signal": "Replica pool upgraded to schema v42 (0 migration errors)",
        },
        "pass_2": {
            "notified": pass_2.notified,
            "quiet": pass_2.quiet,
            "token": pass_2.decisions[0].token,
            "reason": pass_2.decisions[0].reason,
        },
        "pass_quiet": {
            "notified": pass_quiet.notified,
            "quiet": pass_quiet.quiet,
            "token": pass_quiet.decisions[0].token,
            "reason": pass_quiet.decisions[0].reason,
        },
        "dream": {
            "token": dream.token,
            "notes_consolidated": dream.notes_consolidated,
            "duplicates_removed": dream.duplicates_removed,
            "facts_kept": mem_after["topics"][0].fact_count,
            "goals_expired": list(dream.goals_expired),
        },
        "guidance_lines": guidance.splitlines(),
        "fanout": {
            "clauses": fanout.clause_count,
            "requires_fanout": fanout.requires_fanout,
            "connectors": list(fanout.required_connectors),
        },
        "proposal_name": proposal_path.name,
        "t1_untouched": t1_untouched,
        "t1_blocked": t1_blocked,
        "lint": {
            "checked": lint_report.skills_checked,
            "ok": lint_report.ok,
            "errors": [f.code for f in lint_report.errors],
            "bloated_lines": bloated_line_count,
        },
        "ablation": {
            "keep": list(ablation_summary.keep),
            "prune": list(ablation_summary.prune),
            "revert": list(ablation_summary.revert),
            "keep_delta": entry_keep.delta_score,
            "revert_delta": entry_revert.delta_score,
        },
        "trace": {
            "fts_hits": len(fts_hits),
            "verdict": thread_report.verdict,
            "tags": list(thread_report.tags),
            "mined_clusters": len(clusters),
            "excluded_eval_spans": excluded_eval,
        },
    }


def _draw_chrome(
    img: Image.Image,
    *,
    step_label: str,
    progress: float,
    small: ImageFont.FreeTypeFont,
    small_bold: ImageFont.FreeTypeFont,
) -> ImageDraw.ImageDraw:
    draw = ImageDraw.Draw(img)
    win = (20, 16, WIDTH - 20, HEIGHT - 16)
    draw.rounded_rectangle(win, radius=14, fill=BG_WINDOW, outline=BORDER_WINDOW, width=1)

    draw.rounded_rectangle((21, 17, WIDTH - 21, 54), radius=13, fill=BG_CHROME)
    draw.rectangle((21, 40, WIDTH - 21, 54), fill=BG_CHROME)
    draw.line((21, 54, WIDTH - 21, 54), fill=BORDER_WINDOW, width=1)

    for idx, color in enumerate((DOT_RED, DOT_YELLOW, DOT_GREEN)):
        cx = 42 + idx * 20
        cy = 35
        draw.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=color)

    title = "proactive-agent-loop  |  54 tests  |  stdlib + SQLite"
    bbox = draw.textbbox((0, 0), title, font=small)
    tw = bbox[2] - bbox[0]
    draw.text(((WIDTH - tw) // 2, 29), title, font=small, fill=TEXT_MUTED)

    pb = draw.textbbox((0, 0), step_label, font=small_bold)
    pw = pb[2] - pb[0] + 18
    px2 = WIDTH - 34
    px1 = px2 - pw
    draw.rounded_rectangle(
        (px1, 24, px2, 46),
        radius=10,
        fill=(24, 42, 64),
        outline=BORDER_ACCENT,
        width=1,
    )
    draw.text((px1 + 9, 29), step_label, font=small_bold, fill=CYAN)

    draw.rectangle((21, HEIGHT - 44, WIDTH - 21, HEIGHT - 17), fill=BG_CHROME)
    draw.line((21, HEIGHT - 44, WIDTH - 21, HEIGHT - 44), fill=BORDER_WINDOW, width=1)
    draw.text(
        (38, HEIGHT - 36),
        "Python 3.11+ stdlib + SQLite  |  Zero API keys  |  Offline deterministic loop",
        font=small,
        fill=TEXT_DIM,
    )

    bar_x1 = WIDTH - 210
    bar_x2 = WIDTH - 38
    bar_y1 = HEIGHT - 32
    bar_y2 = HEIGHT - 26
    draw.rounded_rectangle((bar_x1, bar_y1, bar_x2, bar_y2), radius=3, fill=(30, 41, 59))
    fill_w = max(8, int((bar_x2 - bar_x1) * min(max(progress, 0.0), 1.0)))
    draw.rounded_rectangle((bar_x1, bar_y1, bar_x1 + fill_w, bar_y2), radius=3, fill=CYAN)
    return draw


def _draw_spans(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    spans: list[Span],
    reg: ImageFont.FreeTypeFont,
    bold: ImageFont.FreeTypeFont,
    *,
    cursor: bool = False,
    max_x: int = WIDTH - 50,
) -> None:
    cx = x
    for text, color, is_bold in spans:
        font = bold if is_bold else reg
        draw.text((cx, y), text, font=font, fill=color)
        cx += int(draw.textlength(text, font=font))
    if cx > max_x:
        joined = "".join(t for t, _, _ in spans)
        raise ValueError(f"Text clips right edge at y={y}: cx={cx} > {max_x} ({joined!r})")
    if cursor:
        draw.rectangle((cx + 2, y + 2, cx + 10, y + 15), fill=CYAN)


def _draw_command_line(
    draw: ImageDraw.ImageDraw,
    y: int,
    cmd_text: str,
    reg: ImageFont.FreeTypeFont,
    bold: ImageFont.FreeTypeFont,
    *,
    cursor: bool = False,
) -> None:
    spans: list[Span] = [("$ ", CYAN, True)]
    parts = cmd_text.split(" ")
    for i, part in enumerate(parts):
        prefix = "" if i == 0 else " "
        if part.startswith("--"):
            spans.append((prefix + part, INDIGO, False))
        elif i == 0:
            spans.append((prefix + part, TEXT_BRIGHT, True))
        else:
            spans.append((prefix + part, TEXT_PRIMARY, False))
    _draw_spans(draw, 40, y, spans, reg, bold, cursor=cursor, max_x=WIDTH - 36)


def _typing_slices(text: str, steps: int) -> list[str]:
    if steps <= 1:
        return [text]
    out: list[str] = []
    n = len(text)
    for i in range(1, steps + 1):
        cut = max(1, (n * i) // steps)
        out.append(text[:cut])
    if out[-1] != text:
        out.append(text)
    return out


def _render_scene_1_frames(data: dict[str, Any], fonts: FontSet) -> list[tuple[Image.Image, int]]:
    reg, bold, small, small_bold = fonts
    cmd = "proactive-agent-loop heartbeat --db memory.sqlite --quiet-start 22 --quiet-end 7"
    frames: list[tuple[Image.Image, int]] = []

    typed = _typing_slices(cmd, 8)
    for idx, partial in enumerate(typed):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        prog = 0.04 + 0.10 * ((idx + 1) / len(typed))
        draw = _draw_chrome(
            img,
            step_label="STEP 1/3  HEARTBEAT",
            progress=prog,
            small=small,
            small_bold=small_bold,
        )
        _draw_command_line(draw, 70, partial, reg, bold, cursor=True)
        frames.append((img, 85))

    p1 = data["pass_1"]
    p2 = data["pass_2"]
    pq = data["pass_quiet"]

    cards = [
        {
            "border": BORDER_ACCENT,
            "row1": [
                ("PASS ", GREEN, True),
                ("Pass 1 (14:00 UTC)  ", TEXT_BRIGHT, True),
                (f"goal={data['goal_slug']}  ", CYAN, False),
                (f"[{p1['reason']}]", GREEN, True),
            ],
            "row2": [("signal  ", TEXT_DIM, False), (p1["signal"], TEXT_PRIMARY, False)],
            "row3": [
                ("result  ", TEXT_DIM, False),
                (
                    f"notified={p1['notified']}  quiet={p1['quiet']}  "
                    f"delivery={p1['delivery']}  digest=sha256(pinned)",
                    TEXT_MUTED,
                    False,
                ),
            ],
        },
        {
            "border": BORDER_CARD,
            "row1": [
                ("HOLD ", AMBER, True),
                ("Pass 2 (15:00 UTC)  ", TEXT_BRIGHT, True),
                ("same digest  ", TEXT_MUTED, False),
                (f"token={p2['token']}", AMBER, True),
            ],
            "row2": [
                ("reason  ", TEXT_DIM, False),
                (
                    f"{p2['reason']}  (SHA-256 unchanged since last nudge)",
                    TEXT_PRIMARY,
                    False,
                ),
            ],
            "row3": [
                ("result  ", TEXT_DIM, False),
                (
                    f"notified={p2['notified']}  quiet={p2['quiet']}  "
                    "operator_interruptions=0",
                    TEXT_MUTED,
                    False,
                ),
            ],
        },
        {
            "border": BORDER_CARD,
            "row1": [
                ("HOLD ", AMBER, True),
                ("Pass 3 (23:30 UTC)  ", TEXT_BRIGHT, True),
                ("quiet window  ", TEXT_MUTED, False),
                (f"token={pq['token']}", AMBER, True),
            ],
            "row2": [
                ("reason  ", TEXT_DIM, False),
                (
                    f"{pq['reason']}  (23:30 inside 22:00-07:00 UTC sleep window)",
                    TEXT_PRIMARY,
                    False,
                ),
            ],
            "row3": [
                ("result  ", TEXT_DIM, False),
                (
                    f"notified={pq['notified']}  quiet={pq['quiet']}  "
                    "attention_budget_preserved=True",
                    TEXT_MUTED,
                    False,
                ),
            ],
        },
    ]

    for reveal in range(1, len(cards) + 2):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        prog = 0.14 + 0.19 * (reveal / (len(cards) + 1))
        draw = _draw_chrome(
            img,
            step_label="STEP 1/3  HEARTBEAT",
            progress=prog,
            small=small,
            small_bold=small_bold,
        )
        _draw_command_line(draw, 70, cmd, reg, bold, cursor=False)
        _draw_spans(
            draw,
            40,
            100,
            [
                ("HeartbeatEvaluator ", TEXT_BRIGHT, True),
                ("[READ-ONLY]", CYAN, True),
                ("   dm_only=True  cooldown=4.0h  quiet=22:00-07:00 UTC", TEXT_MUTED, False),
            ],
            reg,
            bold,
        )

        y = 132
        for card in cards[: min(reveal, len(cards))]:
            draw.rounded_rectangle(
                (40, y, WIDTH - 40, y + 84),
                radius=8,
                fill=BG_CARD,
                outline=card["border"],
                width=1,
            )
            _draw_spans(draw, 56, y + 11, card["row1"], reg, bold)
            _draw_spans(draw, 56, y + 35, card["row2"], reg, bold)
            _draw_spans(draw, 56, y + 57, card["row3"], reg, bold)
            y += 96

        if reveal > len(cards):
            draw.rounded_rectangle(
                (40, y + 6, WIDTH - 40, y + 50),
                radius=8,
                fill=(18, 43, 38),
                outline=(45, 138, 108),
                width=1,
            )
            _draw_spans(
                draw,
                56,
                y + 20,
                [
                    ("OK  ", GREEN, True),
                    (
                        "Actionable nudge sent once; duplicate and night pings suppressed as [quiet].",
                        TEXT_BRIGHT,
                        False,
                    ),
                ],
                reg,
                bold,
            )
            frames.append((img, 2300))
        else:
            frames.append((img, 220))

    return frames


def _render_scene_2_frames(data: dict[str, Any], fonts: FontSet) -> list[tuple[Image.Image, int]]:
    reg, bold, small, small_bold = fonts
    cmd = "proactive-agent-loop dream --db memory.sqlite && proactive-agent-loop guide"
    frames: list[tuple[Image.Image, int]] = []

    typed = _typing_slices(cmd, 7)
    for idx, partial in enumerate(typed):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        prog = 0.34 + 0.08 * ((idx + 1) / len(typed))
        draw = _draw_chrome(
            img,
            step_label="STEP 2/3  DREAM + GRAPH",
            progress=prog,
            small=small,
            small_bold=small_bold,
        )
        _draw_command_line(draw, 68, partial, reg, bold, cursor=True)
        frames.append((img, 85))

    dream = data["dream"]
    fanout = data["fanout"]
    n_guide = len(data["guidance_lines"])

    for step in (1, 2):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        prog = 0.48 if step == 1 else 0.62
        draw = _draw_chrome(
            img,
            step_label="STEP 2/3  DREAM + GRAPH",
            progress=prog,
            small=small,
            small_bold=small_bold,
        )
        _draw_command_line(draw, 68, cmd, reg, bold, cursor=False)

        # Card 1: Nightly Quiet Dreaming
        draw.rounded_rectangle(
            (40, 102, WIDTH - 40, 224),
            radius=10,
            fill=BG_CARD,
            outline=BORDER_ACCENT,
            width=1,
        )
        _draw_spans(
            draw,
            56,
            114,
            [("NIGHTLY QUIET DREAMING", CYAN, True)],
            reg,
            bold,
        )
        right_meta = f"token={dream['token']}  |  user_notifications=0"
        rm_w = int(draw.textlength(right_meta, font=small))
        draw.text((WIDTH - 56 - rm_w, 116), right_meta, font=small, fill=AMBER)
        draw.line((56, 136, WIDTH - 56, 136), fill=BORDER_CARD, width=1)

        _draw_spans(
            draw,
            56,
            146,
            [
                ("PASS ", GREEN, True),
                ("Buffered notes   ", TEXT_BRIGHT, False),
                (
                    f"consolidated={dream['notes_consolidated']}  "
                    f"duplicates_removed={dream['duplicates_removed']}  "
                    f"facts_kept={dream['facts_kept']}",
                    TEXT_PRIMARY,
                    False,
                ),
            ],
            reg,
            bold,
        )
        _draw_spans(
            draw,
            56,
            170,
            [
                ("PASS ", GREEN, True),
                ("Stale goals      ", TEXT_BRIGHT, False),
                (
                    f"expired={dream['goals_expired']}  active=['{data['goal_slug']}']",
                    TEXT_PRIMARY,
                    False,
                ),
            ],
            reg,
            bold,
        )
        _draw_spans(
            draw,
            56,
            194,
            [
                ("PASS ", GREEN, True),
                ("SQLite memory    ", TEXT_BRIGHT, False),
                (
                    "topic=deploy  deduped summary compacted silently overnight",
                    TEXT_MUTED,
                    False,
                ),
            ],
            reg,
            bold,
        )

        if step == 2:
            # Card 2: 2-Hop Procedural Guidance
            draw.rounded_rectangle(
                (40, 238, WIDTH - 40, 428),
                radius=10,
                fill=BG_CARD,
                outline=BORDER_CARD,
                width=1,
            )
            _draw_spans(
                draw,
                56,
                250,
                [
                    ("2-HOP PROCEDURAL GRAPH", INDIGO, True),
                    ("   change_preview_confirm_write", TEXT_MUTED, False),
                ],
                reg,
                bold,
            )
            g_meta = f"{n_guide} lines injected (bounded)"
            gm_w = int(draw.textlength(g_meta, font=small))
            draw.text((WIDTH - 56 - gm_w, 252), g_meta, font=small, fill=CYAN)
            draw.line((56, 272, WIDTH - 56, 272), fill=BORDER_CARD, width=1)

            _draw_spans(
                draw,
                56,
                282,
                [
                    ("NOW   ", CYAN, True),
                    ("load_baseline     ", TEXT_BRIGHT, True),
                    ("Read standing rules and baseline metrics before edits.", TEXT_PRIMARY, False),
                ],
                reg,
                bold,
            )
            _draw_spans(
                draw,
                56,
                306,
                [
                    ("EDGE  ", GREEN, True),
                    ("-> preview_change ", TEXT_BRIGHT, False),
                    ("[if edit requested] Run dry-run and record token.", TEXT_PRIMARY, False),
                ],
                reg,
                bold,
            )
            _draw_spans(
                draw,
                56,
                330,
                [
                    ("WARN  ", ROSE, True),
                    ("Pitfall           ", ROSE, True),
                    (
                        "Never jump straight to apply_change without a preview token.",
                        TEXT_BRIGHT,
                        False,
                    ),
                ],
                reg,
                bold,
            )
            _draw_spans(
                draw,
                56,
                354,
                [
                    ("HOP+1 ", INDIGO, True),
                    ("preview_change    ", TEXT_BRIGHT, False),
                    (
                        "Inspect affected records, count deltas, validation warnings.",
                        TEXT_PRIMARY,
                        False,
                    ),
                ],
                reg,
                bold,
            )
            _draw_spans(
                draw,
                56,
                378,
                [
                    ("HOP+2 ", TEXT_MUTED, True),
                    ("confirm_approval  ", TEXT_MUTED, False),
                    (
                        "Wait for human approval receipt before mutating state.",
                        TEXT_MUTED,
                        False,
                    ),
                ],
                reg,
                bold,
            )
            _draw_spans(
                draw,
                56,
                402,
                [
                    (
                        "Active 2-hop neighborhood only; full prose runbooks never dumped into context.",
                        TEXT_DIM,
                        False,
                    )
                ],
                reg,
                bold,
            )

            # Bottom banner: TF-IDF pre-ranker
            draw.rounded_rectangle(
                (40, 442, WIDTH - 40, 494),
                radius=8,
                fill=(18, 28, 46),
                outline=BORDER_CARD,
                width=1,
            )
            _draw_spans(
                draw,
                56,
                460,
                [
                    ("TF-IDF PRE-RANK  ", GREEN, True),
                    (
                        f"clauses={fanout['clauses']}  requires_fanout={fanout['requires_fanout']}  "
                        f"connectors={fanout['connectors']}  (zero LLM calls)",
                        TEXT_PRIMARY,
                        False,
                    ),
                ],
                reg,
                bold,
            )
            frames.append((img, 2500))
        else:
            frames.append((img, 380))

    return frames


def _render_scene_3_frame(
    data: dict[str, Any],
    fonts: FontSet,
    *,
    reveal_guards: int,
    progress: float,
) -> Image.Image:
    reg, bold, small, small_bold = fonts
    cmd = "proactive-agent-loop demo"

    img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
    draw = _draw_chrome(
        img,
        step_label="STEP 3/3  GOVERNANCE PROOF",
        progress=progress,
        small=small,
        small_bold=small_bold,
    )
    _draw_command_line(draw, 66, cmd, reg, bold, cursor=False)

    # Top hero summary box
    draw.rounded_rectangle(
        (40, 94, WIDTH - 40, 220),
        radius=10,
        fill=BG_CARD,
        outline=BORDER_ACCENT,
        width=1,
    )
    _draw_spans(
        draw,
        56,
        106,
        [("PROACTIVE AGENT LOOP  (OFFLINE LIFECYCLE PROOF)", CYAN, True)],
        reg,
        bold,
    )
    meta = f"54 tests  |  SQLite-backed  |  {data['elapsed_ms']:.1f} ms  |  0 API keys"
    meta_w = int(draw.textlength(meta, font=small))
    draw.text((WIDTH - 56 - meta_w, 108), meta, font=small, fill=TEXT_MUTED)
    draw.line((56, 130, WIDTH - 56, 130), fill=BORDER_CARD, width=1)

    short_proposal = data["proposal_name"][:44] + "...md"
    abl = data["ablation"]
    _draw_spans(
        draw,
        56,
        140,
        [
            ("T4 PROPOSAL  ", CYAN, True),
            (short_proposal + "  ", TEXT_BRIGHT, False),
            ("[tier=T4, review_state=proposed]", GREEN, True),
        ],
        reg,
        bold,
    )
    _draw_spans(
        draw,
        56,
        164,
        [
            ("T1 POLICY    ", GREEN, True),
            (f"live_policy/policy.md untouched={data['t1_untouched']}  ", TEXT_PRIMARY, False),
            (f"(TierViolationError blocked={data['t1_blocked']})", TEXT_MUTED, False),
        ],
        reg,
        bold,
    )
    _draw_spans(
        draw,
        56,
        188,
        [
            ("ABLATION     ", AMBER, True),
            ("model-v2: ", TEXT_MUTED, False),
            (f"keep={abl['keep']} ({abl['keep_delta']:+.2f})  ", GREEN, True),
            (f"revert={abl['revert']} ({abl['revert_delta']:+.2f})", ROSE, True),
        ],
        reg,
        bold,
    )

    # Bottom deterministic proof checklist
    draw.rounded_rectangle(
        (40, 230, WIDTH - 40, 504),
        radius=10,
        fill=BG_CARD,
        outline=BORDER_CARD,
        width=1,
    )
    _draw_spans(
        draw,
        56,
        242,
        [
            ("ISOLATION, SKILL LINTER & FTS5 AUDIT PROOFS", GREEN, True),
            ("   live offline SQLite run", TEXT_MUTED, False),
        ],
        reg,
        bold,
    )
    draw.line((56, 264, WIDTH - 56, 264), fill=BORDER_CARD, width=1)

    p1 = data["pass_1"]
    p2 = data["pass_2"]
    pq = data["pass_quiet"]
    dream = data["dream"]
    fanout = data["fanout"]
    lint = data["lint"]
    tr = data["trace"]

    tags_csv = ", ".join(tr["tags"])
    guards: list[list[Span]] = [
        [
            ("PASS  ", GREEN, True),
            ("Heartbeat pass 1        ", TEXT_BRIGHT, False),
            (
                f"{data['goal_slug']}  notified={p1['notified']}  reason={p1['reason']}",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("HOLD  ", AMBER, True),
            ("Duplicate & quiet gate  ", TEXT_BRIGHT, False),
            (
                f"pass2={p2['reason']}, pass3={pq['reason']} -> ",
                TEXT_PRIMARY,
                False,
            ),
            (p2["token"], AMBER, True),
        ],
        [
            ("PASS  ", GREEN, True),
            ("Nightly quiet dreaming  ", TEXT_BRIGHT, False),
            (
                f"notes={dream['notes_consolidated']} deduped={dream['duplicates_removed']} "
                f"facts={dream['facts_kept']} expired={dream['goals_expired']}",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("PASS  ", GREEN, True),
            ("2-hop procedural graph  ", TEXT_BRIGHT, False),
            (
                f"{len(data['guidance_lines'])} lines injected (NOW + HOP+1 + HOP+2 + pitfall)",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("PASS  ", GREEN, True),
            ("TF-IDF fan-out ranker   ", TEXT_BRIGHT, False),
            (
                f"clauses={fanout['clauses']} fanout={fanout['requires_fanout']} "
                f"connectors={fanout['connectors']}",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("DENY  ", ROSE, True),
            ("T1 policy isolation     ", TEXT_BRIGHT, False),
            (
                "T4 proposal isolated; TierViolationError blocks live T1 writes",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("DENY  ", ROSE, True),
            ("SKILL.md <500-line lint ", TEXT_BRIGHT, False),
            (
                f"bloated-runbook ({lint['bloated_lines']} lines): "
                f"ok={lint['ok']} errors={lint['errors']}",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("BLOCK ", ROSE, True),
            ("Model-swap ablation     ", TEXT_BRIGHT, False),
            (
                f"model-v2 drop caught: revert={abl['revert']} ({abl['revert_delta']:+.2f})",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("PASS  ", GREEN, True),
            ("SQLite FTS5 trace index ", TEXT_BRIGHT, False),
            (
                f"query='permission' fts_hits={tr['fts_hits']} "
                f"clusters={tr['mined_clusters']} excluded_eval={tr['excluded_eval_spans']}",
                TEXT_PRIMARY,
                False,
            ),
        ],
        [
            ("DENY  ", ROSE, True),
            ("Thread-404 audit fail   ", TEXT_BRIGHT, False),
            (f"verdict={tr['verdict']} tags=[{tags_csv}]", TEXT_PRIMARY, False),
        ],
    ]

    gy = 274
    for row in guards[:reveal_guards]:
        _draw_spans(draw, 56, gy, row, reg, bold)
        gy += 22

    return img


def _render_scene_3_frames(
    data: dict[str, Any],
    fonts: FontSet,
) -> tuple[list[tuple[Image.Image, int]], Image.Image]:
    reg, bold, small, small_bold = fonts
    cmd = "proactive-agent-loop demo"
    frames: list[tuple[Image.Image, int]] = []

    typed = _typing_slices(cmd, 6)
    for idx, partial in enumerate(typed):
        img = Image.new("RGB", (WIDTH, HEIGHT), BG_OUTER)
        prog = 0.64 + 0.08 * ((idx + 1) / len(typed))
        draw = _draw_chrome(
            img,
            step_label="STEP 3/3  GOVERNANCE PROOF",
            progress=prog,
            small=small,
            small_bold=small_bold,
        )
        _draw_command_line(draw, 66, partial, reg, bold, cursor=True)
        frames.append((img, 85))

    for count, duration, prog in (
        (0, 240, 0.76),
        (3, 220, 0.82),
        (6, 220, 0.88),
        (8, 220, 0.94),
        (10, 4200, 1.00),
    ):
        frame = _render_scene_3_frame(data, fonts, reveal_guards=count, progress=prog)
        frames.append((frame, duration))

    poster = frames[-1][0].copy()
    return frames, poster


def render_assets(out_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate assets/demo.gif and assets/demo-poster.png and return their paths."""
    target_dir = out_dir or (REPO_ROOT / "assets")
    target_dir.mkdir(parents=True, exist_ok=True)
    gif_path = target_dir / "demo.gif"
    poster_path = target_dir / "demo-poster.png"

    fonts = _load_fonts()
    data = _capture_real_outputs()

    frames: list[tuple[Image.Image, int]] = []
    frames.extend(_render_scene_1_frames(data, fonts))
    frames.extend(_render_scene_2_frames(data, fonts))
    s3_frames, poster = _render_scene_3_frames(data, fonts)
    frames.extend(s3_frames)

    poster.save(poster_path, format="PNG", optimize=True)

    palette_sample = Image.new("RGB", (WIDTH, HEIGHT * 3), BG_OUTER)
    palette_sample.paste(frames[len(frames) // 4][0], (0, 0))
    palette_sample.paste(frames[len(frames) // 2][0], (0, HEIGHT))
    palette_sample.paste(poster, (0, HEIGHT * 2))
    shared_palette = palette_sample.quantize(colors=96, method=Image.Quantize.MEDIANCUT)

    p_frames = [
        img.quantize(palette=shared_palette, dither=Image.Dither.NONE) for img, _ in frames
    ]
    durations = [dur for _, dur in frames]

    p_frames[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=p_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )

    if gif_path.stat().st_size > 290_000:
        tmp_gif = target_dir / ".demo-opt.gif"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(gif_path),
                "-vf",
                "split[s0][s1];[s0]palettegen=max_colors=64:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=none:diff_mode=rectangle",
                str(tmp_gif),
            ],
            check=True,
        )
        tmp_gif.replace(gif_path)

    return gif_path, poster_path


def main() -> int:
    gif_path, poster_path = render_assets()
    with Image.open(gif_path) as im:
        w, h = im.size
        n_frames = getattr(im, "n_frames", 1)
    print(
        f"Rendered {gif_path} ({w}x{h}, {n_frames} frames, {gif_path.stat().st_size / 1024:.1f} KB)"
    )
    print(f"Rendered {poster_path} ({poster_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
