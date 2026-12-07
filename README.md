# proactive-agent-loop

**Proactive agents burn operator trust when scheduled jobs spam duplicate alerts, dump bloated runbooks into context, or silently rewrite their own prompts after an error.**
`proactive-agent-loop` replaces those loops with a SQLite-backed runtime enforcing direct-message privacy, `[quiet]` attention budgets, nightly quiet dreaming, 2-hop procedural graphs, tier-isolated `T4` learning proposals, static `SKILL.md` linting with model-swap ablation tracking, zero-LLM TF-IDF connector pre-ranking, and SQLite FTS5 trajectory auditing using only the Python 3.11+ standard library.

[![CI](https://github.com/MarkLernReBar/proactive-agent-loop/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/proactive-agent-loop/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Tests: 54 passed](https://img.shields.io/badge/tests-54%20passed-brightgreen.svg)
![Dependencies: stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![proactive-agent-loop terminal walkthrough](assets/demo.gif)

## Why standard approaches break

Scheduled agent loops fail in production when background jobs notify without rate limits, inject entire prose playbooks on every turn, or mutate live instructions from unreviewed runtime errors.

| Failure mode | What naive setups do | What proactive-agent-loop guarantees mechanically |
| --- | --- | --- |
| Alert fatigue and private memory leaks | Re-send identical status pings every hour, message during night hours, and mix personal goals into shared channels. | `ProactiveMemoryStore` rejects non-DM access with `AccessDeniedError` and rejects credential patterns with `SecretRejectedError`. `HeartbeatEvaluator` enforces `AttentionBudget` daily caps, per-goal cooldowns, quiet hours, and SHA-256 `last_digest` deduplication, emitting `[quiet]` whenever nothing new warrants attention. |
| Context rot from growing memory and prose runbooks | Append raw notes forever and inject full multi-page runbooks into every prompt. | `dream_consolidate` deduplicates buffered notes, expires stale goals, and caps topic summaries without messaging the user. `ProceduralGraph.render_two_hop_guidance` injects only the active 2-hop neighborhood (`NOW`, `HOP+1`, `HOP+2`) with typed conditions and pitfall warnings. |
| Self-modifying live prompts | Let failure handlers edit active system prompts or skill files directly during execution. | `LearningLoopStore` writes evidence-backed Markdown proposals with `tier: T4` and `review_state: proposed` into an isolated directory, refuses overlap with protected `T1` paths via `TierViolationError`, and exposes no live-mutation method. `DreamLedger.can_promote` requires both `>= 3` passing eval baselines and an explicit human approver. |
| Bloated or obsolete skills after base-model upgrades | Ship 800-line `SKILL.md` files with broken links and keep legacy prompt patches after a stronger model makes them harmful. | `lint_skill_file` enforces strict YAML frontmatter, `< 500` lines per `SKILL.md`, POSIX readability bits, registered `metadata.include_tools`, and 1-level local links. `AblationLedger` classifies every skill after a model swap into `keep`, `prune`, or `revert`. |
| Expensive LLM trace sandboxes and eval contamination | Spin up an LLM judge over raw transcripts for every failed turn and mine held-out evaluation runs into training loops. | `TraceAuditStore` indexes spans in SQLite FTS5 for millisecond queries. `audit_thread` detects loop repetition, dead-end tools, declined-edit leaks, missing-grant zero claims, and ungrounded counts deterministically while `mine_failure_clusters` excludes held-out eval journeys. |

## Verify in 30 seconds

Install the package with dev tools, run all 54 tests, and execute the offline end-to-end lifecycle demo with zero API keys:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest -q
PYTHONPATH=src python3 examples/demo.py
```

Or install directly from GitHub and run the CLI:

```sh
pip install "git+https://github.com/MarkLernReBar/proactive-agent-loop.git"
proactive-agent-loop demo
```

Measured output from running `PYTHONPATH=src python3 examples/demo.py`:

```text
PROACTIVE AGENT LOOP OFFLINE DEMO (12.3 ms, SQLite-backed, 0 API keys)
------------------------------------------------------------------------------
1. Heartbeat pass 1 (schema-v42-rollout): notified=1, quiet=0, reason=delivered
   Heartbeat pass 2 (same digest): notified=0, quiet=1, token=[quiet], reason=duplicate_digest
   Heartbeat pass 3 (23:30 quiet): notified=0, quiet=1, token=[quiet], reason=quiet_hours
2. Nightly dreaming: token=[quiet], notes_consolidated=3, duplicates_removed=1, facts_kept=2, goals_expired=['legacy-cleanup']
3. 2-hop procedural guidance (8 lines injected):
   [Procedural Graph: Rule Change Preview -> Confirm -> Write | Current step: load_baseline]
   - (NOW) load_baseline: Read standing rules and baseline metrics before proposing edits.
       -> preview_change [if edit requested]: Run a dry-run preview with typed conditions and record the preview token. | Pitfall: Never jump straight to apply_change without a preview token.
   - (HOP+1) preview_change: Inspect affected records, count deltas, and validation warnings.
4. Multi-clause TF-IDF fan-out: clauses=2, requires_fanout=True, connectors=['logs', 'email']
5. T4 learning proposal written: 2026-06-15-anomaly-thread-404-missing-grant-as-zero-e56b230c1a1ddeb6.md (T1 live_policy untouched)
6. Skill linter: checked=1, ok=False, errors=['too_long']
   Model-swap ablation (model-v2): keep=['change-preview-guard'], prune=[], revert=['bloated-runbook']
7. SQLite FTS5 trace audit: fts_hits=4, verdict=fail, tags=['dead_end_tool', 'loop_repetition', 'missing_grant_as_zero'], mined_clusters=1, excluded_eval_spans=1
```

## Architecture and core mechanics

Each module solves one operational boundary in pure Python 3.11+ and SQLite so you can embed individual pieces or run the full loop locally.

```mermaid
flowchart TD
    DM["DM ChannelContext + Goal Store (memory.py)"]
    HB["Read-Only HeartbeatEvaluator (heartbeat.py)"]
    QUIET["Quiet Token Suppression and AttentionBudget"]
    DREAM["Nightly Quiet Dreaming (dream_consolidate)"]
    PRERANK["Zero-LLM TF-IDF Pre-Ranker (prerank.py)"]
    GRAPH["2-Hop ProceduralGraph + Tool Recipes (procedural_graph.py)"]
    AUDIT["SQLite FTS5 TraceAuditStore (trace_audit.py)"]
    LEARN["T4 Proposal Store (learning_loop.py)"]
    LINT["Static SKILL.md Linter + AblationLedger (skill_linter.py)"]

    DM --> HB
    HB -->|unchanged, cooldown, quiet hour, or cap hit| QUIET
    HB -->|new digest within budget| DM
    DM --> DREAM
    PRERANK --> GRAPH
    GRAPH --> AUDIT
    AUDIT --> LEARN
    LEARN -. "human review + 3-baseline eval gate" .-> LINT
```

### Package layout

The `src/proactive_agent_loop/` package splits responsibilities across eight modules:

| Module | Responsibility | Key symbols |
| --- | --- | --- |
| `memory.py` | Per-user DM-only `Goal` store, secret rejection, `AttentionBudget`, and nightly quiet dreaming in SQLite | `ProactiveMemoryStore`, `ChannelContext`, `Goal`, `AttentionBudget`, `DreamReport`, `QUIET_TOKEN` |
| `heartbeat.py` | Read-only scheduled goal evaluator with digest deduplication, cooldowns, quiet hours, and `ProactiveScheduler` | `HeartbeatEvaluator`, `ProbeResult`, `NotificationPayload`, `HeartbeatPassReport`, `ProactiveScheduler` |
| `procedural_graph.py` | Compact directed action graphs serving 2-hop soft guidance plus SQLite-backed per-tenant tool-outcome recipes | `ProceduralGraph`, `GraphNode`, `GraphEdge`, `ToolOutcomeMemory`, `ToolOutcomeRecipe`, `OperatorPostFilter` |
| `learning_loop.py` | Evidence-backed `T4` Markdown proposals isolated from `T1` policy directories, rejected-diff memory, and promotion gating | `LearningLoopStore`, `ProcedureCandidate`, `TierViolationError`, `DreamLedger`, `resolve_custom_instructions` |
| `skill_linter.py` | Pure-stdlib YAML frontmatter and `< 500`-line `SKILL.md` linter plus post-model-swap JSONL ablation ledger | `lint_skill_file`, `lint_skills_dir`, `SkillLintReport`, `AblationEntry`, `AblationLedger` |
| `prerank.py` | Zero-LLM weighted TF-IDF connector pre-ranker, empirical F1 cosine calibration, and multi-clause fan-out planner | `ConnectorPreRanker`, `ConnectorSpec`, `calibrate_cosine_cutoff`, `plan_multi_clause_fanout` |
| `trace_audit.py` | SQLite FTS5 span ledger, eval-isolated failure cluster miner, and deterministic loop, dead-end, and ungrounded-leap checks | `TraceAuditStore`, `AuditSpan`, `audit_thread`, `detect_loop_repetitions`, `detect_dead_end_tools`, `mine_failure_clusters` |
| `cli.py` | Command-line entrypoint exposing `heartbeat`, `dream`, `guide`, `lint-skills`, `audit-traces`, and `demo` | `main`, `build_parser`, `run_demo` |

### Python API example

Register a DM goal, run two read-only heartbeats, consolidate buffered notes quietly, and query 2-hop procedural guidance:

```python
from datetime import datetime, timedelta, timezone
from proactive_agent_loop import (
	AttentionBudget,
	ChannelContext,
	HeartbeatEvaluator,
	ProactiveMemoryStore,
	ProbeResult,
	render_two_hop_guidance,
)

dm = ChannelContext(actor_user_id="user_ops_01", channel_id="dm_01", is_direct_message=True)
t0 = datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc)

with ProactiveMemoryStore("runtime.sqlite") as store:
	store.upsert_goal(
		dm,
		title="Confirm schema migration",
		finish_line="All replicas report schema v42 with zero errors",
		slug="schema-v42",
		now=t0,
	)
	store.buffer_note(dm, topic="deploy", note="Drain worker queue before DDL", now=t0)
	store.buffer_note(dm, topic="deploy", note="Drain worker queue before DDL", now=t0)

	evaluator = HeartbeatEvaluator(
		store,
		probe=lambda _goal: ProbeResult(signals=("Replicas upgraded to v42",)),
		budget=AttentionBudget(max_nudges_per_day=3, cooldown_hours=4.0, quiet_hours_start=22, quiet_hours_end=7),
	)
	first = evaluator.evaluate_pass(now=t0)
	second = evaluator.evaluate_pass(now=t0 + timedelta(hours=1))
	dream = store.dream_consolidate(dm.actor_user_id, now=t0 + timedelta(hours=12))

print(first.notified, second.decisions[0].token, dream.token, dream.duplicates_removed)
print(render_two_hop_guidance("change_preview_confirm_write", "load_baseline"))
```

### CLI reference

Every subcommand runs locally against SQLite or local directories without network access:

| Command | Purpose |
| --- | --- |
| `proactive-agent-loop demo` | Run the full offline lifecycle walkthrough and print measured timings |
| `proactive-agent-loop heartbeat --db state.sqlite --dry-run` | Preview due goal evaluations under attention-budget and quiet-hour rules |
| `proactive-agent-loop dream --db state.sqlite --stale-days 30` | Deduplicate buffered DM notes and expire stale goals quietly |
| `proactive-agent-loop guide --graph change_preview_confirm_write --node load_baseline` | Print the 2-hop neighborhood and edge pitfalls for a workflow node |
| `proactive-agent-loop lint-skills ./skills --known-tools query_metrics,read_logs` | Lint every `*/SKILL.md` file and exit `1` if any error is found |
| `proactive-agent-loop audit-traces --db traces.sqlite --query permission --errors-only` | Run SQLite FTS5 search and cluster non-eval operational failures |

## License

MIT License. See [LICENSE](LICENSE).

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 3. Governed memory, proactive loops, and operator workspaces** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| **proactive-agent-loop** (this repo) | Self-hosted proactive agent runtime with quiet attention budgets, nightly dreaming, 2-hop procedural graphs, and skill ablation linting |
| [living-rulebook](https://github.com/MarkLernReBar/living-rulebook) | Human-in-the-loop rule calibration from spreadsheet and English edits to frozen scenario forks, AST logic docs, and SHA-256 bundles |
| [binah](https://github.com/MarkLernReBar/binah) | Full-stack RLS organizational memory engine with pairwise Trainer and nightly consolidation |
| [langgraph-tenant-memory](https://github.com/MarkLernReBar/langgraph-tenant-memory) | PgBouncer-safe SET LOCAL LangGraph pools and grant-monotonic 4-window memory mounts |
| [scoped-agent-kg](https://github.com/MarkLernReBar/scoped-agent-kg) | Transactional Neo4j agent KG with NodeIndexSeek tenant lenses and canonical edge dedup |
| [decisions-harness](https://github.com/MarkLernReBar/decisions-harness) | 19-ADR operator agent workspace with live source-backed artifacts and step rewind |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->
