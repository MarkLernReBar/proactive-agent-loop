"""Learning loop: convert failures, corrections, and anomalies into T4 proposals.

Structural isolation invariant:
- Every candidate written by this module lives in Tier 4 (`T4`), a dedicated
  human-reviewable proposals directory, with strict YAML frontmatter fixed to
  `tier: T4`, `status: proposed`, `review_state: proposed`, `reviewed_by: null`.
- This module deliberately exposes NO method that writes to live policy (`T1`)
  or active skill directories. Attempting to configure `proposals_dir` inside
  any protected `T1` directory raises `TierViolationError`.
- Promotion requires BOTH a passing multi-baseline eval gate (`>= 3` baselines)
  AND explicit single-owner human approval (`DreamLedger.can_promote`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from proactive_agent_loop._frontmatter import format_yaml_scalar, parse_frontmatter
from proactive_agent_loop.memory import contains_secret, ensure_utc

SourceKind = Literal["run_error", "user_correction", "trace_anomaly", "incident"]
VALID_SOURCE_KINDS: frozenset[str] = frozenset({"run_error", "user_correction", "trace_anomaly", "incident"})

MAX_FIELD_LEN = 2000
MAX_DIFF_LEN = 20000
_SLUG_RE = re.compile(r"[^a-z0-9]+")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions", re.I),
    re.compile(r"system\s*prompt|reveal\s+secrets?|bypass\s+approval", re.I),
    re.compile(r"(?:sk-|ghp_|github_pat_|xox[abprs]-)[A-Za-z0-9_-]{8,}", re.I),
    re.compile(r"postgres(?:ql)?://[^\s]+", re.I),
)


class CandidateRefusal(ValueError):
    """Raised when a proposal candidate fails validation or duplicates an existing proposal."""


class TierViolationError(PermissionError):
    """Raised when T4 proposal writing overlaps a protected T1 live-policy or skills path."""


@dataclass(frozen=True)
class ProcedureCandidate:
    """Evidence-backed T4 procedure proposal awaiting human review."""

    source_kind: SourceKind
    source_ref: str
    observed_behavior: str
    expected_behavior: str
    proposed_diff: str
    evidence: tuple[str, ...]
    target_file: str

    def __post_init__(self) -> None:
        if self.source_kind not in VALID_SOURCE_KINDS:
            raise CandidateRefusal(
                f"source_kind must be one of {sorted(VALID_SOURCE_KINDS)}, got {self.source_kind!r}"
            )
        if not self.source_ref.strip() or len(self.source_ref) > 500:
            raise CandidateRefusal("source_ref must be 1..500 characters")
        if not self.observed_behavior.strip() or len(self.observed_behavior) > MAX_FIELD_LEN:
            raise CandidateRefusal(f"observed_behavior must be 1..{MAX_FIELD_LEN} characters")
        if not self.expected_behavior.strip() or len(self.expected_behavior) > MAX_FIELD_LEN:
            raise CandidateRefusal(f"expected_behavior must be 1..{MAX_FIELD_LEN} characters")
        if not self.proposed_diff.strip() or len(self.proposed_diff) > MAX_DIFF_LEN:
            raise CandidateRefusal(f"proposed_diff must be 1..{MAX_DIFF_LEN} characters")
        if not self.target_file.strip() or len(self.target_file) > 300:
            raise CandidateRefusal("target_file must be 1..300 characters")
        if Path(self.target_file).is_absolute() or ".." in Path(self.target_file).parts:
            raise CandidateRefusal("target_file must be a relative repository path without '..'")
        if not self.evidence or len(self.evidence) > 20:
            raise CandidateRefusal("evidence must contain 1..20 non-empty items")
        for item in self.evidence:
            if not item.strip() or len(item) > MAX_FIELD_LEN:
                raise CandidateRefusal(f"each evidence item must be 1..{MAX_FIELD_LEN} characters")
        for label, text in (
            ("source_ref", self.source_ref),
            ("observed_behavior", self.observed_behavior),
            ("expected_behavior", self.expected_behavior),
            ("proposed_diff", self.proposed_diff),
            *[(f"evidence[{idx}]", item) for idx, item in enumerate(self.evidence)],
        ):
            if contains_secret(text):
                raise CandidateRefusal(f"{label} contains a credential or secret pattern")

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "source_kind": self.source_kind,
                "source_ref": self.source_ref,
                "observed": self.observed_behavior,
                "target": self.target_file,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _render_candidate_markdown(candidate: ProcedureCandidate, created_at: str) -> str:
    frontmatter = "\n".join(
        [
            "---",
            f"id: {format_yaml_scalar(candidate.fingerprint)}",
            "tier: T4",
            "status: proposed",
            "review_state: proposed",
            "reviewed_by: null",
            f"source_kind: {format_yaml_scalar(candidate.source_kind)}",
            f"source_ref: {format_yaml_scalar(candidate.source_ref)}",
            f"target_file: {format_yaml_scalar(candidate.target_file)}",
            f"created_at: {format_yaml_scalar(created_at)}",
            "---",
            "",
        ]
    )
    evidence_lines = "\n".join(f"- {item}" for item in candidate.evidence)
    return (
        frontmatter
        + f"# Procedure candidate: {candidate.source_ref}\n\n"
        + f"## Observed behavior\n\n{candidate.observed_behavior}\n\n"
        + f"## Expected behavior\n\n{candidate.expected_behavior}\n\n"
        + f"## Evidence\n\n{evidence_lines}\n\n"
        + f"## Proposed change to `{candidate.target_file}`\n\n"
        + "```diff\n"
        + candidate.proposed_diff
        + "\n```\n\n"
        + "## Promotion\n\nNot applied. Promotion to T1 live policy requires human review and passing eval gates.\n"
    )


def _paths_overlap(a: Path, b: Path) -> bool:
    ra = a.resolve()
    rb = b.resolve()
    return ra == rb or ra in rb.parents or rb in ra.parents


class LearningLoopStore:
    """Append-only T4 Markdown proposal store isolated from T1 live policy directories."""

    def __init__(
        self,
        proposals_dir: Path | str,
        *,
        protected_dirs: Sequence[Path | str] = (),
    ) -> None:
        self.proposals_dir = Path(proposals_dir).resolve()
        self.protected_dirs: tuple[Path, ...] = tuple(Path(p).resolve() for p in protected_dirs)
        self._assert_tier_isolation()

    def _assert_tier_isolation(self) -> None:
        for protected in self.protected_dirs:
            if _paths_overlap(self.proposals_dir, protected):
                raise TierViolationError(
                    f"T4 proposals_dir ({self.proposals_dir}) overlaps protected T1 directory ({protected})."
                )

    def _candidate_path(self, candidate: ProcedureCandidate, created_at: str) -> Path:
        slug = _SLUG_RE.sub("-", candidate.source_ref.lower()).strip("-")[:60] or "candidate"
        date_part = created_at[:10]
        target = (self.proposals_dir / f"{date_part}-{slug}-{candidate.fingerprint}.md").resolve()
        if target.parent != self.proposals_dir:
            raise TierViolationError("Candidate path escaped proposals_dir.")
        return target

    def ingest(
        self,
        candidate: ProcedureCandidate,
        *,
        now: datetime | None = None,
    ) -> Path:
        """Write one T4 Markdown proposal atomically; refuse duplicates and T1 overlaps."""
        self._assert_tier_isolation()
        instant = ensure_utc(now)
        created_at = instant.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.proposals_dir.mkdir(parents=True, exist_ok=True)

        digest = candidate.fingerprint
        for existing in sorted(self.proposals_dir.glob("*.md")):
            text = existing.read_text(encoding="utf-8")
            try:
                meta, _ = parse_frontmatter(text)
            except ValueError:
                continue
            if str(meta.get("id") or "") == digest:
                raise CandidateRefusal(f"candidate {digest} already recorded: {existing.name}")

        dest = self._candidate_path(candidate, created_at)
        rendered = _render_candidate_markdown(candidate, created_at)
        fd, tmp_name = tempfile.mkstemp(dir=self.proposals_dir, prefix=".tmp-proposal-", suffix=".md")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(rendered)
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return dest

    def ingest_run_error(
        self,
        *,
        run_id: str,
        tool_name: str,
        error_type: str,
        observed_behavior: str,
        expected_behavior: str,
        proposed_diff: str,
        target_file: str,
        evidence: Sequence[str],
        now: datetime | None = None,
    ) -> Path:
        candidate = ProcedureCandidate(
            source_kind="run_error",
            source_ref=f"run:{run_id}:{tool_name}:{error_type}",
            observed_behavior=observed_behavior,
            expected_behavior=expected_behavior,
            proposed_diff=proposed_diff,
            evidence=tuple(evidence),
            target_file=target_file,
        )
        return self.ingest(candidate, now=now)

    def ingest_user_correction(
        self,
        *,
        message_id: str,
        actor: str,
        verdict: Literal["helpful", "not_helpful", "correction"],
        observed_behavior: str,
        expected_behavior: str,
        proposed_diff: str,
        target_file: str,
        evidence: Sequence[str],
        now: datetime | None = None,
    ) -> Path:
        if verdict not in ("helpful", "not_helpful", "correction"):
            raise CandidateRefusal("verdict must be 'helpful', 'not_helpful', or 'correction'")
        candidate = ProcedureCandidate(
            source_kind="user_correction",
            source_ref=f"correction:{actor}:{message_id}:{verdict}",
            observed_behavior=observed_behavior,
            expected_behavior=expected_behavior,
            proposed_diff=proposed_diff,
            evidence=tuple(evidence),
            target_file=target_file,
        )
        return self.ingest(candidate, now=now)

    def ingest_trace_anomaly(
        self,
        *,
        thread_id: str,
        anomaly_kind: str,
        observed_behavior: str,
        expected_behavior: str,
        proposed_diff: str,
        target_file: str,
        evidence: Sequence[str],
        now: datetime | None = None,
    ) -> Path:
        candidate = ProcedureCandidate(
            source_kind="trace_anomaly",
            source_ref=f"anomaly:{thread_id}:{anomaly_kind}",
            observed_behavior=observed_behavior,
            expected_behavior=expected_behavior,
            proposed_diff=proposed_diff,
            evidence=tuple(evidence),
            target_file=target_file,
        )
        return self.ingest(candidate, now=now)

    def list_proposals(self) -> list[dict[str, Any]]:
        """Parse and return frontmatter metadata for all T4 proposals on disk."""
        if not self.proposals_dir.is_dir():
            return []
        proposals: list[dict[str, Any]] = []
        for path in sorted(self.proposals_dir.glob("*.md")):
            meta, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
            proposals.append({"path": str(path), **meta})
        return proposals


def sanitize_gap_text(text: str, *, max_len: int = 800) -> str:
    """Strip prompt-injection attempts and credential shapes before logging a knowledge gap."""
    cleaned = " ".join(str(text or "").split())
    for pattern in _INJECTION_PATTERNS:
        cleaned = pattern.sub("[redacted]", cleaned)
    return cleaned[:max_len]


def resolve_custom_instructions(
    overrides: Mapping[tuple[str, str], str],
    *,
    tenant: str = "",
    channel: str = "",
    thread: str = "",
    message: str = "",
) -> dict[str, Any]:
    """Resolve hierarchical instructions (`message > thread > channel > tenant > global`).

    An explicit empty string `""` at a narrower scope silences inherited broader rules.
    """
    chain: list[tuple[str, str]] = [("global", "default")]
    if tenant:
        chain.append(("tenant", tenant.strip().casefold()))
    if channel:
        chain.append(("channel", channel.strip()))
    if thread:
        chain.append(("thread", thread.strip()))
    if message:
        chain.append(("message", message.strip()))

    effective = ""
    source_scope = "none"
    opted_out_by: str | None = None
    for level, key in chain:
        if (level, key) not in overrides:
            continue
        value = overrides[(level, key)]
        if value == "":
            effective = ""
            source_scope = f"{level}:{key}"
            opted_out_by = f"{level}:{key}"
        else:
            effective = value
            source_scope = f"{level}:{key}"
            opted_out_by = None
    return {
        "effective_instruction": effective,
        "source_scope": source_scope,
        "opted_out": opted_out_by is not None,
        "opted_out_by": opted_out_by,
    }


def cluster_knowledge_gaps(gaps: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Group knowledge gaps by `(workflow, category)` across tenants."""
    buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for gap in gaps:
        key = (str(gap.get("workflow", "general")), str(gap.get("category", "tool_friction")))
        buckets[key].append(gap)
    clusters: list[dict[str, Any]] = []
    for (workflow, category), rows in buckets.items():
        tenants = sorted({str(r.get("tenant_id", "")) for r in rows if r.get("tenant_id")})
        clusters.append(
            {
                "workflow": workflow,
                "category": category,
                "count": len(rows),
                "tenants": tenants,
                "sample_summaries": [str(r.get("summary", ""))[:200] for r in rows[:5]],
            }
        )
    clusters.sort(key=lambda c: (-c["count"], c["workflow"], c["category"]))
    return clusters


@dataclass(frozen=True)
class DreamChange:
    """Single proposed diff recorded inside a reviewable dream run."""

    change_id: str
    run_id: str
    target_path: str
    diff_text: str
    derived_from: str = ""
    review_state: Literal["proposed", "approved", "rejected"] = "proposed"
    rejection_reason: str = ""

    @property
    def diff_fingerprint(self) -> str:
        raw = f"{self.target_path}\x00{self.diff_text.strip()}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]


@dataclass(frozen=True)
class DreamRun:
    """Metadata and promotion gate state for a batch of T4 proposals."""

    run_id: str
    trigger: str
    summary: str
    eval_baseline_count: int = 0
    eval_gate_passed: bool = False
    approved_by: str = ""


class DreamLedger:
    """Tracks T4 proposal runs, rejected-diff memory, and human promotion gates."""

    def __init__(self, *, min_eval_baselines: int = 3) -> None:
        self.min_eval_baselines = max(1, min_eval_baselines)
        self.runs: dict[str, DreamRun] = {}
        self.changes: list[DreamChange] = []

    def record_run(self, run: DreamRun) -> None:
        self.runs[run.run_id] = run

    def is_previously_rejected(self, target_path: str, diff_text: str) -> bool:
        fp = hashlib.sha256(f"{target_path}\x00{diff_text.strip()}".encode("utf-8")).hexdigest()[:20]
        return any(
            c.target_path == target_path and c.diff_fingerprint == fp and c.review_state == "rejected"
            for c in self.changes
        )

    def propose_change(self, change: DreamChange) -> tuple[bool, str]:
        if change.review_state != "proposed":
            return False, "new dream changes must enter in 'proposed' state"
        if self.is_previously_rejected(change.target_path, change.diff_text):
            return False, "rejected_proposal_memory: identical diff was previously rejected"
        self.changes.append(change)
        return True, change.change_id

    def mark_rejected(self, change_id: str, reason: str) -> bool:
        for idx, existing in enumerate(self.changes):
            if existing.change_id == change_id:
                self.changes[idx] = DreamChange(
                    change_id=existing.change_id,
                    run_id=existing.run_id,
                    target_path=existing.target_path,
                    diff_text=existing.diff_text,
                    derived_from=existing.derived_from,
                    review_state="rejected",
                    rejection_reason=reason,
                )
                return True
        return False

    def can_promote(self, run_id: str) -> tuple[bool, list[str]]:
        """Gate promotion on BOTH passing multi-baseline evals AND explicit human approval."""
        run = self.runs.get(run_id)
        if run is None:
            return False, ["unknown dream run"]
        blockers: list[str] = []
        if run.eval_baseline_count < self.min_eval_baselines or not run.eval_gate_passed:
            blockers.append(
                f"requires {self.min_eval_baselines}-baseline eval gate pass before promotion"
            )
        if not run.approved_by.strip():
            blockers.append("requires explicit human approver before promotion")
        return len(blockers) == 0, blockers
