"""Static SKILL.md linter and post-model-swap ablation ledger.

Validates agent skill directories statically before deployment:
- Strict YAML frontmatter (`name` matches folder, non-empty `description`)
- Context-rot ceiling (`< 500` lines per `SKILL.md`)
- POSIX file/directory readability checks for non-root containers
- Local Markdown references stay within the skill folder, exist on disk, and
  nest at most 1 subdirectory deep
- Every tool declared in `metadata.include_tools` exists in `known_tools`

Also maintains a JSONL post-model-swap ablation ledger tracking whether each
skill still produces positive evaluation delta after upgrading the base model.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from proactive_agent_loop._frontmatter import FrontmatterError, parse_frontmatter

MAX_SKILL_LINES = 500
MAX_DESCRIPTION_WORDS = 260
_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)\)")
_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

AblationVerdict = Literal["keep_positive_delta", "prune_no_benefit", "revert_regression"]


@dataclass(frozen=True)
class SkillLintFinding:
    """Single error or warning produced while linting a `SKILL.md` file."""

    skill: str
    severity: Literal["error", "warning"]
    code: str
    message: str


@dataclass(frozen=True)
class SkillLintReport:
    """Aggregate lint report across one or more skills."""

    skills_checked: int
    findings: tuple[SkillLintFinding, ...] = ()

    @property
    def errors(self) -> tuple[SkillLintFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "error")

    @property
    def warnings(self) -> tuple[SkillLintFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass(frozen=True)
class AblationEntry:
    """Structured measurement of a skill's value after upgrading the base model."""

    skill_name: str
    baseline_model: str
    candidate_model: str
    score_with_skill: float
    score_without_skill: float
    failure_mode: str
    verdict: AblationVerdict
    recorded_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def delta_score(self) -> float:
        return round(self.score_with_skill - self.score_without_skill, 6)

    @classmethod
    def from_measurement(
        cls,
        *,
        skill_name: str,
        baseline_model: str,
        candidate_model: str,
        score_with_skill: float,
        score_without_skill: float,
        failure_mode: str,
        min_positive_delta: float = 0.01,
        recorded_at: str | None = None,
    ) -> AblationEntry:
        """Classify a skill automatically from paired with/without-skill eval scores."""
        delta = round(score_with_skill - score_without_skill, 6)
        if delta < 0.0:
            verdict: AblationVerdict = "revert_regression"
        elif delta >= min_positive_delta:
            verdict = "keep_positive_delta"
        else:
            verdict = "prune_no_benefit"
        stamp = recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        return cls(
            skill_name=skill_name,
            baseline_model=baseline_model,
            candidate_model=candidate_model,
            score_with_skill=score_with_skill,
            score_without_skill=score_without_skill,
            failure_mode=failure_mode,
            verdict=verdict,
            recorded_at=stamp,
        )


@dataclass(frozen=True)
class AblationSummary:
    """Post-model-swap action list derived from the ablation ledger."""

    candidate_model: str
    keep: tuple[str, ...]
    prune: tuple[str, ...]
    revert: tuple[str, ...]


def _extract_include_tools(meta: dict[str, object]) -> list[str]:
    nested = meta.get("metadata")
    if not isinstance(nested, dict):
        return []
    raw = nested.get("include_tools")
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, str):
        return [tok for tok in raw.split() if tok]
    return []


def lint_skill_file(
    path: Path | str,
    *,
    known_tools: Iterable[str] | None = None,
    check_permissions: bool = True,
    max_lines: int = MAX_SKILL_LINES,
    max_description_words: int = MAX_DESCRIPTION_WORDS,
) -> list[SkillLintFinding]:
    """Lint a single `SKILL.md` file and return structured errors and warnings."""
    skill_path = Path(path)
    skill_dir = skill_path.parent
    skill_name = skill_dir.name
    findings: list[SkillLintFinding] = []
    known = set(known_tools) if known_tools is not None else None

    if not skill_path.is_file():
        return [SkillLintFinding(skill_name, "error", "missing_file", f"{skill_path} does not exist")]

    if check_permissions and os.name != "nt":
        file_mode = skill_path.stat().st_mode
        dir_mode = skill_dir.stat().st_mode
        if not (file_mode & 0o004):
            findings.append(
                SkillLintFinding(skill_name, "error", "unreadable_mode", f"{skill_path.name} is not world-readable")
            )
        if not (dir_mode & 0o001):
            findings.append(
                SkillLintFinding(skill_name, "error", "untraversable_dir", f"{skill_dir.name}/ is not traversable")
            )

    text = skill_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if len(lines) >= max_lines:
        findings.append(
            SkillLintFinding(
                skill_name,
                "error",
                "too_long",
                f"{skill_name}/SKILL.md has {len(lines)} lines (context-rot limit is < {max_lines})",
            )
        )

    try:
        meta, body = parse_frontmatter(text)
    except FrontmatterError as exc:
        findings.append(
            SkillLintFinding(
                skill_name,
                "error",
                "invalid_frontmatter",
                f"{skill_name}/SKILL.md frontmatter invalid: {exc}",
            )
        )
        return findings

    declared_name = str(meta.get("name") or "").strip()
    if not declared_name or not _SKILL_NAME_RE.fullmatch(declared_name):
        findings.append(
            SkillLintFinding(
                skill_name,
                "error",
                "invalid_name",
                f'frontmatter name "{declared_name}" must be lowercase kebab/snake case',
            )
        )
    elif declared_name != skill_name:
        findings.append(
            SkillLintFinding(
                skill_name,
                "error",
                "name_mismatch",
                f'frontmatter name "{declared_name}" does not match directory "{skill_name}"',
            )
        )

    desc = str(meta.get("description") or "").strip()
    if not desc:
        findings.append(
            SkillLintFinding(skill_name, "error", "empty_description", "frontmatter description is empty")
        )
    else:
        word_count = len(desc.split())
        if word_count > max_description_words:
            findings.append(
                SkillLintFinding(
                    skill_name,
                    "warning",
                    "verbose_description",
                    f"description has {word_count} words (recommended <= {max_description_words})",
                )
            )

    include_tools = _extract_include_tools(meta)
    if include_tools and known is not None:
        unknown = sorted(set(include_tools) - known)
        if unknown:
            findings.append(
                SkillLintFinding(
                    skill_name,
                    "error",
                    "unknown_include_tools",
                    f"metadata.include_tools names unregistered tool(s): {', '.join(unknown)}",
                )
            )

    for match in _MD_LINK_RE.finditer(body):
        target = match.group(1).strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel = Path(target)
        if rel.is_absolute() or ".." in rel.parts:
            findings.append(
                SkillLintFinding(
                    skill_name,
                    "error",
                    "unsafe_reference",
                    f'local reference "{target}" escapes the skill directory',
                )
            )
            continue
        if len(rel.parts) > 2:
            findings.append(
                SkillLintFinding(
                    skill_name,
                    "error",
                    "deep_reference",
                    f'local reference "{target}" exceeds 1-level-deep reference limit',
                )
            )
            continue
        if not (skill_dir / rel).exists():
            findings.append(
                SkillLintFinding(
                    skill_name,
                    "error",
                    "broken_reference",
                    f'local reference "{target}" does not exist under {skill_dir.name}/',
                )
            )

    return findings


def lint_skills_dir(
    root: Path | str,
    *,
    known_tools: Iterable[str] | None = None,
    check_permissions: bool = True,
    max_lines: int = MAX_SKILL_LINES,
) -> SkillLintReport:
    """Lint every `*/SKILL.md` file under `root` (or `root/skills`)."""
    base = Path(root)
    candidates: list[Path] = []
    direct = sorted(base.glob("*/SKILL.md"))
    if direct:
        candidates.extend(direct)
    elif (base / "skills").is_dir():
        candidates.extend(sorted((base / "skills").glob("*/SKILL.md")))
    elif base.is_file() and base.name == "SKILL.md":
        candidates.append(base)

    findings: list[SkillLintFinding] = []
    for skill_md in candidates:
        findings.extend(
            lint_skill_file(
                skill_md,
                known_tools=known_tools,
                check_permissions=check_permissions,
                max_lines=max_lines,
            )
        )
    return SkillLintReport(skills_checked=len(candidates), findings=tuple(findings))


class AblationLedger:
    """Append-only JSONL ledger tracking post-model-swap skill ablations."""

    def __init__(self, ledger_path: Path | str) -> None:
        self.ledger_path = Path(ledger_path)

    def append(self, entry: AblationEntry) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "skill_name": entry.skill_name,
            "baseline_model": entry.baseline_model,
            "candidate_model": entry.candidate_model,
            "score_with_skill": entry.score_with_skill,
            "score_without_skill": entry.score_without_skill,
            "delta_score": entry.delta_score,
            "failure_mode": entry.failure_mode,
            "verdict": entry.verdict,
            "recorded_at": entry.recorded_at,
        }
        with self.ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    def load(self) -> list[AblationEntry]:
        if not self.ledger_path.is_file():
            return []
        entries: list[AblationEntry] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            entries.append(
                AblationEntry(
                    skill_name=str(raw["skill_name"]),
                    baseline_model=str(raw["baseline_model"]),
                    candidate_model=str(raw["candidate_model"]),
                    score_with_skill=float(raw["score_with_skill"]),
                    score_without_skill=float(raw["score_without_skill"]),
                    failure_mode=str(raw["failure_mode"]),
                    verdict=raw["verdict"],
                    recorded_at=str(raw["recorded_at"]),
                )
            )
        return entries

    def summarize_for_model(self, candidate_model: str) -> AblationSummary:
        """Compute latest keep/prune/revert sets for `candidate_model`."""
        latest: dict[str, AblationEntry] = {}
        for entry in self.load():
            if entry.candidate_model == candidate_model:
                latest[entry.skill_name] = entry
        keep = tuple(sorted(name for name, e in latest.items() if e.verdict == "keep_positive_delta"))
        prune = tuple(sorted(name for name, e in latest.items() if e.verdict == "prune_no_benefit"))
        revert = tuple(sorted(name for name, e in latest.items() if e.verdict == "revert_regression"))
        return AblationSummary(
            candidate_model=candidate_model,
            keep=keep,
            prune=prune,
            revert=revert,
        )
