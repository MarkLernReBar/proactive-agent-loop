from __future__ import annotations

import os
from pathlib import Path

import pytest

from proactive_agent_loop.skill_linter import (
    MAX_SKILL_LINES,
    AblationEntry,
    AblationLedger,
    lint_skill_file,
    lint_skills_dir,
)


def _write_skill(root: Path, name: str, content: str, *, mode: int = 0o644) -> Path:
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(content, encoding="utf-8")
    if os.name != "nt":
        skill_dir.chmod(0o755)
        skill_md.chmod(mode)
    return skill_md


def test_valid_skill_passes_with_nested_tools_and_local_reference(tmp_path: Path) -> None:
    skill_md = _write_skill(
        tmp_path,
        "deploy-check",
        (
            "---\n"
            "name: deploy-check\n"
            "description: >\n"
            "  Verify deployment health before promoting a release.\n"
            "metadata:\n"
            "  include_tools: query_metrics read_logs\n"
            "---\n"
            "# Deploy check\n\n"
            "See [checklist](references/checklist.md) and [docs](https://example.com).\n"
        ),
    )
    refs = skill_md.parent / "references"
    refs.mkdir()
    (refs / "checklist.md").write_text("# Checklist\n", encoding="utf-8")

    report = lint_skills_dir(tmp_path, known_tools=["query_metrics", "read_logs", "extra_tool"])
    assert report.skills_checked == 1
    assert report.ok is True
    assert report.errors == ()
    assert report.warnings == ()


def test_context_rot_guard_rejects_500_plus_line_skill(tmp_path: Path) -> None:
    body = "\n".join(f"Rule {i}: keep instructions short." for i in range(MAX_SKILL_LINES))
    skill_md = _write_skill(
        tmp_path,
        "bloated-skill",
        f"---\nname: bloated-skill\ndescription: Oversized runbook.\n---\n{body}\n",
    )
    findings = lint_skill_file(skill_md, check_permissions=False)
    codes = {f.code for f in findings}
    assert "too_long" in codes


def test_invalid_frontmatter_and_name_mismatch_detected(tmp_path: Path) -> None:
    bad_fence = _write_skill(tmp_path, "bad-fence", "# No YAML frontmatter at all\n")
    assert {f.code for f in lint_skill_file(bad_fence, check_permissions=False)} == {"invalid_frontmatter"}

    dup_key = _write_skill(
        tmp_path,
        "dup-key",
        "---\nname: dup-key\nname: dup-key\ndescription: Duplicate.\n---\nBody\n",
    )
    assert {f.code for f in lint_skill_file(dup_key, check_permissions=False)} == {"invalid_frontmatter"}

    mismatch = _write_skill(
        tmp_path,
        "dir-name",
        "---\nname: other-name\ndescription: \n---\nBody\n",
    )
    codes = {f.code for f in lint_skill_file(mismatch, check_permissions=False)}
    assert {"name_mismatch", "empty_description"} <= codes


def test_unknown_include_tools_and_verbose_description_warning(tmp_path: Path) -> None:
    long_desc = " ".join(["word"] * 270)
    skill_md = _write_skill(
        tmp_path,
        "tool-check",
        (
            "---\n"
            "name: tool-check\n"
            f"description: {long_desc}\n"
            "metadata:\n"
            "  include_tools: [known_tool, phantom_tool]\n"
            "---\n"
            "Body\n"
        ),
    )
    findings = lint_skill_file(skill_md, known_tools=["known_tool"], check_permissions=False)
    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warning"]
    assert [e.code for e in errors] == ["unknown_include_tools"]
    assert [w.code for w in warnings] == ["verbose_description"]


def test_unsafe_deep_and_broken_markdown_references_rejected(tmp_path: Path) -> None:
    skill_md = _write_skill(
        tmp_path,
        "bad-links",
        (
            "---\n"
            "name: bad-links\n"
            "description: Checks reference guards.\n"
            "---\n"
            "[escape](../outside.md)\n"
            "[deep](a/b/c.md)\n"
            "[missing](references/nope.md)\n"
        ),
    )
    codes = {f.code for f in lint_skill_file(skill_md, check_permissions=False)}
    assert codes == {"unsafe_reference", "deep_reference", "broken_reference"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX file mode bits only")
def test_permission_check_flags_non_world_readable_skill(tmp_path: Path) -> None:
    skill_md = _write_skill(
        tmp_path,
        "private-skill",
        "---\nname: private-skill\ndescription: Restricted permissions.\n---\nBody\n",
        mode=0o600,
    )
    findings = lint_skill_file(skill_md, check_permissions=True)
    assert any(f.code == "unreadable_mode" for f in findings)


def test_ablation_ledger_tracks_positive_delta_prune_and_regression_across_model_swap(tmp_path: Path) -> None:
    ledger = AblationLedger(tmp_path / "ablation.jsonl")
    ledger.append(
        AblationEntry.from_measurement(
            skill_name="preview-confirm",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.95,
            score_without_skill=0.82,
            failure_mode="skipped preview token",
        )
    )
    ledger.append(
        AblationEntry.from_measurement(
            skill_name="basic-json-formatting",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.91,
            score_without_skill=0.91,
            failure_mode="model-v2 handles natively",
        )
    )
    ledger.append(
        AblationEntry.from_measurement(
            skill_name="verbose-legacy-prompt",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.84,
            score_without_skill=0.89,
            failure_mode="over-constrained reasoning",
        )
    )
    # Re-evaluate basic-json-formatting later and confirm latest wins
    ledger.append(
        AblationEntry.from_measurement(
            skill_name="basic-json-formatting",
            baseline_model="model-v1",
            candidate_model="model-v2",
            score_with_skill=0.915,
            score_without_skill=0.91,
            failure_mode="still below +0.01 threshold",
            min_positive_delta=0.01,
        )
    )

    loaded = ledger.load()
    assert len(loaded) == 4
    assert loaded[0].delta_score == pytest.approx(0.13)
    assert loaded[2].delta_score == pytest.approx(-0.05)

    summary = ledger.summarize_for_model("model-v2")
    assert summary.keep == ("preview-confirm",)
    assert summary.prune == ("basic-json-formatting",)
    assert summary.revert == ("verbose-legacy-prompt",)
