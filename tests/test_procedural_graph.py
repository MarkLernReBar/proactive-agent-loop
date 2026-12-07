from __future__ import annotations

from pathlib import Path

import pytest

from proactive_agent_loop.procedural_graph import (
    PROCEDURAL_GRAPHS,
    GraphEdge,
    GraphNode,
    OperatorPostFilter,
    ProceduralGraph,
    ToolOutcomeMemory,
    ToolOutcomeRecipe,
    build_graph,
    render_two_hop_guidance,
)


def test_all_builtin_procedural_graphs_validate_cleanly() -> None:
    assert len(PROCEDURAL_GRAPHS) >= 3
    for graph_id, graph in PROCEDURAL_GRAPHS.items():
        errors = graph.validate(min_nodes=7, max_nodes=17)
        assert errors == [], f"{graph_id} failed validation: {errors}"


def test_graph_validation_catches_dangling_and_unreachable_nodes() -> None:
    broken = build_graph(
        "broken_graph",
        "Broken Graph",
        "start",
        [
            GraphNode("start", "Start", "Begin", (GraphEdge("missing_node", "always", "Go"),)),
            GraphNode("orphan", "Orphan", "Unreachable"),
        ],
    )
    errors = broken.validate(min_nodes=3, max_nodes=17)
    assert any("expected 3..17 nodes" in e for e in errors)
    assert any("targets unknown node" in e for e in errors)
    assert any("unreachable node(s): orphan" in e for e in errors)


def test_two_hop_neighborhood_excludes_third_hop_nodes() -> None:
    chain = build_graph(
        "linear_chain",
        "Linear Chain",
        "n0",
        [
            GraphNode("n0", "Step 0", "Zero", (GraphEdge("n1", "ok", "Go 1", ("Pitfall 0->1",)),)),
            GraphNode("n1", "Step 1", "One", (GraphEdge("n2", "ok", "Go 2", ("Pitfall 1->2",)),)),
            GraphNode("n2", "Step 2", "Two", (GraphEdge("n3", "ok", "Go 3", ("Pitfall 2->3",)),)),
            GraphNode("n3", "Step 3", "Three"),
        ],
    )
    hood = chain.two_hop_neighborhood("n0")
    assert [(dist, node.node_id) for dist, node in hood] == [(0, "n0"), (1, "n1"), (2, "n2")]

    rendered = chain.render_two_hop_guidance("n0")
    assert "(NOW) n0" in rendered
    assert "(HOP+1) n1" in rendered
    assert "(HOP+2) n2" in rendered
    assert "Pitfall 0->1" in rendered
    assert "Pitfall 1->2" in rendered
    assert "n3" not in rendered
    assert "Pitfall 2->3" not in rendered


def test_collect_pitfalls_and_unknown_node_error() -> None:
    graph = PROCEDURAL_GRAPHS["change_preview_confirm_write"]
    pitfalls = graph.collect_pitfalls("identify_scope")
    assert "Do not guess the live version from memory." in pitfalls
    assert "Never jump straight to apply_change without a preview token." in pitfalls

    with pytest.raises(KeyError):
        graph.two_hop_neighborhood("does_not_exist")


def test_render_two_hop_guidance_helper_and_roundtrip_serialization() -> None:
    text = render_two_hop_guidance("permission_fallback_reporting", "resolve_tenant")
    assert "Never substitute 0 for a permission-denied table or view." in text

    original = PROCEDURAL_GRAPHS["multi_clause_research_handoff"]
    restored = ProceduralGraph.from_dict(original.to_dict())
    assert restored == original


def test_tool_outcome_memory_skips_denied_probes_and_applies_post_filters(tmp_path: Path) -> None:
    db = tmp_path / "recipes.sqlite"
    mem = ToolOutcomeMemory(db)
    mem.record(
        ToolOutcomeRecipe(
            tenant_id="AcmeCorp",
            working_readers=("read_metrics_v2",),
            log_sources=("prod-api-logs",),
            denied_resources=("restricted_audit_view",),
            post_filters=(
                OperatorPostFilter(
                    ignore_pattern="timeout_spike",
                    when_condition="maintenance_window",
                    author="ops-lead",
                ),
            ),
        )
    )
    mem.close()

    reloaded = ToolOutcomeMemory(db)
    assert reloaded.list_tenants() == ["acmecorp"]
    assert reloaded.should_skip_probe("acmecorp", "restricted_audit_view") is True
    assert reloaded.should_skip_probe("acmecorp", "read_metrics_v2") is False
    assert reloaded.should_skip_probe("unknown", "restricted_audit_view") is False

    items = ["timeout_spike on worker-3", "disk_full on db-1"]
    assert reloaded.apply_post_filters("acmecorp", items, context="scheduled maintenance_window") == [
        "disk_full on db-1"
    ]
    assert reloaded.apply_post_filters("acmecorp", items, context="normal traffic") == items
    reloaded.close()
