"""Compact directed action graphs with 2-hop runtime soft guidance and per-tenant recipes.

Encodes fragile multi-step workflows as bounded directed graphs (`GraphNode`,
`GraphEdge`, `ProceduralGraph`) carrying typed `condition`, `guidance`, and
`pitfalls`. At runtime, only the active 2-hop neighborhood is rendered into
agent context rather than dumping full prose runbooks.

Also maintains per-tenant `ToolOutcomeRecipe` records (working readers, denied
resources, and explicit operator "ignore X when Y" post-filters) in memory or
SQLite so recurring checks skip known dead-end probes.
"""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class GraphEdge:
    """Directed transition with typed entry condition, guidance, and failure pitfalls."""

    target: str
    condition: str
    guidance: str
    pitfalls: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphNode:
    """Single step in a compact procedural graph."""

    node_id: str
    title: str
    action_hint: str
    edges: tuple[GraphEdge, ...] = ()


@dataclass(frozen=True)
class ProceduralGraph:
    """Compact directed action graph (3..17 nodes) serving 2-hop soft guidance."""

    graph_id: str
    title: str
    entry_node: str
    nodes: dict[str, GraphNode]

    def validate(self, *, min_nodes: int = 3, max_nodes: int = 17) -> list[str]:
        """Validate size bounds, entry node, edge targets, and full reachability."""
        errors: list[str] = []
        if not (min_nodes <= len(self.nodes) <= max_nodes):
            errors.append(
                f"{self.graph_id}: expected {min_nodes}..{max_nodes} nodes, found {len(self.nodes)}"
            )
        if self.entry_node not in self.nodes:
            errors.append(f"{self.graph_id}: missing entry_node {self.entry_node!r}")
            return errors

        for nid, node in self.nodes.items():
            for edge in node.edges:
                if edge.target not in self.nodes:
                    errors.append(f"{self.graph_id}: edge {nid} -> {edge.target} targets unknown node")
                if not edge.condition.strip():
                    errors.append(f"{self.graph_id}: edge {nid} -> {edge.target} has empty condition")
                if not edge.guidance.strip():
                    errors.append(f"{self.graph_id}: edge {nid} -> {edge.target} has empty guidance")

        reachable: set[str] = {self.entry_node}
        queue: deque[str] = deque([self.entry_node])
        while queue:
            cur = queue.popleft()
            for edge in self.nodes[cur].edges:
                if edge.target in self.nodes and edge.target not in reachable:
                    reachable.add(edge.target)
                    queue.append(edge.target)
        unreachable = sorted(set(self.nodes) - reachable)
        if unreachable:
            errors.append(f"{self.graph_id}: unreachable node(s): {', '.join(unreachable)}")
        return errors

    def two_hop_neighborhood(self, current_node: str) -> list[tuple[int, GraphNode]]:
        """Return `(hop_distance, node)` for all nodes within distance <= 2."""
        if current_node not in self.nodes:
            raise KeyError(f"Unknown node {current_node!r} in graph {self.graph_id!r}")
        visited: dict[str, int] = {current_node: 0}
        queue: deque[tuple[str, int]] = deque([(current_node, 0)])
        ordered: list[tuple[int, GraphNode]] = []
        while queue:
            nid, dist = queue.popleft()
            node = self.nodes[nid]
            ordered.append((dist, node))
            if dist >= 2:
                continue
            for edge in node.edges:
                if edge.target in self.nodes and edge.target not in visited:
                    visited[edge.target] = dist + 1
                    queue.append((edge.target, dist + 1))
        return ordered

    def collect_pitfalls(self, current_node: str) -> list[str]:
        """Return deduplicated pitfall warnings on edges reachable within 2 hops."""
        hood = self.two_hop_neighborhood(current_node)
        allowed_ids = {node.node_id for _, node in hood}
        seen: set[str] = set()
        pitfalls: list[str] = []
        for dist, node in hood:
            if dist >= 2:
                continue
            for edge in node.edges:
                if edge.target in allowed_ids:
                    for pit in edge.pitfalls:
                        if pit not in seen:
                            seen.add(pit)
                            pitfalls.append(pit)
        return pitfalls

    def render_two_hop_guidance(self, current_node: str | None = None) -> str:
        """Render concise 2-hop soft guidance for injection into the current turn."""
        start = current_node or self.entry_node
        hood = self.two_hop_neighborhood(start)
        allowed_ids = {node.node_id for _, node in hood}
        lines = [f"[Procedural Graph: {self.title} | Current step: {start}]"]
        for dist, node in hood:
            prefix = "NOW" if dist == 0 else f"HOP+{dist}"
            lines.append(f"- ({prefix}) {node.node_id}: {node.action_hint}")
            if dist < 2:
                for edge in node.edges:
                    if edge.target in allowed_ids:
                        pit = f" | Pitfall: {'; '.join(edge.pitfalls)}" if edge.pitfalls else ""
                        lines.append(
                            f"    -> {edge.target} [if {edge.condition}]: {edge.guidance}{pit}"
                        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_id": self.graph_id,
            "title": self.title,
            "entry_node": self.entry_node,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "title": n.title,
                    "action_hint": n.action_hint,
                    "edges": [
                        {
                            "target": e.target,
                            "condition": e.condition,
                            "guidance": e.guidance,
                            "pitfalls": list(e.pitfalls),
                        }
                        for e in n.edges
                    ],
                }
                for n in self.nodes.values()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProceduralGraph:
        nodes: dict[str, GraphNode] = {}
        for raw_node in data.get("nodes", ()):
            edges = tuple(
                GraphEdge(
                    target=str(e["target"]),
                    condition=str(e["condition"]),
                    guidance=str(e["guidance"]),
                    pitfalls=tuple(str(p) for p in e.get("pitfalls", ())),
                )
                for e in raw_node.get("edges", ())
            )
            node = GraphNode(
                node_id=str(raw_node["node_id"]),
                title=str(raw_node["title"]),
                action_hint=str(raw_node["action_hint"]),
                edges=edges,
            )
            nodes[node.node_id] = node
        return cls(
            graph_id=str(data["graph_id"]),
            title=str(data["title"]),
            entry_node=str(data["entry_node"]),
            nodes=nodes,
        )


def build_graph(
    graph_id: str,
    title: str,
    entry_node: str,
    nodes: Sequence[GraphNode],
) -> ProceduralGraph:
    return ProceduralGraph(
        graph_id=graph_id,
        title=title,
        entry_node=entry_node,
        nodes={n.node_id: n for n in nodes},
    )


PROCEDURAL_GRAPHS: dict[str, ProceduralGraph] = {
    "change_preview_confirm_write": build_graph(
        "change_preview_confirm_write",
        "Rule Change Preview -> Confirm -> Write",
        "identify_scope",
        [
            GraphNode(
                "identify_scope",
                "Identify Scope",
                "Confirm the exact tenant key and active rule version before drafting changes.",
                (
                    GraphEdge(
                        "load_baseline",
                        "scope valid",
                        "Load current version history and active parameters from the store.",
                        ("Do not guess the live version from memory.",),
                    ),
                    GraphEdge(
                        "refuse_unknown",
                        "scope unknown",
                        "State the supported scope keys without guessing.",
                    ),
                ),
            ),
            GraphNode(
                "load_baseline",
                "Load Baseline",
                "Read standing rules and baseline metrics before proposing edits.",
                (
                    GraphEdge(
                        "preview_change",
                        "edit requested",
                        "Run a dry-run preview with typed conditions and record the preview token.",
                        ("Never jump straight to apply_change without a preview token.",),
                    ),
                ),
            ),
            GraphNode(
                "preview_change",
                "Preview Change",
                "Inspect affected records, count deltas, and validation warnings.",
                (
                    GraphEdge(
                        "confirm_approval",
                        "operator approves preview",
                        "Submit the exact preview token to trigger an explicit approval gate.",
                    ),
                    GraphEdge(
                        "record_declined",
                        "operator declines",
                        "Keep the prior version live and never report preview numbers as active.",
                    ),
                ),
            ),
            GraphNode(
                "confirm_approval",
                "Confirm Approval",
                "Wait for an authenticated human approval receipt before mutating state.",
                (
                    GraphEdge(
                        "verify_commit",
                        "approval granted",
                        "Read back the committed version and digest from the write receipt.",
                        ("Never claim saved before verifying the commit receipt.",),
                    ),
                    GraphEdge(
                        "record_declined",
                        "approval declined or stale",
                        "Record the declined write and report the unchanged live version.",
                    ),
                ),
            ),
            GraphNode(
                "verify_commit",
                "Verify Commit",
                "Confirm the new live version matches the approved preview digest.",
                (
                    GraphEdge(
                        "report_outcome",
                        "receipt verified",
                        "Report the live version, approver, and observed deltas.",
                    ),
                ),
            ),
            GraphNode(
                "record_declined",
                "Record Declined",
                "State explicitly that no change was applied and cite the unchanged version.",
                (
                    GraphEdge(
                        "report_outcome",
                        "stated clearly",
                        "Summarize the unchanged live state.",
                    ),
                ),
            ),
            GraphNode("refuse_unknown", "Refuse Unknown", "Return a concise out-of-scope refusal."),
            GraphNode("report_outcome", "Report Outcome", "Deliver a grounded response matching receipts."),
        ],
    ),
    "permission_fallback_reporting": build_graph(
        "permission_fallback_reporting",
        "Permission-Denied Fallback & Honest Attribution",
        "resolve_tenant",
        [
            GraphNode(
                "resolve_tenant",
                "Resolve Tenant",
                "Resolve canonical tenant identifier and cached tool-outcome recipe.",
                (
                    GraphEdge(
                        "check_grants",
                        "tenant tracked",
                        "Inspect known read permissions before querying restricted views.",
                        ("Do not probe denied views silently.",),
                    ),
                ),
            ),
            GraphNode(
                "check_grants",
                "Check Grants",
                "Verify whether primary reporting views have read permission.",
                (
                    GraphEdge(
                        "read_primary_store",
                        "grants present",
                        "Read reporting views inside a single read-only snapshot transaction.",
                    ),
                    GraphEdge(
                        "attribute_missing_grant",
                        "grant denied",
                        "Report permission denial explicitly as unavailable, never as zero.",
                        ("Never substitute 0 for a permission-denied table or view.",),
                    ),
                ),
            ),
            GraphNode(
                "read_primary_store",
                "Read Primary Store",
                "Collect coverage counts, blank fields, and verified state transitions.",
                (
                    GraphEdge(
                        "read_secondary_source",
                        "partial coverage",
                        "Query secondary event logs with an explicit provenance label.",
                    ),
                    GraphEdge(
                        "assemble_report",
                        "coverage complete",
                        "Distinguish empty capture windows from zero activity.",
                    ),
                ),
            ),
            GraphNode(
                "attribute_missing_grant",
                "Attribute Missing Grant",
                "Name the exact denied resource and remediation owner.",
                (
                    GraphEdge(
                        "read_secondary_source",
                        "fallback source configured",
                        "Attach a separately labeled fallback readout.",
                    ),
                    GraphEdge(
                        "assemble_report",
                        "no fallback configured",
                        "Assemble an honest unavailable summary.",
                    ),
                ),
            ),
            GraphNode(
                "read_secondary_source",
                "Read Secondary Source",
                "Read external lifecycle history without conflating it with primary telemetry.",
                (
                    GraphEdge(
                        "assemble_report",
                        "fallback complete",
                        "Attach the labeled secondary section and caveats.",
                    ),
                ),
            ),
            GraphNode(
                "assemble_report",
                "Assemble Report",
                "Verify count nouns, time window boundaries, and missing-evidence caveats.",
                (
                    GraphEdge(
                        "deliver_summary",
                        "checks pass",
                        "Deliver the grounded summary.",
                    ),
                ),
            ),
            GraphNode("deliver_summary", "Deliver Summary", "Return final report preserving provenance."),
        ],
    ),
    "multi_clause_research_handoff": build_graph(
        "multi_clause_research_handoff",
        "Multi-Clause Backend Research & Artifact Handoff",
        "parse_clauses",
        [
            GraphNode(
                "parse_clauses",
                "Parse Multi-Clause Request",
                "Split the question into explicit clauses and map required connectors before reading.",
                (
                    GraphEdge(
                        "fan_out_reads",
                        "clauses identified",
                        "Execute parallel read-only queries across every required connector.",
                        ("Avoid stopping after answering only clause 1.",),
                    ),
                ),
            ),
            GraphNode(
                "fan_out_reads",
                "Fan Out Reads",
                "Collect typed receipts from each required backend source.",
                (
                    GraphEdge(
                        "check_clause_coverage",
                        "reads returned",
                        "Confirm every clause has a receipt or an explicit unavailable reason.",
                    ),
                ),
            ),
            GraphNode(
                "check_clause_coverage",
                "Check Clause Coverage",
                "Confirm zero silent omissions before composing output or visuals.",
                (
                    GraphEdge(
                        "render_artifact",
                        "visual artifact requested",
                        "Pass exact verified metrics to the renderer.",
                        ("Never invent numbers inside chart or table payloads.",),
                    ),
                    GraphEdge(
                        "compose_answer",
                        "text only",
                        "Write concise prose preserving every citation.",
                    ),
                ),
            ),
            GraphNode(
                "render_artifact",
                "Render Artifact",
                "Generate the requested chart, table, or diagram from verified receipts.",
                (
                    GraphEdge(
                        "inspect_artifact",
                        "artifact rendered",
                        "Check rendered dimensions, labels, and clipping.",
                    ),
                ),
            ),
            GraphNode(
                "inspect_artifact",
                "Inspect Artifact",
                "Verify the rendered visual passes layout checks before sending.",
                (
                    GraphEdge(
                        "compose_answer",
                        "visual clean",
                        "Attach a concise takeaway alongside the artifact.",
                    ),
                ),
            ),
            GraphNode(
                "compose_answer",
                "Compose Answer",
                "Verify clause completeness, exact count nouns, and formatting constraints.",
                (
                    GraphEdge("done", "verified", "Emit the final response."),
                ),
            ),
            GraphNode("done", "Done", "Turn complete."),
        ],
    ),
}


def render_two_hop_guidance(graph_id: str, current_node: str | None = None) -> str:
    """Render 2-hop guidance for a built-in procedural graph."""
    graph = PROCEDURAL_GRAPHS[graph_id]
    return graph.render_two_hop_guidance(current_node or graph.entry_node)


@dataclass(frozen=True)
class OperatorPostFilter:
    """Explicit 'ignore X when Y' rule taught by an operator."""

    ignore_pattern: str
    when_condition: str = ""
    author: str = ""


@dataclass(frozen=True)
class ToolOutcomeRecipe:
    """Cached per-tenant tool/probe recipe so recurring checks skip dead-end probes."""

    tenant_id: str
    working_readers: tuple[str, ...] = ()
    log_sources: tuple[str, ...] = ()
    denied_resources: tuple[str, ...] = ()
    post_filters: tuple[OperatorPostFilter, ...] = ()


_RECIPE_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_outcome_recipes (
    tenant_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL
);
"""


class ToolOutcomeMemory:
    """Registry of per-tenant tool-outcome recipes backed by memory or SQLite."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._recipes: dict[str, ToolOutcomeRecipe] = {}
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            self._conn = sqlite3.connect(str(db_path))
            self._conn.execute(_RECIPE_SCHEMA)
            self._conn.commit()
            self._load_all()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _load_all(self) -> None:
        assert self._conn is not None
        rows = self._conn.execute("SELECT tenant_key, payload_json FROM tool_outcome_recipes").fetchall()
        for key, raw in rows:
            data = json.loads(raw)
            self._recipes[str(key)] = ToolOutcomeRecipe(
                tenant_id=str(data["tenant_id"]),
                working_readers=tuple(data.get("working_readers", ())),
                log_sources=tuple(data.get("log_sources", ())),
                denied_resources=tuple(data.get("denied_resources", ())),
                post_filters=tuple(
                    OperatorPostFilter(
                        ignore_pattern=str(f["ignore_pattern"]),
                        when_condition=str(f.get("when_condition", "")),
                        author=str(f.get("author", "")),
                    )
                    for f in data.get("post_filters", ())
                ),
            )

    def record(self, recipe: ToolOutcomeRecipe) -> None:
        key = recipe.tenant_id.strip().casefold()
        self._recipes[key] = recipe
        if self._conn is not None:
            payload = json.dumps(
                {
                    "tenant_id": recipe.tenant_id,
                    "working_readers": list(recipe.working_readers),
                    "log_sources": list(recipe.log_sources),
                    "denied_resources": list(recipe.denied_resources),
                    "post_filters": [
                        {
                            "ignore_pattern": f.ignore_pattern,
                            "when_condition": f.when_condition,
                            "author": f.author,
                        }
                        for f in recipe.post_filters
                    ],
                },
                sort_keys=True,
            )
            self._conn.execute(
                """
                INSERT INTO tool_outcome_recipes (tenant_key, payload_json)
                VALUES (?, ?)
                ON CONFLICT(tenant_key) DO UPDATE SET payload_json = excluded.payload_json
                """,
                (key, payload),
            )
            self._conn.commit()

    def get(self, tenant_id: str) -> ToolOutcomeRecipe | None:
        return self._recipes.get(tenant_id.strip().casefold())

    def list_tenants(self) -> list[str]:
        return sorted(self._recipes.keys())

    def should_skip_probe(self, tenant_id: str, resource_name: str) -> bool:
        """Return True when `resource_name` is a known denied probe for `tenant_id`."""
        recipe = self.get(tenant_id)
        if recipe is None:
            return False
        return resource_name in recipe.denied_resources

    def apply_post_filters(
        self,
        tenant_id: str,
        items: Sequence[str],
        *,
        context: str = "",
    ) -> list[str]:
        """Drop items matching explicit operator 'ignore X when Y' rules."""
        recipe = self.get(tenant_id)
        if recipe is None or not recipe.post_filters:
            return list(items)
        ctx_low = context.casefold()
        kept: list[str] = []
        for item in items:
            low = item.casefold()
            suppressed = False
            for rule in recipe.post_filters:
                if rule.ignore_pattern.casefold() in low and (
                    not rule.when_condition
                    or rule.when_condition.casefold() in ctx_low
                    or rule.when_condition.casefold() in low
                ):
                    suppressed = True
                    break
            if not suppressed:
                kept.append(item)
        return kept
