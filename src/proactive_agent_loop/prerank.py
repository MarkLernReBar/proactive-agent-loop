"""Zero-LLM TF-IDF entity/relation connector pre-ranker and multi-clause fan-out planner.

Ranks available data connectors without spending an LLM call:
- Weighted TF-IDF cosine similarity over connector summaries, entities (2x),
  relations (2x), and connector names (3x).
- Optional embedding score fusion gated by an empirically calibrated cosine
  cutoff (default `0.52`, avoiding naive `0.80` defaults).
- Multi-clause query splitting and fan-out planning so compound user asks hit
  every required connector instead of stopping after clause 1.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_MIN_COSINE = 0.52

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]{1,}")
_CLAUSE_SPLIT_RE = re.compile(r"\s+(?:AND|and also|also|plus)\s+|;\s+|\?\s+(?=[A-Za-z])")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "when",
        "where",
        "which",
        "who",
        "how",
        "why",
        "are",
        "was",
        "were",
        "did",
        "does",
        "have",
        "has",
        "had",
        "our",
        "your",
        "their",
        "about",
        "into",
        "over",
        "after",
        "before",
        "between",
        "last",
        "today",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize query or connector metadata into normalized non-stopword terms."""
    return [tok for tok in _WORD_RE.findall((text or "").casefold()) if tok not in _STOPWORDS]


@dataclass(frozen=True)
class ConnectorSpec:
    """Indexed source-root metadata for one read-only data connector."""

    connector: str
    tool_name: str
    summary: str
    entities: tuple[str, ...] = ()
    relations: tuple[str, ...] = ()


@dataclass(frozen=True)
class RankedConnector:
    """Pre-ranked connector hit with score breakdown and matched terms."""

    connector: str
    tool_name: str
    score: float
    tfidf_score: float
    embedding_score: float
    matched_terms: tuple[str, ...]


@dataclass(frozen=True)
class CalibrationResult:
    """Optimal similarity threshold calibrated from positive/negative pairs."""

    threshold: float
    f1: float
    precision: float
    recall: float


@dataclass(frozen=True)
class ClausePlan:
    """Connector routing plan for a single query clause."""

    clause: str
    primary_connector: str
    candidates: tuple[RankedConnector, ...]


@dataclass(frozen=True)
class FanoutPlan:
    """Multi-clause connector fan-out plan preventing dropped secondary clauses."""

    clause_count: int
    requires_fanout: bool
    required_connectors: tuple[str, ...]
    clauses: tuple[ClausePlan, ...]


DEFAULT_CONNECTORS: tuple[ConnectorSpec, ...] = (
    ConnectorSpec(
        connector="logs",
        tool_name="query_service_logs",
        summary="Service logs, API errors, webhook 502 504 429 timeouts, execution latency, delivery failures.",
        entities=("logs", "webhook", "api", "timeout", "429", "502", "504", "error", "spike", "outage"),
        relations=("failed", "root_cause", "errors", "latency"),
    ),
    ConnectorSpec(
        connector="meetings",
        tool_name="read_meeting_transcripts",
        summary="Call recordings, meeting transcripts, summaries, verbal agreements, action items, follow-up decisions.",
        entities=("call", "meeting", "transcript", "recording", "agreed", "discussed", "notes"),
        relations=("agreement", "decision", "follow_up", "quote"),
    ),
    ConnectorSpec(
        connector="tasks",
        tool_name="read_project_tasks",
        summary="Project milestones, launch dates, open tasks, ticket blockers, assignees, sprint boards.",
        entities=("milestone", "launch", "task", "ticket", "project", "owner", "onboarding", "deadline"),
        relations=("due_date", "status", "assigned_to"),
    ),
    ConnectorSpec(
        connector="email",
        tool_name="read_mail_threads",
        summary="Email correspondence, PDF attachments, contract terms, invoices, delivery caps, signatures, pricing.",
        entities=("email", "inbox", "contract", "attachment", "pdf", "cap", "pricing", "signature", "invoice"),
        relations=("agreed_terms", "sent_by", "contract_cap"),
    ),
    ConnectorSpec(
        connector="chat",
        tool_name="read_chat_channels",
        summary="Team chat discussions, channel requests, operator updates, escalations, thread decisions.",
        entities=("chat", "channel", "thread", "message", "requested", "pause", "notify", "escalation"),
        relations=("asked_for", "escalated", "posted"),
    ),
    ConnectorSpec(
        connector="analytics",
        tool_name="read_scoring_rules",
        summary="Account scoring tiers, fill rates, ruleset versions, preview diffs, feedback workbooks.",
        entities=("tier", "score", "ruleset", "fill", "workbook", "sample", "preview", "ranking"),
        relations=("tier_distribution", "rule_version", "fill_rate"),
    ),
    ConnectorSpec(
        connector="metrics",
        tool_name="read_health_metrics",
        summary="Daily health metrics, queue fill, required-field blanks, drop totals, lifecycle transitions.",
        entities=("health", "queue", "bucket", "lane", "blanks", "required", "crm", "transition", "sla"),
        relations=("queue_fill", "drop_count", "grant_status"),
    ),
    ConnectorSpec(
        connector="code_repo",
        tool_name="search_source_repo",
        summary="Git pull requests, commits, source code, pipeline implementation, regressions, deployments.",
        entities=("git", "pr", "commit", "code", "repo", "pipeline", "bug", "deploy", "release"),
        relations=("implemented_in", "root_cause", "changed_by"),
    ),
    ConnectorSpec(
        connector="knowledge_base",
        tool_name="search_knowledge_base",
        summary="Internal wiki pages, runbooks, saved decisions, operating policies, standard procedures.",
        entities=("wiki", "knowledge", "runbook", "decisions", "guide", "policy", "sop", "playbook"),
        relations=("documented_in", "policy_for"),
    ),
)


class ConnectorPreRanker:
    """Zero-LLM TF-IDF entity/relation pre-ranker over connector specifications."""

    def __init__(self, entries: Sequence[ConnectorSpec] = DEFAULT_CONNECTORS) -> None:
        self._entries = list(entries)
        self._doc_tokens: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for entry in self._entries:
            weighted_tokens = (
                tokenize(entry.summary)
                + tokenize(" ".join(entry.entities)) * 2
                + tokenize(" ".join(entry.relations)) * 2
                + tokenize(entry.connector) * 3
            )
            counts = Counter(weighted_tokens)
            self._doc_tokens.append(counts)
            for term in counts:
                df[term] += 1
        n_docs = max(1, len(self._entries))
        self._idf: dict[str, float] = {
            term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()
        }

    def rank(
        self,
        query: str,
        *,
        top_k: int = 3,
        embedding_scores: Mapping[str, float] | None = None,
        min_embedding_cosine: float = DEFAULT_MIN_COSINE,
        embedding_weight: float = 0.65,
    ) -> list[RankedConnector]:
        """Rank connectors for `query` using TF-IDF plus optional thresholded embeddings."""
        q_tokens = Counter(tokenize(query))
        if not q_tokens and not embedding_scores:
            return []

        ranked: list[RankedConnector] = []
        for entry, doc_counts in zip(self._entries, self._doc_tokens):
            dot = 0.0
            q_norm = 0.0
            d_norm = 0.0
            matched: list[str] = []
            for term, qf in q_tokens.items():
                w_q = qf * self._idf.get(term, 1.0)
                q_norm += w_q * w_q
                if term in doc_counts:
                    matched.append(term)
                    w_d = doc_counts[term] * self._idf.get(term, 1.0)
                    dot += w_q * w_d
            for term, df_c in doc_counts.items():
                w_d = df_c * self._idf.get(term, 1.0)
                d_norm += w_d * w_d
            tfidf_sim = dot / (math.sqrt(q_norm) * math.sqrt(d_norm)) if q_norm and d_norm else 0.0
            emb_raw = float((embedding_scores or {}).get(entry.connector, 0.0))
            emb_boost = emb_raw if emb_raw >= min_embedding_cosine else 0.0
            combined = round(tfidf_sim + embedding_weight * emb_boost, 4)
            if combined > 0.0:
                ranked.append(
                    RankedConnector(
                        connector=entry.connector,
                        tool_name=entry.tool_name,
                        score=combined,
                        tfidf_score=round(tfidf_sim, 4),
                        embedding_score=round(emb_boost, 4),
                        matched_terms=tuple(sorted(set(matched))),
                    )
                )
        ranked.sort(key=lambda hit: (-hit.score, hit.connector))
        return ranked[: max(0, top_k)]


def calibrate_cosine_cutoff(
    positive_cosines: Sequence[float],
    negative_cosines: Sequence[float],
    *,
    default: float = DEFAULT_MIN_COSINE,
) -> CalibrationResult:
    """Find the cosine similarity threshold maximizing F1 over labeled pairs."""
    if not positive_cosines or not negative_cosines:
        return CalibrationResult(threshold=default, f1=0.0, precision=0.0, recall=0.0)
    candidates = sorted(set(list(positive_cosines) + list(negative_cosines)))
    best_t = default
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0
    for threshold in candidates:
        tp = sum(1 for x in positive_cosines if x >= threshold)
        fp = sum(1 for x in negative_cosines if x >= threshold)
        fn = len(positive_cosines) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = threshold
            best_prec = prec
            best_rec = rec
    return CalibrationResult(
        threshold=round(best_t, 4),
        f1=round(best_f1, 4),
        precision=round(best_prec, 4),
        recall=round(best_rec, 4),
    )


def split_query_clauses(query: str) -> list[str]:
    """Split a compound query into discrete clauses for explicit connector fan-out."""
    parts = [p.strip(" ?.;,") for p in _CLAUSE_SPLIT_RE.split(query or "") if p.strip(" ?.;,")]
    if parts:
        return parts
    stripped = (query or "").strip()
    return [stripped] if stripped else []


def plan_multi_clause_fanout(
    query: str,
    *,
    ranker: ConnectorPreRanker | None = None,
    fallback_connector: str = "knowledge_base",
) -> FanoutPlan:
    """Plan explicit multi-connector fan-out so compound queries cover every clause."""
    active = ranker or ConnectorPreRanker()
    clauses = split_query_clauses(query)
    clause_plans: list[ClausePlan] = []
    required_connectors: list[str] = []
    for clause in clauses:
        hits = active.rank(clause, top_k=2)
        primary = hits[0].connector if hits else fallback_connector
        if primary not in required_connectors:
            required_connectors.append(primary)
        clause_plans.append(
            ClausePlan(
                clause=clause,
                primary_connector=primary,
                candidates=tuple(hits),
            )
        )
    return FanoutPlan(
        clause_count=len(clause_plans),
        requires_fanout=len(required_connectors) > 1,
        required_connectors=tuple(required_connectors),
        clauses=tuple(clause_plans),
    )
