from __future__ import annotations

import pytest

from proactive_agent_loop.prerank import (
    ConnectorPreRanker,
    calibrate_cosine_cutoff,
    plan_multi_clause_fanout,
    split_query_clauses,
)


def test_tfidf_preranker_routes_domain_queries_without_llm() -> None:
    ranker = ConnectorPreRanker()

    log_hits = ranker.rank("Why did webhook 502 timeout errors spike overnight?", top_k=3)
    assert log_hits[0].connector == "logs"
    assert "webhook" in log_hits[0].matched_terms

    email_hits = ranker.rank("Find the contract delivery cap in the signed PDF attachment", top_k=3)
    assert email_hits[0].connector == "email"

    repo_hits = ranker.rank("Which git PR commit introduced the pipeline deploy bug?", top_k=3)
    assert repo_hits[0].connector == "code_repo"


def test_embedding_boost_respects_calibrated_cosine_cutoff() -> None:
    ranker = ConnectorPreRanker()
    # Below 0.52 cutoff -> ignored
    below = ranker.rank(
        "unmatched_token_xyz",
        embedding_scores={"meetings": 0.48},
        min_embedding_cosine=0.52,
    )
    assert below == []

    # At or above 0.52 cutoff -> boosted cleanly
    above = ranker.rank(
        "unmatched_token_xyz",
        embedding_scores={"meetings": 0.58},
        min_embedding_cosine=0.52,
    )
    assert len(above) == 1
    assert above[0].connector == "meetings"
    assert above[0].embedding_score == pytest.approx(0.58)


def test_calibrate_cosine_cutoff_maximizes_f1() -> None:
    positives = [0.55, 0.61, 0.68, 0.74]
    negatives = [0.22, 0.35, 0.44, 0.49]
    result = calibrate_cosine_cutoff(positives, negatives)
    assert result.threshold == pytest.approx(0.55)
    assert result.f1 == pytest.approx(1.0)
    assert result.precision == pytest.approx(1.0)
    assert result.recall == pytest.approx(1.0)

    empty = calibrate_cosine_cutoff([], negatives, default=0.52)
    assert empty.threshold == pytest.approx(0.52)


def test_split_query_clauses_handles_compound_connectors() -> None:
    assert split_query_clauses("Check webhook timeouts AND read the contract PDF") == [
        "Check webhook timeouts",
        "read the contract PDF",
    ]
    assert split_query_clauses("Who owns the launch milestone? What did the call transcript agree?") == [
        "Who owns the launch milestone",
        "What did the call transcript agree",
    ]
    assert split_query_clauses("Audit queue blanks; check git commits") == [
        "Audit queue blanks",
        "check git commits",
    ]


def test_plan_multi_clause_fanout_covers_every_clause_and_falls_back_cleanly() -> None:
    plan = plan_multi_clause_fanout(
        "Check API 502 timeouts in logs AND verify launch milestone owner in tasks AND check call transcript"
    )
    assert plan.clause_count == 3
    assert plan.requires_fanout is True
    assert plan.required_connectors == ("logs", "tasks", "meetings")

    fallback_plan = plan_multi_clause_fanout("zzzz_unknown_symbol")
    assert fallback_plan.clause_count == 1
    assert fallback_plan.requires_fanout is False
    assert fallback_plan.required_connectors == ("knowledge_base",)
