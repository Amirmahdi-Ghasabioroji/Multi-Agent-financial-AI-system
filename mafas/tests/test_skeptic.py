"""Deterministic skeptic checks. No network and no language model."""

from agents.skeptic import review_mapping
from rag.retriever import evidence_date_bounds


def test_evidence_bounds_are_inclusive_integers():
    assert evidence_date_bounds("2024-01-02", "2024-06-30") == (20240102, 20240630)
    assert evidence_date_bounds(None, "not-a-date") == (None, None)


def test_in_sample_selection_qualifies_a_simulated_card():
    report = review_mapping(
        {
            "decision": "trade",
            "briefing": {
                "confidence": 0.8,
                "citations": [{"index": 1}],
                "key_points": [{"point": "Cited [1]", "citations": [1]}],
                "ungrounded_claims": [],
            },
            "cards": [
                {
                    "simulated": True,
                    "strategy_name": "Trend",
                    "instrument": "AAPL",
                    "stats": {"expected_r": 0.4},
                    "backtest": {"metrics": {"n_trades": 12, "total_pnl": 1000, "low_sample": False}},
                }
            ],
        }
    )
    codes = {item["code"] for item in report["findings"]}
    assert "in_sample_selection" in codes
    assert report["stance"] == "qualify"


def test_clock_disagreement_opposes_the_run():
    report = review_mapping(
        {
            "decision": "trade",
            "briefing": {
                "confidence": 0.8,
                "citations": [{"index": 1}],
                "key_points": [{"point": "Cited", "citations": [1]}],
            },
            "risk": {"vol_regime": "high", "correlation_warnings": [{"pair": ["AAPL", "MSFT"], "correlation": 0.91}]},
            "cards": [
                {
                    "simulated": True,
                    "strategy_name": "Trend",
                    "instrument": "NVDA",
                    "stats": {"expected_r": -0.3},
                    "backtest": {"metrics": {"n_trades": 2, "total_pnl": 500, "low_sample": True}},
                }
            ],
        }
    )
    codes = {item["code"] for item in report["findings"]}
    assert "clock_disagreement" in codes
    assert "low_sample" in codes
    assert "high_vol_regime" in codes
    assert "correlation_cluster" in codes
    assert report["stance"] == "oppose"


def test_ungrounded_claims_are_reported():
    report = review_mapping(
        {
            "decision": "no_trade",
            "no_trade_reason": "No setup cleared the floor.",
            "briefing": {
                "confidence": 0.2,
                "citations": [],
                "key_points": [{"point": "Unsupported expansion"}],
                "ungrounded_claims": ["Unsupported expansion"],
            },
            "cards": [],
        }
    )
    codes = {item["code"] for item in report["findings"]}
    assert "ungrounded_claim" in codes
    assert "thin_evidence" in codes
    assert "orchestrator_gate" in codes
    assert report["stance"] == "qualify"
