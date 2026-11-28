"""Deterministic objections to a finished research result.

Checks are rules over the pipeline payload: sample size, the shared
selection window, correlation, the high-vol regime, disagreement between
the historical result and the forward expected R, and claims with no
citation. Nothing here calls a language model.
"""

from __future__ import annotations

from typing import Any

from agents.skeptic_schemas import SkepticFinding, SkepticReport, SkepticStance

# Matches BacktestConfig.min_trades_for_metrics. Kept local so this module
# does not import the simulation stack.
MIN_TRADES = 5


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _cards(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("cards") or []
    if not isinstance(raw, list):
        return []
    return [_mapping(item) for item in raw if _mapping(item)]


def review_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """Return a skeptic report as a plain dict for JSON results and tests."""
    findings = _findings(data)
    stance = _stance(data, findings)
    if stance == "oppose":
        summary = (
            "Do not treat this run as a decision input until the conflicts "
            "below are resolved. The orchestrator decision is unchanged."
        )
    elif stance == "qualify":
        summary = (
            "The result can be read. Keep the caveats below next to the "
            "conclusion. They are computed from the run, not written by a model."
        )
    else:
        summary = "None of the deterministic checks objected to this result."
    if not findings:
        findings.append(
            SkepticFinding(
                code="clear",
                severity="info",
                title="No objection raised",
                detail="Sample size, clocks, citations, and the vol regime did not trigger a check.",
            )
        )
    return SkepticReport(stance=stance, summary=summary, findings=findings).model_dump()


def review_pipeline(result: Any) -> SkepticReport:
    """Review a PipelineResult, or any object with model_dump()."""
    return SkepticReport.model_validate(review_mapping(_mapping(result)))


def _stance(data: dict[str, Any], findings: list[SkepticFinding]) -> SkepticStance:
    codes = {item.code for item in findings}
    briefing = _mapping(data.get("briefing"))
    key_points = briefing.get("key_points") or []
    ungrounded = briefing.get("ungrounded_claims") or []
    citations = briefing.get("citations") or []
    decision = str(data.get("decision") or "")
    all_claims_ungrounded = (
        isinstance(key_points, list)
        and isinstance(ungrounded, list)
        and len(key_points) > 0
        and len(ungrounded) >= len(key_points)
    )
    traded_without_evidence = decision == "trade" and (
        all_claims_ungrounded or not citations
    )
    if "clock_disagreement" in codes or traded_without_evidence:
        return "oppose"
    if any(item.severity == "caution" for item in findings):
        return "qualify"
    return "support"


def _findings(data: dict[str, Any]) -> list[SkepticFinding]:
    findings: list[SkepticFinding] = []
    findings.extend(_sample_and_clocks(_cards(data)))
    findings.extend(_risk_checks(_mapping(data.get("risk")), str(data.get("decision") or "")))
    findings.extend(_evidence_checks(_mapping(data.get("briefing")), str(data.get("decision") or "")))
    findings.extend(_strategy_checks(_mapping(data.get("strategy"))))
    reason = str(data.get("no_trade_reason") or "").strip()
    if reason:
        findings.append(
            SkepticFinding(
                code="orchestrator_gate",
                severity="info",
                title="Orchestrator stopped or qualified the run",
                detail=reason,
            )
        )
    return findings


def _sample_and_clocks(cards: list[dict[str, Any]]) -> list[SkepticFinding]:
    findings: list[SkepticFinding] = []
    simulated = [card for card in cards if card.get("simulated")]
    if not simulated:
        skipped = [card for card in cards if card.get("skip_reason")]
        if skipped:
            reasons = "; ".join(
                str(card.get("skip_reason")) for card in skipped if card.get("skip_reason")
            )
            findings.append(
                SkepticFinding(
                    code="skipped_simulation",
                    severity="info",
                    title="No setup was simulated",
                    detail=reasons or "Execution returned cards that were not simulated.",
                )
            )
        return findings

    findings.append(
        SkepticFinding(
            code="in_sample_selection",
            severity="caution",
            title="Selection and score share one window",
            detail=(
                "The playbook is chosen on the same history the backtest then scores. "
                "Treat Sharpe, profit, and the rank as diagnostics, not as an out-of-sample result."
            ),
        )
    )
    for card in simulated:
        label = _card_label(card)
        backtest = _mapping(card.get("backtest"))
        metrics = _mapping(backtest.get("metrics"))
        if not metrics:
            findings.append(
                SkepticFinding(
                    code="missing_backtest",
                    severity="caution",
                    title=f"{label} has no historical sample",
                    detail="The card was marked simulated, but it carries no backtest metrics.",
                )
            )
            continue
        n_trades = int(metrics.get("n_trades") or 0)
        if metrics.get("low_sample") or n_trades < MIN_TRADES:
            findings.append(
                SkepticFinding(
                    code="low_sample",
                    severity="caution",
                    title=f"{label} is a thin sample",
                    detail=(
                        f"{n_trades} historical trades. Ratios are flagged as fragile "
                        f"below {MIN_TRADES}."
                    ),
                )
            )
        stats = _mapping(card.get("stats"))
        pnl = _float_or_none(metrics.get("total_pnl"))
        forward = _float_or_none(stats.get("expected_r"))
        if pnl is None or forward is None or pnl == 0 or forward == 0:
            continue
        if (pnl > 0) != (forward > 0):
            findings.append(
                SkepticFinding(
                    code="clock_disagreement",
                    severity="caution",
                    title=f"{label}: history and the forward path disagree",
                    detail=(
                        f"Historical P/L is {pnl:+,.0f} while forward expected R is {forward:+.2f}. "
                        "Those answer different questions. Do not quote one as confirmation of the other."
                    ),
                )
            )
    return findings


def _risk_checks(risk: dict[str, Any], decision: str) -> list[SkepticFinding]:
    if not risk:
        return []
    findings: list[SkepticFinding] = []
    regime = str(risk.get("vol_regime") or "").lower()
    if regime == "high":
        from agents.orchestrator import HIGH_VOL_CONFIDENCE_FLOOR

        if decision == "trade":
            detail = (
                f"The run traded in a high-vol regime. The setup floor for that regime is "
                f"{HIGH_VOL_CONFIDENCE_FLOOR:.2f}."
            )
        else:
            detail = (
                f"High-vol regime. A setup must clear {HIGH_VOL_CONFIDENCE_FLOOR:.2f} "
                "or the orchestrator returns no-trade."
            )
        findings.append(
            SkepticFinding(
                code="high_vol_regime",
                severity="caution",
                title="Volatility regime is high",
                detail=detail,
            )
        )
    warnings = risk.get("correlation_warnings") or []
    if isinstance(warnings, list) and warnings:
        notes: list[str] = []
        for warning in warnings:
            item = _mapping(warning)
            pair = item.get("pair") or item.get("tickers") or []
            if isinstance(pair, list):
                label = "/".join(str(part) for part in pair)
            else:
                label = str(pair)
            corr = item.get("correlation")
            notes.append(f"{label} {corr}" if corr is not None else label)
        findings.append(
            SkepticFinding(
                code="correlation_cluster",
                severity="caution",
                title="Correlation warning",
                detail="High pairwise correlation: " + "; ".join(notes) + ".",
            )
        )
    concentration = _mapping(risk.get("concentration"))
    if concentration.get("flagged"):
        findings.append(
            SkepticFinding(
                code="concentration",
                severity="caution",
                title="Book is concentrated",
                detail=str(concentration.get("note") or "Concentration diagnostic flagged the basket."),
            )
        )
    return findings


def _evidence_checks(briefing: dict[str, Any], decision: str) -> list[SkepticFinding]:
    if not briefing:
        return [
            SkepticFinding(
                code="no_briefing",
                severity="caution",
                title="No analyst briefing",
                detail="The run has no sourced briefing to read against the decision.",
            )
        ]
    findings: list[SkepticFinding] = []
    citations = briefing.get("citations") or []
    confidence = _float_or_none(briefing.get("confidence"))
    if not citations or (confidence is not None and confidence < 0.40):
        findings.append(
            SkepticFinding(
                code="thin_evidence",
                severity="caution",
                title="Evidence is thin",
                detail=(
                    f"Analyst confidence is {confidence if confidence is not None else 'missing'} "
                    f"with {len(citations) if isinstance(citations, list) else 0} cited chunks. "
                    "The routing gate uses 0.40 and ignores the model's self-score."
                ),
            )
        )
    ungrounded = briefing.get("ungrounded_claims") or []
    if isinstance(ungrounded, list) and ungrounded:
        preview = "; ".join(str(item) for item in ungrounded[:3])
        findings.append(
            SkepticFinding(
                code="ungrounded_claim",
                severity="caution",
                title="A claim has no source badge",
                detail=(
                    f"{len(ungrounded)} key point(s) do not cite a retrieved chunk. {preview}"
                ),
            )
        )
    window = []
    if briefing.get("evidence_after"):
        window.append(f"from {briefing['evidence_after']}")
    if briefing.get("as_of"):
        window.append(f"as of {briefing['as_of']}")
    if window:
        findings.append(
            SkepticFinding(
                code="evidence_window",
                severity="info",
                title="Point-in-time evidence window",
                detail=(
                    "Retrieval was limited to documents " + " ".join(window) + ". "
                    "Later filings and undated chunks were excluded."
                ),
            )
        )
    if decision == "trade" and not citations:
        findings.append(
            SkepticFinding(
                code="traded_without_sources",
                severity="caution",
                title="A trade decision has no citations",
                detail="The orchestrator marked the run tradeable without a cited briefing.",
            )
        )
    return findings


def _strategy_checks(strategy: dict[str, Any]) -> list[SkepticFinding]:
    suppressed = strategy.get("suppressed") or []
    if not isinstance(suppressed, list) or not suppressed:
        return []
    detail = "; ".join(str(item) for item in suppressed[:6])
    return [
        SkepticFinding(
            code="suppressed_playbooks",
            severity="info",
            title="Playbooks were suppressed",
            detail=detail,
        )
    ]


def _card_label(card: dict[str, Any]) -> str:
    name = str(card.get("strategy_name") or card.get("strategy") or "Setup")
    instrument = str(card.get("instrument") or "—")
    return f"{name} / {instrument}"


def _float_or_none(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
