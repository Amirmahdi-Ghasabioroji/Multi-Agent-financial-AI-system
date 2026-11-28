"""Structured output of the deterministic skeptic.

The skeptic does not call a model and does not change the orchestrator
decision. It records objections a reader should keep next to that decision.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SkepticSeverity = Literal["info", "caution"]
SkepticStance = Literal["support", "qualify", "oppose"]


class SkepticFinding(BaseModel):
    """One check against the finished pipeline result."""

    code: str
    severity: SkepticSeverity = "info"
    title: str
    detail: str


class SkepticReport(BaseModel):
    """Advisory review attached to a pipeline result."""

    stance: SkepticStance = "support"
    summary: str = ""
    findings: list[SkepticFinding] = Field(default_factory=list)

    def render(self) -> str:
        lines = [f"SKEPTIC — {self.stance.upper()}", self.summary]
        for finding in self.findings:
            lines.append(f"• [{finding.severity}] {finding.title}: {finding.detail}")
        return "\n".join(lines)
