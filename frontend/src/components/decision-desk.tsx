"use client";

import { Badge, SectionHeading } from "@/components/ui";
import { asRecord, asStringList, getValue, percent } from "@/lib/format";
import {
  LENS_OPTIONS,
  type ReadingLens,
  type ReadingPrefs,
} from "@/lib/reading";
import type { JsonRecord } from "@/lib/types";

export function ReadingControls({
  prefs,
  onChange,
  framed = true,
}: {
  prefs: ReadingPrefs;
  onChange: (prefs: ReadingPrefs) => void;
  framed?: boolean;
}) {
  const set = (patch: Partial<ReadingPrefs>) => onChange({ ...prefs, ...patch });
  const active = LENS_OPTIONS.find((item) => item.id === prefs.lens);

  const Tag = framed ? "section" : "div";

  return (
    <Tag className={framed ? "result-section reading-bar" : "reading-bar"}>
      <SectionHeading
        eyebrow="How to read this run"
        title="Same result, your framing"
        detail={active?.detail}
        action={
          <Badge tone="accent">
            {prefs.lens === "evidence"
              ? "Analyst view"
              : prefs.lens === "diagnostics"
                ? "Quant view"
                : prefs.lens === "memo"
                  ? "Consultant view"
                  : "PM / Desk view"}
          </Badge>
        }
      />
      <div className="chips" role="group" aria-label="Reading mode">
        {LENS_OPTIONS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`chip ${prefs.lens === item.id ? "chip-active" : ""}`}
            aria-pressed={prefs.lens === item.id}
            onClick={() => set({ lens: item.id as ReadingLens })}
          >
            {item.label}
          </button>
        ))}
      </div>
      <div className="reading-toggles">
        <Toggle
          label="Full packet"
          checked={prefs.fullPacket}
          onChange={(checked) => set({ fullPacket: checked })}
        />
        <Toggle
          label="Skeptic"
          checked={prefs.showCaveats}
          onChange={(checked) => set({ showCaveats: checked })}
        />
        <Toggle
          label="Route"
          checked={prefs.showRoute}
          onChange={(checked) => set({ showRoute: checked })}
        />
        <Toggle
          label="Suppressed playbooks"
          checked={prefs.showSuppressed}
          onChange={(checked) => set({ showSuppressed: checked })}
        />
        <Toggle
          label="Citations"
          checked={prefs.showCitations}
          onChange={(checked) => set({ showCitations: checked })}
        />
      </div>
    </Tag>
  );
}

function Toggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className="toggle-line">
      <span>{label}</span>
      <input
        type="checkbox"
        className="toggle"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
    </label>
  );
}

const STANCE_TONE = {
  support: "teal",
  qualify: "amber",
  oppose: "red",
} as const;

const STANCE_LABEL = {
  support: "No objection",
  qualify: "Read with caveats",
  oppose: "Do not rely on this run",
} as const;

export function SkepticPanel({ data }: { data: JsonRecord }) {
  const findings = Array.isArray(data.findings) ? data.findings.map(asRecord) : [];
  if (!findings.length && !data.summary) return null;
  const stance = String(data.stance ?? "support");
  const tone = STANCE_TONE[stance as keyof typeof STANCE_TONE] ?? "amber";
  const label = STANCE_LABEL[stance as keyof typeof STANCE_LABEL] ?? stance;

  return (
    <section className="result-section">
      <SectionHeading
        eyebrow="Deterministic skeptic"
        title="What a careful reader would challenge"
        detail="Rules over this result. No model writes these objections, and they do not change the orchestrator decision."
        action={<Badge tone={tone}>{label}</Badge>}
      />
      {data.summary != null && <p className="muted">{String(data.summary)}</p>}
      <div className="skeptic-list">
        {findings.map((finding, index) => (
          <article className="skeptic-finding" key={`${finding.code}-${index}`}>
            <header>
              <strong>{String(finding.title ?? finding.code ?? "Check")}</strong>
              <Badge tone={finding.severity === "caution" ? "amber" : "blue"}>
                {String(finding.severity ?? "info")}
              </Badge>
            </header>
            <p>{String(finding.detail ?? "")}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

export function DecisionMemo({ result }: { result: JsonRecord }) {
  const briefing = asRecord(result.briefing ?? result.analyst);
  const risk = asRecord(result.risk);
  const strategy = asRecord(result.strategy);
  const skeptic = asRecord(result.skeptic);
  const question = String(
    getValue(result, ["original_query", "query"]) ??
      getValue(briefing, ["query"]) ??
      "The research question was not stored on this result.",
  );
  const situation = String(
    getValue(briefing, ["summary"]) ??
      "The briefing did not return a summary.",
  );
  const complications = [
    ...asStringList(briefing.risks),
    ...asStringList(strategy.suppressed).map((item) => `Suppressed: ${item}`),
    ...asStringList(skeptic.findings && Array.isArray(skeptic.findings)
      ? (skeptic.findings as unknown[]).map((item) => String(asRecord(item).title ?? ""))
      : []),
  ].filter(Boolean);
  const decision = String(getValue(result, ["decision"]) ?? "No decision recorded");
  const reason = String(getValue(result, ["no_trade_reason"]) ?? "");
  const ranked = Array.isArray(asRecord(result.execution_comparison).ranked)
    ? (asRecord(result.execution_comparison).ranked as unknown[])
    : [];
  const top = asRecord(ranked[0]);
  const topLine = top.strategy
    ? `${String(top.strategy)} on ${String(top.instrument ?? "—")}, composite ${String(top.composite_score ?? "—")}, forward E[R] ${String(top.expected_r_forward ?? "—")}.`
    : "No setup was ranked.";
  const confidence = getValue(briefing, ["confidence"]);
  const answer =
    decision === "no_trade"
      ? `The orchestrator returned no-trade. ${reason || "A gate stopped the run before a recommendation."}`
      : `The orchestrator marked this run ${decision}. ${topLine} This is a research output, not an instruction.`;

  return (
    <section className="result-section">
      <SectionHeading
        eyebrow="Client memo"
        title="SCQA from this run"
        detail="A reading of the stored result. It does not add a second opinion."
        action={
          confidence !== undefined ? (
            <Badge tone="blue">Evidence {percent(confidence)}</Badge>
          ) : null
        }
      />
      <dl className="memo-grid">
        <dt>Situation</dt>
        <dd>{situation}</dd>
        <dt>Complication</dt>
        <dd>
          {complications.length
            ? complications.join(" ")
            : String(risk.narrative ?? "No complication was recorded.")}
        </dd>
        <dt>Question</dt>
        <dd>{question}</dd>
        <dt>Answer</dt>
        <dd>
          {answer}
          {risk.vol_regime ? ` Vol regime: ${String(risk.vol_regime)}.` : ""}
        </dd>
      </dl>
    </section>
  );
}
