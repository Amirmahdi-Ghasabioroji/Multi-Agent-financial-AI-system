"use client";

import { ReadingControls } from "@/components/decision-desk";
import { EvidenceWindow } from "@/components/evidence-window";
import {
  Badge,
  ErrorState,
  Field,
  PageHeader,
  Panel,
  SectionHeading,
} from "@/components/ui";
import { api, errorMessage } from "@/lib/api";
import {
  DEFAULT_READING,
  LENS_OPTIONS,
  loadReadingPrefs,
  saveReadingPrefs,
  type ReadingLens,
  type ReadingPrefs,
} from "@/lib/reading";
import type { Conversation, RunRequest } from "@/lib/types";
import {
  BrainCircuit,
  Database,
  GitBranch,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Target,
  X,
  Zap,
} from "lucide-react";
import { useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";

const TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "SPY", "QQQ"];

const BRIEF_PRESETS: Array<{
  role: string;
  title: string;
  query: string;
  tickers: string[];
  lookback: number;
  lens: ReadingLens;
}> = [
  {
    role: "Analyst preset",
    title: "Fed rate path & disinflation",
    query:
      "Assess FOMC minutes and macro evidence on inflation persistence, policy restrictiveness, and rate-cut timing over the next two quarters.",
    tickers: ["SPY", "QQQ", "MSFT"],
    lookback: 180,
    lens: "evidence",
  },
  {
    role: "Consultant preset",
    title: "AI capex & margin thesis",
    query:
      "Evaluate the evidence for operating margin durability and AI infrastructure demand at NVIDIA and hyperscale peers, highlighting key downside risks.",
    tickers: ["NVDA", "MSFT", "AMZN"],
    lookback: 90,
    lens: "memo",
  },
  {
    role: "Quant preset",
    title: "Cross-asset vol & playbook test",
    query:
      "Examine current volatility regime, pairwise correlation concentration, and risk-adjusted swing playbooks across mega-cap tech and index benchmarks.",
    tickers: ["NVDA", "AAPL", "GOOGL", "SPY"],
    lookback: 365,
    lens: "diagnostics",
  },
];

export default function PipelineWorkspace() {
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [tickers, setTickers] = useState<string[]>(["AAPL"]);
  const [customTicker, setCustomTicker] = useState("");
  const [lookback, setLookback] = useState(90);
  const [useLlm, setUseLlm] = useState(true);
  const [demo, setDemo] = useState(true);
  const [dateAfter, setDateAfter] = useState("");
  const [dateBefore, setDateBefore] = useState("");
  const [docType, setDocType] = useState("");
  const [reading, setReading] = useState<ReadingPrefs>(DEFAULT_READING);
  const [contextMode, setContextMode] = useState<"one-shot" | "existing" | "new">(
    "one-shot",
  );
  const [conversationId, setConversationId] = useState("");
  const [conversationTitle, setConversationTitle] = useState("");
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    const timer = window.setTimeout(() => {
      const params = new URLSearchParams(window.location.search);
      const requestedConversation = params.get("conversation");
      if (requestedConversation) {
        setContextMode("existing");
        setConversationId(requestedConversation);
      }
      const saved = loadReadingPrefs();
      const requestedLens = params.get("lens");
      if (
        requestedLens &&
        LENS_OPTIONS.some((item) => item.id === requestedLens)
      ) {
        const updated = { ...saved, lens: requestedLens as ReadingLens };
        setReading(updated);
        saveReadingPrefs(updated);
      } else {
        setReading(saved);
      }
      api
        .conversations()
        .then((response) => {
          if (active) setConversations(response.items);
        })
        .catch(() => {
          if (active) setConversations([]);
        });
    }, 0);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, []);

  const visibleTickers = useMemo(
    () => Array.from(new Set([...TICKERS, ...tickers])),
    [tickers],
  );

  const toggleTicker = (ticker: string) => {
    setTickers((current) =>
      current.includes(ticker)
        ? current.filter((item) => item !== ticker)
        : [...current, ticker],
    );
  };

  const addCustomTicker = () => {
    const ticker = customTicker
      .trim()
      .toUpperCase()
      .replace(/[^A-Z0-9./_-]/g, "");
    if (ticker && !tickers.includes(ticker)) {
      setTickers((items) => [...items, ticker]);
    }
    setCustomTicker("");
  };

  const applyPreset = (preset: (typeof BRIEF_PRESETS)[number]) => {
    setQuery(preset.query);
    setTickers(preset.tickers);
    setLookback(preset.lookback);
    const nextReading: ReadingPrefs = { ...reading, lens: preset.lens };
    setReading(nextReading);
    saveReadingPrefs(nextReading);
    setError("");
  };

  const executeSubmit = async () => {
    if (submitting) return;
    if (!query.trim()) {
      setError("Describe the financial research question before starting.");
      return;
    }
    if (!tickers.length) {
      setError("Select at least one ticker or instrument.");
      return;
    }
    if (contextMode === "existing" && !conversationId) {
      setError("Choose an existing conversation.");
      return;
    }

    setSubmitting(true);
    setError("");
    try {
      let activeConversationId =
        contextMode === "existing" ? conversationId : undefined;
      if (contextMode === "new") {
        const conversation = await api.createConversation(
          conversationTitle.trim() || query.trim().slice(0, 80),
        );
        activeConversationId = conversation.id;
        setConversationId(conversation.id);
        setContextMode("existing");
        setConversations((current) => [conversation, ...current]);
      }
      const payload: RunRequest = {
        query: query.trim(),
        tickers,
        lookback_days: lookback,
        use_llm: useLlm,
        demo_mode: demo,
        ...(dateAfter ? { date_after: dateAfter } : {}),
        ...(dateBefore ? { date_before: dateBefore } : {}),
        ...(docType ? { doc_type: docType } : {}),
        ...(activeConversationId
          ? { conversation_id: activeConversationId }
          : {}),
      };
      const created = await api.run("pipeline", payload);
      router.push(`/runs/${created.id}`);
    } catch (requestError) {
      setError(errorMessage(requestError));
    } finally {
      setSubmitting(false);
    }
  };

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    await executeSubmit();
  };

  const activeLensLabel =
    LENS_OPTIONS.find((item) => item.id === reading.lens)?.label ?? "Decision desk";

  return (
    <>
      <PageHeader
        eyebrow="Orchestrated workflow"
        title="Pipeline workspace"
        description="Set the evidence window, choose how you want the result framed, and follow the hand-off through the four specialists. The skeptic is computed deterministically from that result."
      >
        <Badge tone={demo ? "amber" : "teal"}>
          {demo ? "Demo / frozen inputs" : "Live data requested"}
        </Badge>
      </PageHeader>

      <div className="grid grid-main">
        <form className="stack" onSubmit={submit}>
          <Panel>
            <SectionHeading
              eyebrow="Quick templates"
              title="Research brief"
              detail="Pick a role preset to populate a structured brief, or write your own below."
              action={<Sparkles size={17} style={{ color: "var(--accent)" }} />}
            />
            <div className="preset-grid" style={{ marginBottom: 18 }}>
              {BRIEF_PRESETS.map((preset) => (
                <button
                  type="button"
                  key={preset.title}
                  className="preset-button"
                  onClick={() => applyPreset(preset)}
                >
                  <span>{preset.role}</span>
                  <strong>{preset.title}</strong>
                  <small>
                    {preset.tickers.join(", ")} · {preset.lookback}d lookback
                  </small>
                </button>
              ))}
            </div>

            <div className="stack">
              <Field
                label="Research query"
                hint="Ask for evidence, conditions and risks—not a buy/sell instruction. Tip: press Ctrl+Enter to start."
              >
                <textarea
                  className="textarea"
                  aria-label="Research query"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
                      event.preventDefault();
                      void executeSubmit();
                    }
                  }}
                  placeholder="Assess the evidence for margin expansion at NVIDIA over the next two reported quarters, including material downside risks."
                  required
                />
              </Field>
              <Field
                label={`Ticker universe (${tickers.length} selected)`}
                hint="Click chips to toggle instruments, or add custom symbols and pairs (e.g. AAPL/MSFT)."
              >
                <div className="chips" aria-label="Ticker selection">
                  {visibleTickers.map((ticker) => {
                    const selected = tickers.includes(ticker);
                    const isCustom = !TICKERS.includes(ticker);
                    return (
                      <button
                        className={`chip chip-green ${selected ? "chip-active" : ""}`}
                        type="button"
                        onClick={() => toggleTicker(ticker)}
                        aria-pressed={selected}
                        key={ticker}
                      >
                        {ticker}
                        {isCustom && selected && <X size={12} aria-hidden />}
                      </button>
                    );
                  })}
                </div>
              </Field>
              <div className="inline-actions">
                <input
                  className="input"
                  style={{ maxWidth: 220 }}
                  value={customTicker}
                  onChange={(event) => setCustomTicker(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      addCustomTicker();
                    }
                  }}
                  placeholder="Add ticker (e.g. TSLA, JPM)"
                  aria-label="Custom ticker"
                />
                <button
                  type="button"
                  className="button button-secondary"
                  onClick={addCustomTicker}
                >
                  Add
                </button>
              </div>
            </div>
          </Panel>

          <Panel>
            <EvidenceWindow
              dateAfter={dateAfter}
              dateBefore={dateBefore}
              docType={docType}
              onDateAfter={setDateAfter}
              onDateBefore={setDateBefore}
              onDocType={setDocType}
            />
          </Panel>

          <Panel>
            <ReadingControls
              framed={false}
              prefs={reading}
              onChange={(next) => {
                setReading(next);
                saveReadingPrefs(next);
              }}
            />
          </Panel>

          <Panel>
            <SectionHeading
              eyebrow="Context"
              title="Conversation memory"
              detail="Keep the run isolated or attach it to reusable research context."
            />
            <div className="chips" role="group" aria-label="Conversation mode">
              {(["one-shot", "existing", "new"] as const).map((mode) => (
                <button
                  className={`chip ${contextMode === mode ? "chip-active" : ""}`}
                  type="button"
                  onClick={() => setContextMode(mode)}
                  aria-pressed={contextMode === mode}
                  key={mode}
                >
                  {mode === "one-shot"
                    ? "One-shot"
                    : mode === "existing"
                      ? "Continue conversation"
                      : "New conversation"}
                </button>
              ))}
            </div>
            {contextMode === "existing" && (
              <div style={{ marginTop: 12 }}>
                <Field label="Conversation">
                  <select
                    className="select"
                    value={conversationId}
                    onChange={(event) => setConversationId(event.target.value)}
                  >
                    <option value="">Select research context…</option>
                    {conversations.map((conversation) => (
                      <option value={conversation.id} key={conversation.id}>
                        {conversation.title ?? conversation.id}
                      </option>
                    ))}
                  </select>
                </Field>
              </div>
            )}
            {contextMode === "new" && (
              <div style={{ marginTop: 12 }}>
                <Field
                  label="Conversation title"
                  hint="Optional—MAFAS may infer one from the query."
                >
                  <input
                    className="input"
                    value={conversationTitle}
                    onChange={(event) => setConversationTitle(event.target.value)}
                    placeholder="Semiconductor margin watch"
                  />
                </Field>
              </div>
            )}
          </Panel>

          <Panel>
            <SectionHeading eyebrow="Runtime" title="Run controls" />
            <div className="grid grid-3">
              <Field label="Lookback window">
                <select
                  className="select"
                  value={lookback}
                  onChange={(event) => setLookback(Number(event.target.value))}
                >
                  <option value={30}>30 days</option>
                  <option value={90}>90 days</option>
                  <option value={180}>180 days</option>
                  <option value={365}>1 year</option>
                  <option value={730}>2 years</option>
                </select>
              </Field>
              <label className="toggle-line" style={{ alignSelf: "end" }}>
                <span>LLM synthesis</span>
                <input
                  type="checkbox"
                  className="toggle"
                  checked={useLlm}
                  onChange={(event) => setUseLlm(event.target.checked)}
                />
              </label>
              <label className="toggle-line" style={{ alignSelf: "end" }}>
                <span>Demo / frozen data</span>
                <input
                  type="checkbox"
                  className="toggle"
                  checked={demo}
                  onChange={(event) => setDemo(event.target.checked)}
                />
              </label>
            </div>
            {error && (
              <div style={{ marginTop: 14 }}>
                <ErrorState message={error} />
              </div>
            )}
            <div className="button-row" style={{ marginTop: 18 }}>
              <button className="button button-primary" disabled={submitting}>
                <Play size={16} />
                {submitting ? "Starting pipeline…" : "Start full pipeline"}
              </button>
              <button
                className="button button-secondary"
                type="button"
                onClick={() => {
                  setQuery("");
                  setTickers(["AAPL"]);
                  setDateAfter("");
                  setDateBefore("");
                  setDocType("");
                  setError("");
                }}
              >
                <RotateCcw size={15} />
                Reset
              </button>
            </div>
          </Panel>
        </form>

        <aside className="stack sticky-aside">
          <Panel>
            <SectionHeading
              eyebrow="Run blueprint"
              title="Configuration summary"
              detail="Live preview of parameters before execution."
            />
            <ul className="blueprint-list">
              <li>
                <span>Universe</span>
                <strong className="mono">
                  {tickers.length ? tickers.join(", ") : "None"}
                </strong>
              </li>
              <li>
                <span>Lookback</span>
                <strong className="mono">{lookback} days</strong>
              </li>
              <li>
                <span>Reading lens</span>
                <strong>{activeLensLabel}</strong>
              </li>
              <li>
                <span>Data mode</span>
                <strong>{demo ? "Demo / frozen" : "Live providers"}</strong>
              </li>
              <li>
                <span>Evidence filter</span>
                <strong>
                  {dateAfter || dateBefore || docType
                    ? [
                        dateAfter ? `from ${dateAfter}` : "",
                        dateBefore ? `as of ${dateBefore}` : "",
                        docType || "",
                      ]
                        .filter(Boolean)
                        .join(" · ")
                    : "Unbounded corpus"}
                </strong>
              </li>
            </ul>
          </Panel>

          <Panel>
            <SectionHeading eyebrow="Route preview" title="Agent hand-offs" />
            <div className="timeline">
              {[
                [BrainCircuit, "01 · Analyst", "Evidence and confidence"],
                [ShieldCheck, "02 · Risk", "Regime and constraints"],
                [Target, "03 · Strategy", "Scored playbooks"],
                [Zap, "04 · Execution", "Backtest, MC & verdict"],
              ].map(([Icon, title, detail]) => {
                const StageIcon = Icon as typeof BrainCircuit;
                return (
                  <div className="timeline-item" key={String(title)}>
                    <div className="timeline-dot">
                      <StageIcon size={15} />
                    </div>
                    <strong>{String(title)}</strong>
                    <span>{String(detail)}</span>
                  </div>
                );
              })}
            </div>
          </Panel>

          <div className="callout callout-amber">
            <Database size={20} />
            <div>
              <strong>{demo ? "Frozen dataset selected" : "Live mode requested"}</strong>
              <p>
                {demo
                  ? "Useful for repeatable evaluation. Dates and market values may be historical."
                  : "Live labels indicate requested data mode, not guaranteed source freshness. Check citations and timestamps."}
              </p>
            </div>
          </div>

          <div className="callout">
            <GitBranch size={20} />
            <div>
              <strong>Conversation-aware research</strong>
              <p>
                Reusing context improves continuity across follow-up queries, while
                each run re-verifies market and corpus guardrails.
              </p>
            </div>
          </div>
        </aside>
      </div>
    </>
  );
}
