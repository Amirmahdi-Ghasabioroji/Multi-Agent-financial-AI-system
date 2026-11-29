"use client";

import {
  Badge,
  EmptyState,
  ErrorState,
  LoadingState,
  Metric,
  ModeBadge,
  PageHeader,
  Panel,
  SectionHeading,
  StatusBadge,
} from "@/components/ui";
import { api, errorMessage } from "@/lib/api";
import { compactNumber, jobLabel, shortDate } from "@/lib/format";
import type { AppConfig, Conversation, Health, Job } from "@/lib/types";
import {
  Activity,
  ArrowRight,
  BarChart3,
  BookOpen,
  BrainCircuit,
  BriefcaseBusiness,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Database,
  FileClock,
  GitBranch,
  Layers3,
  ShieldCheck,
  Sparkles,
  Target,
  Zap,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";

const agents: Array<{
  step: string;
  name: string;
  detail: string;
  href: string;
  icon: LucideIcon;
  input: string;
  output: string;
}> = [
  {
    step: "Stage 01",
    name: "Analyst",
    detail: "Retrieval-grounded evidence synthesis and confidence attribution.",
    href: "/agents/analyst",
    icon: BrainCircuit,
    input: "Query + evidence window",
    output: "MacroBriefing",
  },
  {
    step: "Stage 02",
    name: "Risk",
    detail: "Regime, volatility, correlation, concentration and sizing analysis.",
    href: "/agents/risk",
    icon: ShieldCheck,
    input: "Analyst packet + watchlist",
    output: "RiskSummary",
  },
  {
    step: "Stage 03",
    name: "Strategy",
    detail: "Macro bias, scored playbooks and setup suppression guardrails.",
    href: "/agents/strategy",
    icon: Target,
    input: "Evidence + risk constraints",
    output: "StrategyReport",
  },
  {
    step: "Stage 04",
    name: "Execution",
    detail: "Signal backtest replay, forward Monte Carlo and position sizing.",
    href: "/agents/execution",
    icon: Zap,
    input: "Candidate setups + risk",
    output: "TradeCard[] + MC",
  },
];

const personas: Array<{
  role: string;
  title: string;
  detail: string;
  href: string;
  cta: string;
  icon: LucideIcon;
  tone: "accent" | "teal" | "blue";
}> = [
  {
    role: "Market & Equity Analysts",
    title: "Evidence & citation synthesis",
    detail:
      "Audit FOMC minutes, SEC filings, and news with point-in-time date ceilings and claim-level citation chips.",
    href: "/workspace?lens=evidence",
    cta: "Open analyst framing →",
    icon: BookOpen,
    tone: "accent",
  },
  {
    role: "Strategy Consultants",
    title: "Executive SCQA & skeptic brief",
    detail:
      "Frame complex multi-agent runs into Situation-Complication-Question-Answer memos alongside deterministic caveats.",
    href: "/workspace?lens=memo",
    cta: "Open consultant framing →",
    icon: BriefcaseBusiness,
    tone: "blue",
  },
  {
    role: "Quants & Risk Managers",
    title: "Regime vol, backtest & Monte Carlo",
    detail:
      "Inspect cross-asset correlation matrices, playbook scores, historical signal replay, and 5,000-path barrier simulations.",
    href: "/workspace?lens=diagnostics",
    cta: "Open quant diagnostics →",
    icon: BarChart3,
    tone: "teal",
  },
];

export default function Home() {
  const [health, setHealth] = useState<Health>();
  const [config, setConfig] = useState<AppConfig>();
  const [jobs, setJobs] = useState<Job[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    const results = await Promise.allSettled([
      api.health(),
      api.config(),
      api.jobs(),
      api.conversations(),
    ]);
    if (results[0].status === "fulfilled") setHealth(results[0].value);
    if (results[1].status === "fulfilled") setConfig(results[1].value);
    if (results[2].status === "fulfilled") setJobs(results[2].value.items);
    if (results[3].status === "fulfilled")
      setConversations(results[3].value.items);
    const failures = results.filter((result) => result.status === "rejected");
    setError(
      failures.length === results.length
        ? errorMessage((failures[0] as PromiseRejectedResult).reason)
        : "",
    );
    setLoading(false);
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => void load(), 0);
    return () => window.clearTimeout(timer);
  }, [load]);

  const qdrant = health?.services?.qdrant ?? {};
  const ollama = health?.services?.ollama ?? {};
  const liveReady = qdrant.status === "ok" && ollama.status === "ok";
  const demo = config?.demo_mode ?? !liveReady;
  const documentCount = compactNumber(
    qdrant.count ?? health?.collection_count ?? health?.document_count,
  );

  return (
    <>
      <PageHeader
        eyebrow="Command centre"
        title="Financial research, orchestrated."
        description="Decision-support workstation built for analysts, consultants, and quants. Route macro and equity questions through four governed specialists with full auditability."
      >
        <ModeBadge demo={demo} />
        <Link href="/evaluation" className="button button-accent">
          <BarChart3 size={15} />
          Quant QA
        </Link>
        <Link href="/workspace" className="button button-primary">
          <Sparkles size={16} />
          New pipeline run
        </Link>
      </PageHeader>

      {error && <ErrorState message={error} retry={load} />}
      {loading && !health ? (
        <LoadingState label="Connecting to the MAFAS API…" />
      ) : (
        <>
          <div className="grid grid-4">
            <Metric
              label="API status"
              value={health?.status ?? (error ? "Offline" : "Unknown")}
              detail={health?.version ? `Version ${health.version}` : "Backend service"}
              icon={Activity}
              tone={health?.status === "ok" ? "teal" : "amber"}
            />
            <Metric
              label="Corpus records"
              value={documentCount}
              detail={
                health?.corpus_updated_at
                  ? `Fresh ${shortDate(health.corpus_updated_at)}`
                  : "Indexed SEC, FOMC & news chunks"
              }
              icon={Database}
              tone="accent"
            />
            <Metric
              label="Recent jobs"
              value={jobs.length}
              detail={`${jobs.filter((job) => job.status === "running").length} active now`}
              icon={Layers3}
            />
            <Metric
              label="Conversations"
              value={conversations.length}
              detail="Reusable research context"
              icon={GitBranch}
              tone="teal"
            />
          </div>

          <section className="content-section">
            <SectionHeading
              eyebrow="Role-tailored views"
              title="Start from your analytical lens"
              detail="Every pipeline run produces one governed packet that adapts to how you review markets."
            />
            <div className="grid grid-3">
              {personas.map((persona) => {
                const Icon = persona.icon;
                return (
                  <Link
                    href={persona.href}
                    className="persona-card"
                    key={persona.role}
                  >
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 10,
                      }}
                    >
                      <Badge tone={persona.tone}>{persona.role}</Badge>
                      <div
                        className={`agent-card-icon ${
                          persona.tone === "teal" ? "agent-card-icon-green" : ""
                        }`}
                      >
                        <Icon size={17} />
                      </div>
                    </div>
                    <h3>{persona.title}</h3>
                    <p>{persona.detail}</p>
                    <small>{persona.cta}</small>
                  </Link>
                );
              })}
            </div>
          </section>

          <div className="content-section grid grid-main">
            <Panel>
              <SectionHeading
                eyebrow="Run ledger"
                title="Recent jobs"
                detail="Latest orchestrated and specialist analyses"
                action={
                  <Link href="/history" className="link">
                    View history
                    <ArrowRight size={14} />
                  </Link>
                }
              />
              {jobs.length ? (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Research</th>
                        <th>Status</th>
                        <th>Created</th>
                        <th />
                      </tr>
                    </thead>
                    <tbody>
                      {jobs.slice(0, 6).map((job) => (
                        <tr key={job.id}>
                          <td>
                            <Link href={`/reports/${job.id}`}>
                              <strong>{jobLabel(job)}</strong>
                            </Link>
                            <div className="faint mono">{job.id.slice(0, 12)}</div>
                          </td>
                          <td>
                            <StatusBadge status={job.status} />
                          </td>
                          <td>{shortDate(job.created_at)}</td>
                          <td>
                            <Link
                              className="icon-button"
                              href={`/reports/${job.id}`}
                              aria-label={`Open ${jobLabel(job)}`}
                              title="Open executive report"
                            >
                              <ChevronRight size={16} />
                            </Link>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <EmptyState
                  title="No research runs yet"
                  detail="Start the pipeline to create the first traceable result."
                  action={
                    <Link href="/workspace" className="button button-primary button-small">
                      Launch workspace
                    </Link>
                  }
                />
              )}
            </Panel>

            <div className="stack">
              <Panel>
                <SectionHeading eyebrow="Quick launch" title="Choose a workflow" />
                <div className="stack">
                  <Link href="/workspace" className="launch-card">
                    <Badge tone="accent">Recommended</Badge>
                    <h3>Full pipeline</h3>
                    <p>
                      One query routed through analysis, risk, strategy and
                      execution with aggregate guardrails.
                    </p>
                    <ArrowRight size={17} style={{ marginTop: "auto", color: "var(--accent)" }} />
                  </Link>
                  <Link href="/evaluation" className="launch-card">
                    <Badge tone="teal">Quant QA</Badge>
                    <h3>Calibration & IR suite</h3>
                    <p>
                      Evaluate RAG recall, Monte Carlo Brier calibration, and strategy Sharpe vs baselines.
                    </p>
                    <ArrowRight size={17} style={{ marginTop: "auto", color: "var(--accent-deep)" }} />
                  </Link>
                </div>
              </Panel>
            </div>
          </div>

          <section className="content-section">
            <SectionHeading
              eyebrow="System architecture"
              title="Four specialists, one governed route"
              detail="Click any stage to open its standalone workbench. Structured outputs feed explicitly into the next stage."
            />
            <div className="architecture" aria-label="MAFAS agent pipeline">
              {agents.map((agent, index) => (
                <div style={{ display: "contents" }} key={agent.name}>
                  <Link href={agent.href} className="architecture-node">
                    <span className="architecture-step">{agent.step}</span>
                    <strong>{agent.name}</strong>
                    <small>{agent.input}</small>
                    <span className="architecture-output">→ {agent.output}</span>
                  </Link>
                  {index < agents.length - 1 && (
                    <div className="architecture-arrow" aria-hidden>
                      <ArrowRight size={16} />
                    </div>
                  )}
                </div>
              ))}
            </div>
          </section>

          <section className="content-section">
            <SectionHeading
              eyebrow="Specialist workbenches"
              title="Inspect or run agents independently"
            />
            <div className="grid grid-4">
              {agents.map((agent, idx) => {
                const Icon = agent.icon;
                return (
                  <Link href={agent.href} className="agent-card" key={agent.name}>
                    <div
                      className={`agent-card-icon ${
                        idx % 2 === 1 ? "agent-card-icon-green" : ""
                      }`}
                    >
                      <Icon size={18} />
                    </div>
                    <h3>{agent.name}</h3>
                    <p>{agent.detail}</p>
                    <small>Open workbench →</small>
                  </Link>
                );
              })}
            </div>
          </section>

          <section className="content-section grid grid-3">
            <Panel>
              <Badge tone="teal">
                <CheckCircle2 size={12} /> Traceable
              </Badge>
              <h3 style={{ marginTop: 14 }}>Source-aware analysis</h3>
              <p className="muted mt-1">
                Citation relevance and confidence components stay visible across every claim.
              </p>
            </Panel>
            <Panel>
              <Badge tone="accent">
                <Clock3 size={12} /> Asynchronous
              </Badge>
              <h3 style={{ marginTop: 14 }}>Live job telemetry</h3>
              <p className="muted mt-1">
                Stream stage events via SSE with automatic polling fallback.
              </p>
            </Panel>
            <Panel>
              <Badge tone="blue">
                <FileClock size={12} /> Reproducible
              </Badge>
              <h3 style={{ marginTop: 14 }}>Persistent research history</h3>
              <p className="muted mt-1">
                Reopen executive reports, export JSON/Markdown, and continue context.
              </p>
            </Panel>
          </section>
        </>
      )}
    </>
  );
}
