"use client";

import { api } from "@/lib/api";
import type { AppConfig, Health } from "@/lib/types";
import clsx from "clsx";
import {
  Activity,
  Bot,
  BrainCircuit,
  ChartNoAxesCombined,
  ChevronLeft,
  ChevronRight,
  CircleGauge,
  ClipboardCheck,
  Database,
  FileClock,
  Menu,
  Network,
  PanelLeft,
  Plus,
  Scale,
  ShieldCheck,
  Sparkles,
  Target,
  X,
  Zap,
  type LucideIcon,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";
import { NetworkBackdrop } from "@/components/network-backdrop";
import { ModeBadge, StatusBadge } from "@/components/ui";

const SIDEBAR_STORAGE_KEY = "mafas.sidebar.collapsed";

const primaryNav: Array<{ href: string; label: string; icon: LucideIcon }> = [
  { href: "/", label: "Overview", icon: CircleGauge },
  { href: "/workspace", label: "Pipeline workspace", icon: Sparkles },
];

const agentNav: Array<{
  href: string;
  label: string;
  step: string;
  icon: LucideIcon;
}> = [
  { href: "/agents/analyst", label: "Analyst", step: "01", icon: BrainCircuit },
  { href: "/agents/risk", label: "Risk", step: "02", icon: ShieldCheck },
  { href: "/agents/strategy", label: "Strategy", step: "03", icon: Target },
  { href: "/agents/execution", label: "Execution", step: "04", icon: Zap },
];

const utilityNav: Array<{ href: string; label: string; icon: LucideIcon }> = [
  { href: "/history", label: "Run history", icon: FileClock },
  { href: "/evaluation", label: "Evaluation reports", icon: ClipboardCheck },
  { href: "/data", label: "Data & corpus", icon: Database },
];

function resolveBreadcrumb(pathname: string): {
  group: string;
  groupHref: string;
  current: string;
} {
  if (pathname === "/") {
    return { group: "Command centre", groupHref: "/", current: "Overview" };
  }
  if (pathname.startsWith("/workspace")) {
    return {
      group: "Command centre",
      groupHref: "/",
      current: "Pipeline workspace",
    };
  }
  if (pathname.startsWith("/agents/analyst")) {
    return { group: "Specialists", groupHref: "/", current: "01 · Analyst workbench" };
  }
  if (pathname.startsWith("/agents/risk")) {
    return { group: "Specialists", groupHref: "/", current: "02 · Risk workbench" };
  }
  if (pathname.startsWith("/agents/strategy")) {
    return {
      group: "Specialists",
      groupHref: "/",
      current: "03 · Strategy workbench",
    };
  }
  if (pathname.startsWith("/agents/execution")) {
    return {
      group: "Specialists",
      groupHref: "/",
      current: "04 · Execution workbench",
    };
  }
  if (pathname.startsWith("/history")) {
    return { group: "Operations", groupHref: "/", current: "Run history" };
  }
  if (pathname.startsWith("/evaluation")) {
    return {
      group: "Operations",
      groupHref: "/",
      current: "Evaluation reports",
    };
  }
  if (pathname.startsWith("/data")) {
    return { group: "Operations", groupHref: "/", current: "Data & corpus" };
  }
  if (pathname.startsWith("/runs/")) {
    return {
      group: "Run history",
      groupHref: "/history",
      current: "Live run monitor",
    };
  }
  if (pathname.startsWith("/reports/")) {
    return {
      group: "Run history",
      groupHref: "/history",
      current: "Executive report",
    };
  }
  return {
    group: "MAFAS",
    groupHref: "/",
    current: "Research workstation",
  };
}

function NavItem({
  href,
  label,
  step,
  icon: Icon,
  collapsed,
  onClick,
}: {
  href: string;
  label: string;
  step?: string;
  icon: LucideIcon;
  collapsed: boolean;
  onClick: () => void;
}) {
  const pathname = usePathname();
  const active =
    href === "/" ? pathname === href : pathname === href || pathname.startsWith(`${href}/`);
  return (
    <Link
      href={href}
      onClick={onClick}
      className={clsx("nav-item", active && "nav-item-active")}
      aria-current={active ? "page" : undefined}
      title={collapsed ? (step ? `${step} · ${label}` : label) : undefined}
    >
      <Icon size={18} strokeWidth={1.85} aria-hidden />
      {!collapsed && <span className="nav-item-label">{label}</span>}
      {!collapsed && step && <span className="nav-step">{step}</span>}
    </Link>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [collapsed, setCollapsed] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [health, setHealth] = useState<Health>();
  const [config, setConfig] = useState<AppConfig>();
  const [reachable, setReachable] = useState<boolean>();

  useEffect(() => {
    const timer = window.setTimeout(() => {
      try {
        if (window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1") {
          setCollapsed(true);
        }
      } catch {
        // Ignore storage access errors in restricted environments.
      }
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  const toggleCollapsed = () => {
    setCollapsed((current) => {
      const next = !current;
      try {
        window.localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? "1" : "0");
      } catch {
        // Ignore storage write errors.
      }
      return next;
    });
  };

  useEffect(() => {
    let active = true;
    const load = async () => {
      const [healthResult, configResult] = await Promise.allSettled([
        api.health(),
        api.config(),
      ]);
      if (!active) return;
      if (healthResult.status === "fulfilled") {
        setHealth(healthResult.value);
        setReachable(true);
      } else {
        setReachable(false);
      }
      if (configResult.status === "fulfilled") setConfig(configResult.value);
    };
    void load();
    const interval = window.setInterval(load, 30_000);
    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const isDemo =
    config?.demo_mode ?? health?.mode?.toLowerCase() !== "live";
  const crumb = resolveBreadcrumb(pathname);
  const onWorkspace = pathname.startsWith("/workspace");

  return (
    <div className="app-shell">
      <NetworkBackdrop />
      {mobileOpen && (
        <button
          className="sidebar-backdrop"
          aria-label="Close navigation"
          onClick={() => setMobileOpen(false)}
        />
      )}
      <aside
        className={clsx(
          "sidebar",
          collapsed && "sidebar-collapsed",
          mobileOpen && "sidebar-mobile-open",
        )}
        aria-label="Primary navigation"
      >
        <div className="brand">
          <Link
            href="/"
            className="brand-mark"
            aria-label="MAFAS Home"
            onClick={() => setMobileOpen(false)}
          >
            <ChartNoAxesCombined size={22} />
          </Link>
          {!collapsed && (
            <div>
              <strong>
                mafas<em>.ai</em>
              </strong>
              <span>Research desk</span>
            </div>
          )}
          <button
            className="icon-button mobile-close"
            onClick={() => setMobileOpen(false)}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <nav className="nav-groups">
          <div className="nav-group">
            {!collapsed && <p>Command centre</p>}
            {primaryNav.map((item) => (
              <NavItem
                {...item}
                collapsed={collapsed}
                key={item.href}
                onClick={() => setMobileOpen(false)}
              />
            ))}
          </div>
          <div className="nav-group">
            {!collapsed && <p>Specialist pipeline</p>}
            {agentNav.map((item) => (
              <NavItem
                {...item}
                collapsed={collapsed}
                key={item.href}
                onClick={() => setMobileOpen(false)}
              />
            ))}
          </div>
          <div className="nav-group">
            {!collapsed && <p>Operations & QA</p>}
            {utilityNav.map((item) => (
              <NavItem
                {...item}
                collapsed={collapsed}
                key={item.href}
                onClick={() => setMobileOpen(false)}
              />
            ))}
          </div>
        </nav>

        <div className="sidebar-footer">
          {!collapsed && (
            <div className="sidebar-system">
              <Network size={16} aria-hidden />
              <div>
                <span>Governed 4-stage route</span>
                <small>Analyst → Risk → Strategy → Exec</small>
              </div>
            </div>
          )}
          <button
            className="collapse-button"
            onClick={toggleCollapsed}
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            {collapsed ? <PanelLeft size={18} /> : <ChevronLeft size={18} />}
            {!collapsed && <span>Collapse rail</span>}
          </button>
        </div>
      </aside>

      <div className="app-column">
        <header className="topbar">
          <button
            className="icon-button mobile-menu"
            onClick={() => setMobileOpen(true)}
            aria-label="Open navigation"
          >
            <Menu size={20} />
          </button>
          <div className="topbar-title">
            <Activity size={16} aria-hidden />
            <nav className="breadcrumbs" aria-label="Breadcrumb">
              <Link href={crumb.groupHref} className="breadcrumb-root">
                {crumb.group}
              </Link>
              <ChevronRight size={13} className="breadcrumb-sep" aria-hidden />
              <span className="breadcrumb-current">{crumb.current}</span>
            </nav>
          </div>
          <div className="topbar-status" aria-label="System status">
            <ModeBadge demo={isDemo} />
            <StatusBadge
              status={
                reachable === undefined
                  ? "Checking"
                  : reachable
                    ? health?.status ?? "Online"
                    : "Offline"
              }
            />
            {!onWorkspace && (
              <Link
                href="/workspace"
                className="button button-primary button-small"
              >
                <Plus size={14} aria-hidden />
                New analysis
              </Link>
            )}
          </div>
        </header>

        <main className="main-content" key={pathname}>
          {children}
        </main>
        <footer className="disclaimer">
          <Scale size={15} aria-hidden />
          <span>
            Research and simulation only. Outputs are probabilistic, may be
            incomplete, and are not financial advice or a trading instruction.
          </span>
          <Bot size={15} aria-hidden />
        </footer>
      </div>
    </div>
  );
}
