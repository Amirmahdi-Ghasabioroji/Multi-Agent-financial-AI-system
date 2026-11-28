export type ReadingLens = "decision" | "evidence" | "diagnostics" | "memo";

export type ResultSection =
  | "decision"
  | "skeptic"
  | "memo"
  | "analyst"
  | "risk"
  | "strategy"
  | "execution";

export interface ReadingPrefs {
  lens: ReadingLens;
  fullPacket: boolean;
  showCaveats: boolean;
  showRoute: boolean;
  showSuppressed: boolean;
  showCitations: boolean;
}

export const READING_STORAGE_KEY = "mafas.reading";

export const DEFAULT_READING: ReadingPrefs = {
  lens: "decision",
  fullPacket: true,
  showCaveats: true,
  showRoute: true,
  showSuppressed: true,
  showCitations: true,
};

const LENS_SECTIONS: Record<ReadingLens, ResultSection[]> = {
  decision: ["decision", "skeptic", "memo", "execution"],
  evidence: ["analyst", "skeptic"],
  diagnostics: ["skeptic", "risk", "strategy", "execution"],
  memo: ["memo", "skeptic", "decision"],
};

const ALL_SECTIONS: ResultSection[] = [
  "decision",
  "skeptic",
  "memo",
  "analyst",
  "risk",
  "strategy",
  "execution",
];

export const LENS_OPTIONS: Array<{ id: ReadingLens; label: string; detail: string }> = [
  {
    id: "decision",
    label: "Decision desk",
    detail: "Conclusion, skeptic, memo, and the simulated setups.",
  },
  {
    id: "evidence",
    label: "Evidence",
    detail: "Sourced briefing and claims that lack a citation.",
  },
  {
    id: "diagnostics",
    label: "Diagnostics",
    detail: "Risk, playbooks, backtest, and the two simulation clocks.",
  },
  {
    id: "memo",
    label: "Client memo",
    detail: "Situation, complication, question, and answer.",
  },
];

export function loadReadingPrefs(): ReadingPrefs {
  if (typeof window === "undefined") return DEFAULT_READING;
  try {
    const raw = window.localStorage.getItem(READING_STORAGE_KEY);
    if (!raw) return DEFAULT_READING;
    const parsed = JSON.parse(raw) as Partial<ReadingPrefs>;
    const lens = LENS_OPTIONS.some((item) => item.id === parsed.lens)
      ? parsed.lens
      : DEFAULT_READING.lens;
    return { ...DEFAULT_READING, ...parsed, lens: lens ?? DEFAULT_READING.lens };
  } catch {
    return DEFAULT_READING;
  }
}

export function saveReadingPrefs(prefs: ReadingPrefs): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(READING_STORAGE_KEY, JSON.stringify(prefs));
}

export function sectionOrder(prefs: ReadingPrefs): ResultSection[] {
  const preferred = LENS_SECTIONS[prefs.lens];
  const ordered = prefs.fullPacket
    ? [...preferred, ...ALL_SECTIONS.filter((section) => !preferred.includes(section))]
    : preferred;
  return ordered.filter((section) => section !== "skeptic" || prefs.showCaveats);
}
