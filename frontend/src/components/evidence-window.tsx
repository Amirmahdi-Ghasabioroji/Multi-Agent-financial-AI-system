"use client";

import { Field, SectionHeading } from "@/components/ui";

const DOC_TYPES = [
  { id: "", label: "All document types" },
  { id: "fomc_minutes", label: "FOMC minutes" },
  { id: "sec_filing", label: "SEC filings" },
  { id: "news_article", label: "News" },
];

export function EvidenceWindow({
  dateAfter,
  dateBefore,
  docType,
  onDateAfter,
  onDateBefore,
  onDocType,
}: {
  dateAfter: string;
  dateBefore: string;
  docType: string;
  onDateAfter: (value: string) => void;
  onDateBefore: (value: string) => void;
  onDocType: (value: string) => void;
}) {
  return (
    <>
      <SectionHeading
        eyebrow="Evidence window"
        title="What the analyst is allowed to see"
        detail="An as-of date hides anything dated later, including a filing that did not exist yet. Undated chunks are excluded once a bound is set."
      />
      <div className="grid grid-3">
        <Field label="Evidence from" hint="Optional lower bound.">
          <input
            className="input"
            type="date"
            value={dateAfter}
            max={dateBefore || undefined}
            onChange={(event) => onDateAfter(event.target.value)}
          />
        </Field>
        <Field label="As of" hint="Optional ceiling. This is the point-in-time date.">
          <input
            className="input"
            type="date"
            value={dateBefore}
            min={dateAfter || undefined}
            onChange={(event) => onDateBefore(event.target.value)}
          />
        </Field>
        <Field label="Document type">
          <select
            className="select"
            value={docType}
            onChange={(event) => onDocType(event.target.value)}
          >
            {DOC_TYPES.map((item) => (
              <option value={item.id} key={item.id || "all"}>
                {item.label}
              </option>
            ))}
          </select>
        </Field>
      </div>
    </>
  );
}
