import React from "react";
import { ArrowRight } from "lucide-react";

export type CardTone = "green" | "amber" | "red" | "blue";

interface DecisionCardProps {
  kicker: string;
  badgeText: string;
  headline: string;
  summary: string;
  footer?: React.ReactNode;
  actionLabel?: string;
  onAction?: () => void;
  tone?: CardTone;
}

const TONE_MAP: Record<CardTone, { border: string; badge: string }> = {
  green: {
    border: "border-l-emerald-500",
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
  },
  amber: {
    border: "border-l-amber-500",
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/40",
  },
  red: {
    border: "border-l-rose-500",
    badge: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  },
  blue: {
    border: "border-l-sky-400",
    badge: "bg-sky-500/15 text-sky-300 border-sky-500/40",
  },
};

export const DecisionCard: React.FC<DecisionCardProps> = ({
  kicker,
  badgeText,
  headline,
  summary,
  footer,
  actionLabel,
  onAction,
  tone = "blue",
}) => {
  const t = TONE_MAP[tone];
  return (
    <section
      className={`rounded-2xl border border-slate-400/25 border-l-[5px] ${t.border} p-4 flex flex-col justify-between gap-2.5 min-h-[136px]`}
      style={{ backgroundColor: "var(--bg-card)" }}
    >
      <div>
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <span className="text-xs font-bold uppercase tracking-wider opacity-80">{kicker}</span>
          <span className={`px-2 py-0.5 rounded-full text-xs font-bold border ${t.badge}`}>
            {badgeText}
          </span>
        </div>
        <h2 className="text-lg font-bold leading-snug tracking-tight tabular-num">{headline}</h2>
        <p className="text-[15px] opacity-90 mt-1 tabular-num">{summary}</p>
      </div>
      {(footer || (actionLabel && onAction)) && (
        <div className="flex items-center justify-between gap-2 pt-1.5 border-t border-slate-400/15">
          <div className="flex flex-wrap items-center gap-1.5">{footer}</div>
          {actionLabel && onAction && (
            <button
              type="button"
              onClick={onAction}
              className="touch-target inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-semibold border border-slate-400/30 hover:border-orange-400 transition-colors cursor-pointer shrink-0"
            >
              <span>{actionLabel}</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}
    </section>
  );
};
