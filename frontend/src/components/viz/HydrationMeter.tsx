import React from "react";
import type { HydrationTier } from "../../api/types";

interface HydrationMeterProps {
  score: number;
  tier: HydrationTier;
}

const TIER_STYLES: Record<HydrationTier, { label: string; icon: string; bar: string; text: string }> = {
  PEAK: { label: "PEAK", icon: "●", bar: "#22c55e", text: "text-emerald-400 border-emerald-500/40 bg-emerald-500/10" },
  NORMAL: { label: "OK", icon: "◐", bar: "#38bdf8", text: "text-sky-400 border-sky-500/40 bg-sky-500/10" },
  FATIGUED: { label: "WARN", icon: "▲", bar: "#f59e0b", text: "text-amber-400 border-amber-500/40 bg-amber-500/10" },
  REDLINE: { label: "RED", icon: "■", bar: "#ef4444", text: "text-rose-400 border-rose-500/40 bg-rose-500/10" },
};

export const HydrationMeter: React.FC<HydrationMeterProps> = ({ score, tier }) => {
  const s = TIER_STYLES[tier] ?? TIER_STYLES.NORMAL;
  const pct = Math.max(0, Math.min(100, score));
  return (
    <div className="flex flex-col gap-1 min-w-[104px]">
      <div className="flex items-center justify-between gap-2">
        <span className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-xs font-bold border ${s.text}`}>
          <span aria-hidden="true">{s.icon}</span>
          <span>{s.label}</span>
        </span>
        <span className="tabular-num text-sm font-bold">{score.toFixed(0)}</span>
      </div>
      <div className="h-1.5 w-full rounded-full bg-slate-700/60 overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-200"
          style={{ width: `${pct}%`, backgroundColor: s.bar }}
        />
      </div>
    </div>
  );
};
