import React, { useState } from "react";
import type { GmTab } from "../../api/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { RosterStressTest } from "./RosterStressTest";
import { SpecialistFinder } from "./SpecialistFinder";
import { TradeSwapSimulator } from "./TradeSwapSimulator";

interface GmWorkspaceProps {
  seasons: string[];
  teamsBySeason: Record<string, string[]>;
}

export const GmWorkspace: React.FC<GmWorkspaceProps> = ({ seasons, teamsBySeason }) => {
  const { gmTab, setGmTab } = useWorkbenchStore();
  const [season, setSeason] = useState(seasons.includes("2026-27") ? "2026-27" : (seasons[0] ?? "2025-26"));
  const teams = teamsBySeason[season] ?? [];

  const tabs: Array<{ id: GmTab; label: string }> = [
    { id: "stress", label: "1. Closing-5 Roster Stress Test" },
    { id: "trade", label: "2. Trade & FA Fit Simulator" },
    { id: "specialists", label: "3. Undervalued Specialist Finder" },
  ];

  return (
    <main className="workbench-cq max-w-[1440px] mx-auto px-4 py-4 space-y-5 safe-bottom-pad">
      <div className="rounded-2xl border border-slate-400/20 p-4 flex flex-wrap items-center justify-between gap-3" style={{ backgroundColor: "var(--bg-card)" }}>
        <div>
          <h2 className="text-lg font-bold">Front Office War Room</h2>
          <p className="text-xs opacity-80">
            Evaluate whether a roster survives April–June playoffs: closing guardrails, H2H hunting risk, and trade upgrades.
          </p>
        </div>
        <div>
          <label className="block text-[11px] font-bold uppercase opacity-75 mb-1">Roster Season</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)} className="touch-target rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-surface)" }}>
            {["2026-27", "2025-26"].filter((s) => seasons.includes(s)).map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>
      </div>

      <div className="flex flex-wrap gap-2" role="tablist">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setGmTab(t.id)}
            className={`touch-target px-3.5 py-2 rounded-xl text-sm font-semibold border cursor-pointer ${
              gmTab === t.id ? "bg-orange-500 text-slate-950 border-orange-400" : "border-slate-400/30 opacity-85"
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {gmTab === "stress" && <RosterStressTest teams={teams} season={season} />}
      {gmTab === "trade" && <TradeSwapSimulator teams={teams} season={season} />}
      {gmTab === "specialists" && <SpecialistFinder teams={teams} season={season} />}
    </main>
  );
};
