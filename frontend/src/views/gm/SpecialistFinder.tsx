import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { GmSpecialistRow } from "../../api/types";

interface SpecialistFinderProps {
  teams: string[];
  season: string;
}

export const SpecialistFinder: React.FC<SpecialistFinderProps> = ({ teams, season }) => {
  const [category, setCategory] = useState<"ALL" | "STAMINA_WORKHORSES" | "LENGTH_OUTLIERS" | "CLOSING_3D_FT">("ALL");
  const [excludeTeam, setExcludeTeam] = useState<string>("None");
  const [minMpg, setMinMpg] = useState(14);
  const [maxMpg, setMaxMpg] = useState(30);
  const [showPeerCols, setShowPeerCols] = useState(false);

  const { data } = useQuery({
    queryKey: ["gmSpecialists", season, category, excludeTeam, minMpg, maxMpg],
    queryFn: () => {
      const exParam = excludeTeam === "None" ? "" : `&exclude_team=${encodeURIComponent(excludeTeam)}`;
      return api.get<{ items: GmSpecialistRow[] }>(
        `/api/gm/specialists?season_year=${encodeURIComponent(season)}&category=${category}${exParam}&min_mpg=${minMpg}&max_mpg=${maxMpg}&top_n=25`
      );
    },
  });

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 items-end">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Specialist Archetype</label>
          <select value={category} onChange={(e) => setCategory(e.target.value as typeof category)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            <option value="ALL">All-Around Gems</option>
            <option value="STAMINA_WORKHORSES">Stamina Workhorses</option>
            <option value="LENGTH_OUTLIERS">Length-for-Archetype Outliers</option>
            <option value="CLOSING_3D_FT">Un-Hackable Closing 3&amp;D</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Exclude Team</label>
          <select value={excludeTeam} onChange={(e) => setExcludeTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            <option value="None">None (League-Wide)</option>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Min MPG: {minMpg}</label>
          <input type="range" className="sideline-range" min={8} max={24} step={1} value={minMpg} onChange={(e) => setMinMpg(Number(e.target.value))} />
        </div>

        <div className="flex items-center justify-between gap-2">
          <div className="flex-1">
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Max MPG: {maxMpg}</label>
            <input type="range" className="sideline-range" min={22} max={38} step={1} value={maxMpg} onChange={(e) => setMaxMpg(Number(e.target.value))} />
          </div>
          <button
            type="button"
            onClick={() => setShowPeerCols((v) => !v)}
            className="touch-target px-3 py-2 rounded-xl text-xs font-bold border border-slate-400/30 cursor-pointer shrink-0"
          >
            {showPeerCols ? "Hide Peer Δ" : "Peer Δ Cols"}
          </button>
        </div>
      </div>

      <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 uppercase opacity-75">
                <th className="py-2 pr-3">Player</th>
                <th className="py-2 pr-3">MPG</th>
                <th className="py-2 pr-3">NetRtg</th>
                <th className="py-2 pr-3">Resilience</th>
                <th className="py-2 pr-3">Clutch FT%</th>
                <th className="py-2 pr-3">Hunt Risk</th>
                {showPeerCols && (
                  <>
                    <th className="py-2 pr-3">Ht</th>
                    <th className="py-2 pr-3">Ht Δ</th>
                    <th className="py-2 pr-3">WS Δ</th>
                    <th className="py-2">Spd Δ</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {(data?.items ?? []).map((r) => (
                <tr key={r.playerId} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-2 pr-3 font-semibold">
                    {r.playerName} <span className="opacity-70 text-xs">({r.teamTricode} · {r.archetype})</span>
                  </td>
                  <td className="py-2 pr-3">{r.minPerGame.toFixed(1)}</td>
                  <td className="py-2 pr-3">{r.shrunkNetRating >= 0 ? "+" : ""}{r.shrunkNetRating.toFixed(1)}</td>
                  <td className="py-2 pr-3 font-bold text-sky-300">{r.staminaResilience >= 0 ? "+" : ""}{r.staminaResilience.toFixed(2)}</td>
                  <td className="py-2 pr-3">{(r.shrunkClutchFtPct * 100).toFixed(1)}%</td>
                  <td className="py-2 pr-3">
                    <span className={`px-2 py-0.5 rounded text-xs font-bold ${r.isPlayoffHunted ? "bg-rose-500/20 text-rose-300" : "bg-emerald-500/15 text-emerald-300"}`}>
                      {r.isPlayoffHunted ? "HUNT RISK" : "SAFE"}
                    </span>
                  </td>
                  {showPeerCols && (
                    <>
                      <td className="py-2 pr-3">{r.heightFormatted}</td>
                      <td className="py-2 pr-3">{r.heightVsPeerIn != null ? `${r.heightVsPeerIn >= 0 ? "+" : ""}${r.heightVsPeerIn.toFixed(1)}"` : "—"}</td>
                      <td className="py-2 pr-3">{r.wingspanVsPeerIn != null ? `${r.wingspanVsPeerIn >= 0 ? "+" : ""}${r.wingspanVsPeerIn.toFixed(1)}"` : "—"}</td>
                      <td className="py-2">{r.speedVsPeerMph != null ? `${r.speedVsPeerMph >= 0 ? "+" : ""}${r.speedVsPeerMph.toFixed(2)}` : "—"}</td>
                    </>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
