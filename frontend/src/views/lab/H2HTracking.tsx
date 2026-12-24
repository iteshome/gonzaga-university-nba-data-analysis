import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface H2HSummary {
  findings: {
    same_type_length_speed_1v1: Array<{ bucket: string; pts100VsOffBase: number }>;
    height_1v1_outcomes: Array<{ bucket: string; ptsPer100Poss: number }>;
    wingspan_1v1_outcomes: Array<{ bucket: string; ptsPer100Poss: number }>;
  };
  defenderNames: string[];
  offenderNames: string[];
}

export const H2HTracking: React.FC = () => {
  const { data: summary } = useQuery({
    queryKey: ["labH2HSummary"],
    queryFn: () => api.get<H2HSummary>("/api/lab/h2h/summary"),
  });

  const [mode, setMode] = useState<"defender" | "offender">("defender");
  const [playerName, setPlayerName] = useState("");
  const [minPoss, setMinPoss] = useState(35);

  const names = mode === "defender" ? (summary?.defenderNames ?? []) : (summary?.offenderNames ?? []);
  useEffect(() => {
    if (names.length > 0 && (!playerName || !names.includes(playerName))) {
      const preferred = mode === "defender" ? "Luguentz Dort" : "Shai Gilgeous-Alexander";
      setPlayerName(names.includes(preferred) ? preferred : (names[0] ?? ""));
    }
  }, [names, mode, playerName]);

  const { data: pairs } = useQuery({
    queryKey: ["labH2HPairs", mode, playerName, minPoss],
    enabled: Boolean(playerName),
    queryFn: () =>
      api.get<{ totalMatchingPairs: number; items: Array<Record<string, unknown>> }>(
        `/api/lab/h2h/pairs?mode=${mode}&player_name=${encodeURIComponent(playerName)}&min_poss=${minPoss}&limit=25`
      ),
  });

  const sameTypeOpt: EChartsCoreOption = useMemo(() => {
    const rows = summary?.findings?.same_type_length_speed_1v1 ?? [];
    return {
      grid: { left: 48, right: 16, top: 24, bottom: 56 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "category", data: rows.map((r) => r.bucket), axisLabel: { color: "#cbd5e1", rotate: 15, fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1" } },
      series: [{ type: "bar", data: rows.map((r) => r.pts100VsOffBase), itemStyle: { color: "#38bdf8" } }],
    };
  }, [summary]);

  const heightOpt: EChartsCoreOption = useMemo(() => {
    const rows = summary?.findings?.height_1v1_outcomes ?? [];
    return {
      grid: { left: 48, right: 16, top: 24, bottom: 56 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "category", data: rows.map((r) => r.bucket), axisLabel: { color: "#cbd5e1", rotate: 15, fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1" } },
      series: [{ type: "bar", data: rows.map((r) => r.ptsPer100Poss), itemStyle: { color: "#f97316" } }],
    };
  }, [summary]);

  return (
    <div className="space-y-4">
      <div className="split-2col">
        <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
          <h4 className="text-sm font-bold mb-1">Same-Type 1v1: Pts/100 Allowed vs Offender Baseline</h4>
          <EChart option={sameTypeOpt} height={300} />
        </div>
        <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
          <h4 className="text-sm font-bold mb-1">1v1 Pts/100 by Height Differential (Def − Off)</h4>
          <EChart option={heightOpt} height={300} />
        </div>
      </div>

      <section className="rounded-2xl border border-slate-400/20 p-4 space-y-3" style={{ backgroundColor: "var(--bg-card)" }}>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 items-end">
          <div>
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Lookup Focus</label>
            <select value={mode} onChange={(e) => setMode(e.target.value as "defender" | "offender")} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-surface)" }}>
              <option value="defender">By Defender</option>
              <option value="offender">By Offensive Scorer</option>
            </select>
          </div>
          <div>
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Player</label>
            <select value={playerName} onChange={(e) => setPlayerName(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-surface)" }}>
              {names.map((n) => <option key={n} value={n}>{n}</option>)}
            </select>
          </div>
          <div>
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Min Partial Poss: {minPoss}</label>
            <input type="range" className="sideline-range" min={15} max={150} step={5} value={minPoss} onChange={(e) => setMinPoss(Number(e.target.value))} />
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 uppercase opacity-75">
                <th className="py-1.5 pr-3">{mode === "defender" ? "Offender Guarded" : "Primary Defender"}</th>
                <th className="py-1.5 pr-3">Ht Edge</th>
                <th className="py-1.5 pr-3">Poss</th>
                <th className="py-1.5 pr-3">Pts/100</th>
                <th className="py-1.5">eFG%</th>
              </tr>
            </thead>
            <tbody>
              {(pairs?.items ?? []).map((r, idx) => (
                <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-1.5 pr-3 font-semibold">
                    {mode === "defender" ? String(r.off_playerName) : String(r.def_playerName)} ({mode === "defender" ? String(r.off_teamTricode) : String(r.def_teamTricode)})
                  </td>
                  <td className="py-1.5 pr-3">{r.defHeightAdvIn != null ? `${Number(r.defHeightAdvIn) >= 0 ? "+" : ""}${Number(r.defHeightAdvIn).toFixed(1)}"` : "—"}</td>
                  <td className="py-1.5 pr-3">{Number(r.partialPoss ?? 0).toFixed(0)}</td>
                  <td className="py-1.5 pr-3 font-bold">{Number(r.ptsPer100Poss ?? 0).toFixed(1)}</td>
                  <td className="py-1.5">{r.efgPct != null ? `${(Number(r.efgPct) * 100).toFixed(1)}%` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
