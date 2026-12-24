import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface MismatchScoutProps {
  seasons: string[];
  teamsBySeason: Record<string, string[]>;
}

export const MismatchScout: React.FC<MismatchScoutProps> = ({ seasons, teamsBySeason }) => {
  const [season, setSeason] = useState(seasons.includes("2026-27") ? "2026-27" : (seasons[0] ?? "2025-26"));
  const teams = teamsBySeason[season] ?? [];
  const [ownTeam, setOwnTeam] = useState(teams.includes("OKC") ? "OKC" : (teams[0] ?? "OKC"));
  const [oppTeam, setOppTeam] = useState(teams.includes("BOS") ? "BOS" : (teams[1] ?? "BOS"));
  const [minSim, setMinSim] = useState(0.55);
  const [minHt, setMinHt] = useState(1.5);

  const { data: rows } = useQuery({
    queryKey: ["labMismatches", season, ownTeam, oppTeam, minSim, minHt],
    queryFn: () =>
      api.get<Array<Record<string, unknown>>>(
        `/api/lab/mismatches?season_year=${encodeURIComponent(season)}&own_team=${encodeURIComponent(ownTeam)}&opp_team=${encodeURIComponent(oppTeam)}&min_style_sim=${minSim}&min_height_adv=${minHt}&max_speed_loss=0.06`
      ),
  });

  const scatterOpt: EChartsCoreOption = useMemo(() => {
    const list = rows ?? [];
    const sameArch = list.filter((r) => Boolean(r.sameArchetype)).map((r) => [r.heightAdvIn, r.speedDiffMph, r.ownPlayer, r.oppPlayer]);
    const crossArch = list.filter((r) => !r.sameArchetype).map((r) => [r.heightAdvIn, r.speedDiffMph, r.ownPlayer, r.oppPlayer]);
    return {
      grid: { left: 52, right: 20, top: 32, bottom: 36 },
      tooltip: {
        trigger: "item",
        triggerOn: "click|mousemove",
        formatter: (p: { value: [number, number, string, string] }) =>
          `${p.value[2]} vs ${p.value[3]}<br/>Ht Edge: +${p.value[0]}" · Speed Δ: ${p.value[1]} mph`,
      },
      legend: { top: 2, textStyle: { color: "#cbd5e1" } },
      xAxis: { type: "value", name: "Height Edge (in)", axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", name: "Speed Δ (mph)", axisLabel: { color: "#cbd5e1" } },
      series: [
        { name: "Same Archetype", type: "scatter", data: sameArch, symbolSize: 12, itemStyle: { color: "#22c55e" } },
        { name: "Similar Style", type: "scatter", data: crossArch, symbolSize: 10, itemStyle: { color: "#38bdf8" } },
      ],
    };
  }, [rows]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 items-end">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Season</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {["2026-27", "2025-26"].filter((s) => seasons.includes(s)).map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Your Team</label>
          <select value={ownTeam} onChange={(e) => setOwnTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Opponent</label>
          <select value={oppTeam} onChange={(e) => setOppTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Min Style Sim: {minSim.toFixed(2)}</label>
          <input type="range" className="sideline-range" min={0.45} max={0.9} step={0.05} value={minSim} onChange={(e) => setMinSim(Number(e.target.value))} />
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Min Ht Edge: {minHt.toFixed(1)}&quot;</label>
          <input type="range" className="sideline-range" min={0.5} max={5.0} step={0.5} value={minHt} onChange={(e) => setMinHt(Number(e.target.value))} />
        </div>
      </div>

      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <EChart option={scatterOpt} height={320} />
      </div>
    </div>
  );
};
