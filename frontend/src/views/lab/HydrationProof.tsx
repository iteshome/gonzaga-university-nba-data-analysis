import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface HydrationProofResp {
  gatoradeValidation: Array<{ gatoradeTier: string; efgResidual: number }>;
  starRestingMatrix: Array<{ ownStarState: string; oppStarState: string; homeNet100: number }>;
  starOffLeaderboard: Array<Record<string, unknown>>;
}

export const HydrationProof: React.FC = () => {
  const [roleOnly, setRoleOnly] = useState(true);

  const { data } = useQuery({
    queryKey: ["labHydrationStarProof", roleOnly],
    queryFn: () =>
      api.get<HydrationProofResp>(`/api/lab/hydration-star-proof?role_players_only=${roleOnly}&limit=25`),
  });

  const gatOpt: EChartsCoreOption = useMemo(() => {
    const rows = data?.gatoradeValidation ?? [];
    return {
      grid: { left: 52, right: 16, top: 24, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "category", data: rows.map((r) => r.gatoradeTier), axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(1)}%` } },
      series: [{ type: "bar", data: rows.map((r) => r.efgResidual), itemStyle: { color: "#22c55e" } }],
    };
  }, [data]);

  const starOpt: EChartsCoreOption = useMemo(() => {
    const rows = data?.starRestingMatrix ?? [];
    return {
      grid: { left: 48, right: 16, top: 24, bottom: 48 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "category", data: rows.map((r) => `${r.ownStarState} vs ${r.oppStarState}`), axisLabel: { color: "#cbd5e1", rotate: 12, fontSize: 10 } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1" } },
      series: [{ type: "bar", data: rows.map((r) => r.homeNet100), itemStyle: { color: "#f97316" } }],
    };
  }, [data]);

  return (
    <div className="space-y-4">
      <div className="split-2col">
        <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
          <h4 className="text-sm font-bold mb-1">Within-Player eFG% Residual by Hydration Sponsor Tier (535,195 Shots)</h4>
          <EChart option={gatOpt} height={300} />
        </div>
        <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
          <h4 className="text-sm font-bold mb-1">Net Rating/100: Own Stars vs Opp Stars Resting (96,868 Stints)</h4>
          <EChart option={starOpt} height={300} />
        </div>
      </div>

      <section className="rounded-2xl border border-slate-400/20 p-4 space-y-3" style={{ backgroundColor: "var(--bg-card)" }}>
        <div className="flex items-center justify-between gap-2">
          <h4 className="text-sm font-bold">2025–26 Players Who Punish Opponent Star-Resting Lineups</h4>
          <button
            type="button"
            onClick={() => setRoleOnly((v) => !v)}
            className="touch-target px-3 py-1.5 rounded-xl text-xs font-bold border border-slate-400/30 cursor-pointer"
          >
            {roleOnly ? "Role Players Only: ON" : "All Players"}
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs sm:text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 uppercase opacity-75">
                <th className="py-1.5 pr-3">Player</th>
                <th className="py-1.5 pr-3">Archetype</th>
                <th className="py-1.5 pr-3">Stars-Off Poss</th>
                <th className="py-1.5 pr-3">Shrunk NetRtg (Opp Off)</th>
                <th className="py-1.5">Star-Off Lift</th>
              </tr>
            </thead>
            <tbody>
              {(data?.starOffLeaderboard ?? []).map((r, idx) => (
                <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-1.5 pr-3 font-semibold">{String(r.playerName)} ({String(r.teamTricode)})</td>
                  <td className="py-1.5 pr-3">{String(r.archetype)}</td>
                  <td className="py-1.5 pr-3">{Number(r.possOppStarsOff ?? 0).toFixed(0)}</td>
                  <td className="py-1.5 pr-3 font-bold text-emerald-300">{Number(r.shrunkNetOppStarsOff ?? 0).toFixed(1)}</td>
                  <td className="py-1.5">{Number(r.starOffLift ?? 0).toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
