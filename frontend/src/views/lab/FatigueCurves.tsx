import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface FatiguePlayer {
  playerId: number;
  playerName: string;
  teamTricode: string;
  fatigueOutlierType: string;
  totalFGA: number;
}

interface FatigueDetail {
  playerSummary: Record<string, unknown>;
  curvePoints: Array<{ bucket: string; efg: number; threeShare: number; rimShare: number }>;
  outlierPool: Array<Record<string, unknown>>;
}

export const FatigueCurves: React.FC = () => {
  const { data: players } = useQuery({
    queryKey: ["labFatiguePlayers"],
    queryFn: () => api.get<FatiguePlayer[]>("/api/lab/fatigue/players"),
  });

  const [pid, setPid] = useState<number | null>(null);
  const [curveType, setCurveType] = useState<"continuous_min" | "cumulative_min" | "gatorade_tier">("continuous_min");
  const [outlierFilter, setOutlierFilter] = useState<string>("ALL");

  useEffect(() => {
    if (pid === null && players && players.length > 0) {
      setPid(players[0]?.playerId ?? null);
    }
  }, [pid, players]);

  const { data: detail } = useQuery({
    queryKey: ["labFatigueDetail", pid, curveType, outlierFilter],
    enabled: Boolean(pid),
    queryFn: () =>
      api.get<FatigueDetail>(
        `/api/lab/fatigue/${pid}?curve_type=${curveType}&outlier_type=${encodeURIComponent(outlierFilter)}`
      ),
  });

  const efgOption: EChartsCoreOption = useMemo(() => {
    const pts = detail?.curvePoints ?? [];
    const baseEfg = Number(detail?.playerSummary?.baseEFG ?? 0.5);
    return {
      grid: { left: 48, right: 24, top: 32, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "category", data: pts.map((p) => p.bucket), axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(0)}%` } },
      series: [
        {
          type: "bar",
          data: pts.map((p) => p.efg),
          itemStyle: { color: "#38bdf8" },
          markLine: {
            symbol: "none",
            data: [
              {
                yAxis: baseEfg,
                lineStyle: { color: "#f97316", type: "dashed" },
                label: {
                  position: "insideEndTop",
                  color: "#fdba74",
                  formatter: () => `Avg ${(baseEfg * 100).toFixed(1)}%`,
                },
              },
            ],
          },
        },
      ],
    };
  }, [detail]);

  const driftOption: EChartsCoreOption = useMemo(() => {
    const pts = detail?.curvePoints ?? [];
    return {
      grid: { left: 48, right: 16, top: 32, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      legend: { top: 2, textStyle: { color: "#cbd5e1" } },
      xAxis: { type: "category", data: pts.map((p) => p.bucket), axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(0)}%` } },
      series: [
        { name: "3PA Share", type: "line", data: pts.map((p) => p.threeShare), lineStyle: { color: "#f97316", width: 2.5 } },
        { name: "Rim Share", type: "line", data: pts.map((p) => p.rimShare), lineStyle: { color: "#22c55e", width: 2.5 } },
      ],
    };
  }, [detail]);

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Player</label>
          <select value={pid ?? ""} onChange={(e) => setPid(Number(e.target.value))} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {(players ?? []).map((p) => (
              <option key={p.playerId} value={p.playerId}>
                {p.playerName} ({p.teamTricode}) — {p.totalFGA} FGA
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Time Metric</label>
          <select value={curveType} onChange={(e) => setCurveType(e.target.value as typeof curveType)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            <option value="continuous_min">Continuous Minutes</option>
            <option value="cumulative_min">Cumulative Minutes</option>
            <option value="gatorade_tier">Hydration Sponsor Tier</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Outlier Leaderboard Filter</label>
          <select value={outlierFilter} onChange={(e) => setOutlierFilter(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            <option value="ALL">All Qualified (≥450 FGA)</option>
            <option value="Heavy-Fade Outlier (Sub Early)">Heavy-Fade Outlier (Sub Early)</option>
            <option value="Ironman Outlier (Thrives Late)">Ironman Outlier (Thrives Late)</option>
            <option value="Bench-Bounce Outlier (Needs 6m+ Rest)">Bench-Bounce Outlier (Needs 6m+ Rest)</option>
            <option value="Jumper-Drift Outlier (Stops Driving)">Jumper-Drift Outlier (Stops Driving)</option>
          </select>
        </div>
      </div>

      {detail && (
        <>
          <div className="split-2col">
            <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
              <h4 className="text-sm font-bold mb-2">{String(detail.playerSummary.playerName)}: eFG% Curve</h4>
              <EChart option={efgOption} height={300} />
            </div>
            <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
              <h4 className="text-sm font-bold mb-2">{String(detail.playerSummary.playerName)}: Shot Drift (3PT vs Rim)</h4>
              <EChart option={driftOption} height={300} />
            </div>
          </div>

          <section className="rounded-2xl border border-slate-400/20 p-4 overflow-x-auto" style={{ backgroundColor: "var(--bg-card)" }}>
            <h4 className="text-sm font-bold mb-2">Top Qualified Fatigue Outliers</h4>
            <table className="w-full text-xs sm:text-sm text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-400/25 uppercase opacity-75">
                  <th className="py-1.5 pr-3">Player</th>
                  <th className="py-1.5 pr-3">Outlier Class</th>
                  <th className="py-1.5 pr-3">Fresh eFG</th>
                  <th className="py-1.5 pr-3">Tired eFG</th>
                  <th className="py-1.5 pr-3">Shrunk Δ</th>
                  <th className="py-1.5">Rec Max Stint</th>
                </tr>
              </thead>
              <tbody>
                {detail.outlierPool.map((r, idx) => (
                  <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                    <td className="py-1.5 pr-3 font-semibold">{String(r.playerName)} ({String(r.teamTricode)})</td>
                    <td className="py-1.5 pr-3">{String(r.fatigueOutlierType)}</td>
                    <td className="py-1.5 pr-3">{r.freshEFG != null ? `${(Number(r.freshEFG) * 100).toFixed(1)}%` : "—"}</td>
                    <td className="py-1.5 pr-3">{r.tiredEFG != null ? `${(Number(r.tiredEFG) * 100).toFixed(1)}%` : "—"}</td>
                    <td className="py-1.5 pr-3">{r.shrunkTiredVsFreshEFG != null ? `${(Number(r.shrunkTiredVsFreshEFG) * 100).toFixed(1)}%` : "—"}</td>
                    <td className="py-1.5">{Number(r.recMaxContMin ?? 0).toFixed(0)}m</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
};
