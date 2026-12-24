import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface ReplayGamesResp {
  games: Array<{ gameId: string; gameDate: string; awayTricode: string; homeTricode: string; finalScoreAway: number; finalScoreHome: number }>;
  subsetMetrics: Record<string, Record<string, number>>;
}

interface ReplayDetailResp {
  trajectory: Array<{ startClock: number; clockFormatted: string; homeWP: number; offTricode: string; marginOffStart: number; outcome: string }>;
}

export const WpReplayBenchmarks: React.FC = () => {
  const { data: meta } = useQuery({
    queryKey: ["labWpGames"],
    queryFn: () => api.get<ReplayGamesResp>("/api/lab/wp-replay/games"),
  });

  const [gid, setGid] = useState("");
  useEffect(() => {
    if (!gid && meta?.games?.[0]) {
      setGid(meta.games[0].gameId);
    }
  }, [gid, meta]);

  const { data: detail } = useQuery({
    queryKey: ["labWpDetail", gid],
    enabled: Boolean(gid),
    queryFn: () => api.get<ReplayDetailResp>(`/api/lab/wp-replay/${encodeURIComponent(gid)}`),
  });

  const chartOpt: EChartsCoreOption = useMemo(() => {
    const pts = detail?.trajectory ?? [];
    return {
      grid: { left: 48, right: 20, top: 28, bottom: 36 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: {
        type: "category",
        data: pts.map((p) => p.clockFormatted),
        axisLabel: { color: "#cbd5e1" },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${Math.round(v * 100)}%` },
      },
      series: [
        {
          name: "Home WP%",
          type: "line",
          data: pts.map((p) => p.homeWP),
          lineStyle: { width: 2.5, color: "#38bdf8" },
          markLine: { symbol: "none", data: [{ yAxis: 0.5, lineStyle: { color: "#94a3b8", type: "dashed" } }] },
        },
      ],
    };
  }, [detail]);

  return (
    <div className="space-y-4">
      <div>
        <label className="block text-xs font-bold uppercase opacity-75 mb-1">2026–27 Close Game (Local Q4 Last-5:00 WP Model)</label>
        <select value={gid} onChange={(e) => setGid(e.target.value)} className="touch-target w-full max-w-xl rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
          {(meta?.games ?? []).map((g) => (
            <option key={g.gameId} value={g.gameId}>
              {g.gameDate} | {g.awayTricode} @ {g.homeTricode} ({g.finalScoreAway}-{g.finalScoreHome}) [{g.gameId}]
            </option>
          ))}
        </select>
      </div>

      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <h4 className="text-sm font-bold mb-1">Home Team Win Probability (Last 5:00 Q4)</h4>
        <EChart option={chartOpt} height={310} />
      </div>

      {meta?.subsetMetrics && (
        <section className="rounded-2xl border border-slate-400/20 p-4 overflow-x-auto" style={{ backgroundColor: "var(--bg-card)" }}>
          <h4 className="text-sm font-bold mb-2">Model Out-of-Sample &amp; Holdout Benchmarks</h4>
          <table className="w-full text-xs sm:text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 uppercase opacity-75">
                <th className="py-1.5 pr-3">Split</th>
                {Object.keys(Object.values(meta.subsetMetrics)[0] ?? {}).map((col) => (
                  <th key={col} className="py-1.5 pr-3">{col}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(meta.subsetMetrics).map(([split, vals]) => (
                <tr key={split} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-1.5 pr-3 font-bold">{split}</td>
                  {Object.values(vals).map((v, i) => (
                    <td key={i} className="py-1.5 pr-3">{typeof v === "number" ? v.toFixed(4) : String(v)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  );
};
