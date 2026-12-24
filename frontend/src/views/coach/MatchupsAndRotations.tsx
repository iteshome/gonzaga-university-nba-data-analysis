import React, { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { Swords } from "lucide-react";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import type { CoachSidelineBundleResponse, OpponentRotationsResponse } from "../../api/types";
import { EChart } from "../../components/charts/EChart";

interface MatchupsAndRotationsProps {
  bundle: CoachSidelineBundleResponse;
}

export const MatchupsAndRotations: React.FC<MatchupsAndRotationsProps> = ({ bundle }) => {
  const { data: rotData } = useQuery({
    queryKey: ["oppRotations", bundle.oppTricode, "2026-27"],
    enabled: Boolean(bundle.oppTricode),
    queryFn: () =>
      api.get<OpponentRotationsResponse>(
        `/api/scouting/${encodeURIComponent(bundle.oppTricode)}/rotations?season_year=2026-27`
      ),
  });

  const timelineOption: EChartsCoreOption = useMemo(() => {
    if (!rotData) return {};
    const usePrimary = rotData.primaryWindowMetric === "Primary Star Off";
    const seriesMain = rotData.timeline.map((b) => [
      b.gameElapsedMin,
      usePrimary ? b.primaryStarOffPct : b.starOffPct,
    ]);
    const seriesAllOff = rotData.timeline.map((b) => [b.gameElapsedMin, b.starOffPct]);

    const areas = rotData.quarterWindows.map((qw) => {
      const offset = (qw.period - 1) * 12;
      return [
        {
          name: `${qw.quarterLabel} ${qw.clockWindowStart}-${qw.clockWindowEnd}`,
          xAxis: offset + qw.restStartElapsedMin,
        },
        { xAxis: offset + qw.restEndElapsedMin },
      ];
    });

    const elapsedMinNow = Math.min(48, bundle.gameState.elapsedGameSec / 60);

    return {
      grid: { left: 48, right: 20, top: 36, bottom: 36 },
      tooltip: {
        trigger: "axis",
        triggerOn: "click|mousemove",
        backgroundColor: "#0f172a",
        textStyle: { color: "#f8fafc" },
      },
      legend: { top: 4, textStyle: { color: "#cbd5e1" } },
      xAxis: {
        type: "value",
        min: 0,
        max: 48,
        interval: 6,
        axisLabel: { color: "#cbd5e1", formatter: "{value}m" },
        splitLine: { lineStyle: { color: "rgba(148,163,184,0.12)" } },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 1,
        axisLabel: {
          color: "#cbd5e1",
          formatter: (v: number) => `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: "rgba(148,163,184,0.15)" } },
      },
      series: [
        {
          name: rotData.primaryWindowMetric,
          type: "line",
          data: seriesMain,
          smooth: 0.2,
          lineStyle: { width: 2.5, color: "#ef4444" },
          itemStyle: { color: "#ef4444" },
          areaStyle: { color: "rgba(239,68,68,0.16)" },
          markArea: {
            itemStyle: { color: "rgba(34,197,94,0.18)" },
            label: { color: "#86efac", fontSize: 10 },
            data: areas,
          },
          markLine: {
            symbol: "none",
            data: [
              { xAxis: 12, lineStyle: { color: "#64748b", type: "dashed" } },
              { xAxis: 24, lineStyle: { color: "#64748b", type: "dashed" } },
              { xAxis: 36, lineStyle: { color: "#64748b", type: "dashed" } },
              {
                xAxis: elapsedMinNow,
                lineStyle: { color: "#f97316", width: 2 },
                label: { formatter: "NOW", color: "#fb923c" },
              },
            ],
          },
        },
        ...(usePrimary
          ? [
              {
                name: "All Stars Off %",
                type: "line",
                data: seriesAllOff,
                lineStyle: { width: 1.5, type: "dotted", color: "#f97316" },
                itemStyle: { color: "#f97316" },
                showSymbol: false,
              },
            ]
          : []),
      ],
    };
  }, [rotData, bundle.gameState.elapsedGameSec]);

  return (
    <div className="space-y-4">
      {/* Live Attack Matchup Now */}
      <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <div className="flex items-center gap-2 mb-3">
          <Swords className="w-4 h-4 text-emerald-400" />
          <h3 className="text-base font-bold">
            Live Attack Matchup Alerts ({bundle.ownTricode} vs {bundle.oppTricode})
          </h3>
        </div>

        {bundle.attackAlerts.length === 0 ? (
          <p className="text-sm opacity-80">
            No high-severity perimeter defender height vulnerabilities flagged on {bundle.oppTricode}&apos;s current 5.
          </p>
        ) : (
          <div className="space-y-2.5">
            {bundle.attackAlerts.map((a) => (
              <div
                key={`${a.attackerId}-${a.defenderId}`}
                className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 flex flex-wrap items-center justify-between gap-2"
              >
                <div>
                  <div className="font-bold text-sm">
                    <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-xs mr-2">
                      {a.attackerOnCourt ? "ON COURT" : "BENCH OPT"}
                    </span>
                    {a.attackerName} ({a.attackerHeight}) vs {a.defenderName} ({a.defenderHeight})
                  </div>
                  <div className="text-xs opacity-90 mt-1">{a.reason}</div>
                </div>
                <div className="tabular-num text-right text-xs font-bold">
                  <div className="text-emerald-300">
                    +{(a.expectedEfgBoost * 100).toFixed(1)}% eFG · +{a.expectedPts100Boost.toFixed(1)} Pts/100
                  </div>
                  <div className="opacity-75">{a.defenderSampleFGA} sample FGA</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Opponent Star-Resting Rotation Timeline */}
      {rotData && (
        <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <div>
              <h3 className="text-base font-bold">
                {rotData.teamTricode} Star-Resting Rotation Timeline ({rotData.seasonUsed})
              </h3>
              <p className="text-xs opacity-80 tabular-num">
                Stars: {rotData.starNames} · Stars-On: {rotData.starOnNetRating >= 0 ? "+" : ""}{rotData.starOnNetRating.toFixed(1)} vs Non-Star: {rotData.nonStarNetRating >= 0 ? "+" : ""}{rotData.nonStarNetRating.toFixed(1)} (Gap {rotData.nonStarNetRatingGap >= 0 ? "+" : ""}{rotData.nonStarNetRatingGap.toFixed(1)})
              </p>
            </div>
            {bundle.starRestAlert?.alertMessage && (
              <span className={`text-xs font-semibold px-3 py-1.5 rounded-xl border ${bundle.starRestAlert.alert ? "bg-amber-500/15 border-amber-400 text-amber-300" : "border-slate-400/30 opacity-85"}`}>
                {bundle.starRestAlert.alertMessage}
              </span>
            )}
          </div>

          <EChart option={timelineOption} height={310} />

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-3">
            {rotData.quarterWindows.map((qw) => (
              <div key={qw.period} className="rounded-xl border border-slate-400/20 p-2.5 text-xs tabular-num" style={{ backgroundColor: "var(--bg-surface)" }}>
                <div className="font-bold text-emerald-300">
                  {qw.quarterLabel} {qw.clockWindowStart}–{qw.clockWindowEnd}
                </div>
                <div className="mt-1 opacity-90">
                  Star-Off: {(qw.windowAvgStarOffPct * 100).toFixed(0)}% · Gap {qw.qtrNonStarNetRatingGap >= 0 ? "+" : ""}{qw.qtrNonStarNetRatingGap.toFixed(1)}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
};
