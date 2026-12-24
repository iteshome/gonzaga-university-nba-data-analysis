import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { Lock, Unlock } from "lucide-react";
import { api } from "../../api/client";
import type {
  CoachSidelineBundleResponse,
  EndGameStrategyResponse,
  FoulTargetsResponse,
  FoulUp3Response,
  TrailingFoulResponse,
} from "../../api/types";
import { EChart } from "../../components/charts/EChart";
import { formatClock, periodLabel } from "../../store/useWorkbenchStore";

interface EndGameCopilotProps {
  bundle: CoachSidelineBundleResponse;
}

export const EndGameCopilot: React.FC<EndGameCopilotProps> = ({ bundle }) => {
  const gs = bundle.gameState;
  const isHomeCoach = bundle.coachSide === "Home";
  const liveOppBonus = isHomeCoach ? gs.awayInBonus === 1 : gs.homeInBonus === 1;

  // Single source of truth synced to Pinned Bar unless coach explicitly enables What-If Override
  const [overrideActive, setOverrideActive] = useState(false);
  const [customClock, setCustomClock] = useState(90);
  const [customMargin, setCustomMargin] = useState(-3);
  const [customBonus, setCustomBonus] = useState(true);
  const [customOt, setCustomOt] = useState(false);
  const [opp3pPct, setOpp3pPct] = useState(0.36);
  const [orebProb, setOrebProb] = useState(0.249);
  const [foulTab, setFoulTab] = useState<"trailing" | "up3">(
    bundle.ownMargin === 3 ? "up3" : "trailing"
  );

  const effClock = overrideActive ? customClock : Math.max(1.0, Math.min(300.0, gs.clockSec || 90.0));
  const effMargin = overrideActive ? customMargin : bundle.ownMargin;
  const effBonus = overrideActive ? customBonus : liveOppBonus;
  const effOt = overrideActive ? customOt : gs.period >= 5;

  const { data: stratData } = useQuery({
    queryKey: ["clutchStrategies", effClock, effMargin, effBonus, effOt, isHomeCoach],
    queryFn: () =>
      api.post<EndGameStrategyResponse>("/api/clutch/strategies", {
        startClock: effClock,
        marginOff: effMargin,
        isOt: effOt ? 1 : 0,
        isHomeOff: isHomeCoach ? 1 : 0,
        defInBonus: effBonus ? 1 : 0,
        topK: 100,
      }),
  });

  const oppOn = isHomeCoach ? gs.awayOnIds : gs.homeOnIds;
  const ownOn = isHomeCoach ? gs.homeOnIds : gs.awayOnIds;

  const { data: ftData } = useQuery({
    queryKey: ["clutchFoulTargets", oppOn, bundle.ownBenchIds, ownOn],
    enabled: oppOn.length > 0,
    queryFn: () =>
      api.post<FoulTargetsResponse>("/api/clutch/foul-targets", {
        oppOnIds: oppOn,
        ownBenchIds: bundle.ownBenchIds,
        ownOnIds: ownOn,
        seasonYear: "2026-27",
        topN: 5,
      }),
  });

  const oppFtArr = useMemo(() => {
    const rows = ftData?.foulTargets ?? [];
    return rows.length > 0 ? rows.map((r) => r.shrunkClutchFtPct) : [0.78];
  }, [ftData]);

  const oppFtMean = useMemo(
    () => oppFtArr.reduce((a, b) => a + b, 0) / Math.max(1, oppFtArr.length),
    [oppFtArr]
  );

  const trMargin = effMargin < 0 ? effMargin : -3;
  const { data: trData } = useQuery({
    queryKey: ["trailingFoul", effClock, trMargin, effBonus, bundle.ownTimeoutsRemaining, oppFtArr, effOt],
    queryFn: () =>
      api.post<TrailingFoulResponse>("/api/clutch/trailing-foul", {
        secondsRemaining: Math.min(300, Math.max(0, overrideActive ? effClock : gs.clockSec)),
        margin: trMargin,
        oppInBonus: effBonus,
        timeoutsLeft: bundle.ownTimeoutsRemaining,
        oppTimeoutsLeft: bundle.oppTimeoutsRemaining,
        oppOnFtPct: oppFtArr,
        isHomeTrailing: isHomeCoach ? 1 : 0,
        isOt: effOt ? 1 : 0,
        includeBoundaryAnalysis: true,
      }),
  });

  const { data: up3Data } = useQuery({
    queryKey: ["foulUp3", effClock, oppFtMean, opp3pPct, orebProb, bundle.oppTimeoutsRemaining, effOt],
    queryFn: () =>
      api.post<FoulUp3Response>("/api/clutch/foul-up-3", {
        secondsRemaining: Math.max(0.5, Math.min(24.0, effClock)),
        oppFtPct: oppFtMean,
        opp3pPct,
        ownFtPct: 0.82,
        oppTimeoutsLeft: bundle.oppTimeoutsRemaining,
        ownTimeoutsLeft: bundle.ownTimeoutsRemaining,
        isHomeLeading: isHomeCoach ? 1 : 0,
        isOt: effOt ? 1 : 0,
      }),
  });

  const stratBarOption: EChartsCoreOption = useMemo(() => {
    const rows = [...(stratData?.strategy_recommendations ?? [])].sort(
      (a, b) => a.expectedWPDelta - b.expectedWPDelta
    );
    return {
      grid: { left: 145, right: 55, top: 20, bottom: 26 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: {
        type: "value",
        axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(1)}%` },
        splitLine: { lineStyle: { color: "rgba(148,163,184,0.14)" } },
      },
      yAxis: {
        type: "category",
        data: rows.map((r) => r.strategy),
        axisLabel: { color: "#f8fafc", fontSize: 12 },
      },
      series: [
        {
          type: "bar",
          data: rows.map((r) => ({
            value: r.expectedWPDelta,
            itemStyle: { color: r.expectedWPDelta >= 0 ? "#22c55e" : "#f43f5e" },
          })),
          label: {
            show: true,
            position: "right",
            color: "#f8fafc",
            formatter: (p: { value: number }) =>
              `${p.value >= 0 ? "+" : ""}${(p.value * 100).toFixed(2)}%`,
          },
          markLine: { symbol: "none", data: [{ xAxis: 0, lineStyle: { color: "#94a3b8" } }] },
        },
      ],
    };
  }, [stratData]);

  const trCurveOption: EChartsCoreOption = useMemo(() => {
    const pts = trData?.boundaryAnalysis?.clockCurve ?? [];
    return {
      grid: { left: 48, right: 16, top: 32, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      legend: { top: 2, textStyle: { color: "#cbd5e1" } },
      xAxis: {
        type: "category",
        data: pts.map((p) => `${p.clockSec}s`),
        axisLabel: { color: "#cbd5e1" },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
      },
      series: [
        {
          name: "Intentional Foul WP",
          type: "line",
          data: pts.map((p) => p.wpFoul),
          lineStyle: { color: "#f97316", width: 2.5 },
        },
        {
          name: "Defend Straight Up WP",
          type: "line",
          data: pts.map((p) => p.wpDefend),
          lineStyle: { color: "#38bdf8", width: 2.5 },
        },
      ],
    };
  }, [trData]);

  const up3SensOption: EChartsCoreOption = useMemo(() => {
    const pts = up3Data?.sensitivity?.byOpp3pPct ?? [];
    return {
      grid: { left: 48, right: 16, top: 24, bottom: 28 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: {
        type: "category",
        data: pts.map((p) => `${Math.round(p.opp3pPct * 100)}% 3PT`),
        axisLabel: { color: "#cbd5e1" },
      },
      yAxis: {
        type: "value",
        axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(1)}%` },
      },
      series: [
        {
          type: "bar",
          data: pts.map((p) => ({
            value: p.wpDelta,
            itemStyle: { color: p.wpDelta >= 0 ? "#22c55e" : "#f43f5e" },
          })),
          markLine: { symbol: "none", data: [{ xAxis: 0, lineStyle: { color: "#94a3b8" } }] },
        },
      ],
    };
  }, [up3Data]);

  return (
    <div className="space-y-4">
      {/* Tier 1: Synced End-Game Bar */}
      <div className="rounded-2xl border border-slate-400/20 p-4 flex flex-wrap items-center justify-between gap-3" style={{ backgroundColor: "var(--bg-card)" }}>
        <div className="tabular-num">
          <div className="text-xs font-bold uppercase opacity-75">
            {overrideActive ? "What-If Scenario Override Active" : "Synced to Pinned Game Bar"}
          </div>
          <div className="text-base sm:text-lg font-bold mt-0.5">
            {periodLabel(effOt ? 5 : gs.period)} · {formatClock(effClock)} · Margin {effMargin >= 0 ? "+" : ""}{effMargin} · Bonus {effBonus ? "YES" : "NO"}
          </div>
        </div>
        <button
          type="button"
          onClick={() => setOverrideActive((v) => !v)}
          className={`touch-target inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-bold border cursor-pointer ${
            overrideActive ? "border-amber-400 bg-amber-500/15 text-amber-300" : "border-slate-400/30"
          }`}
        >
          {overrideActive ? <Unlock className="w-4 h-4" /> : <Lock className="w-4 h-4" />}
          <span>{overrideActive ? "Re-Sync to Pinned Clock" : "Custom What-If Override"}</span>
        </button>
      </div>

      {/* Tier 3 Quick Override Accordion */}
      {overrideActive && (
        <div className="rounded-2xl border border-amber-400/30 bg-amber-500/10 p-4 grid grid-cols-1 sm:grid-cols-4 gap-3 text-xs">
          <div>
            <label className="font-bold block mb-1">Clock Left: {effClock.toFixed(0)}s</label>
            <input type="range" className="sideline-range" min={2} max={300} step={1} value={customClock} onChange={(e) => setCustomClock(Number(e.target.value))} />
          </div>
          <div>
            <label className="font-bold block mb-1">Margin: {customMargin >= 0 ? "+" : ""}{customMargin}</label>
            <input type="range" className="sideline-range" min={-15} max={15} step={1} value={customMargin} onChange={(e) => setCustomMargin(Number(e.target.value))} />
          </div>
          <div className="flex items-center gap-3">
            <button type="button" onClick={() => setCustomBonus((b) => !b)} className="touch-target px-3 py-2 rounded-xl border border-slate-400/30 font-bold cursor-pointer">
              Bonus: {customBonus ? "ON" : "OFF"}
            </button>
            <button type="button" onClick={() => setCustomOt((o) => !o)} className="touch-target px-3 py-2 rounded-xl border border-slate-400/30 font-bold cursor-pointer">
              OT: {customOt ? "ON" : "OFF"}
            </button>
          </div>
        </div>
      )}

      {/* Tier 2 Split: Pace Playbook vs Foul Call */}
      <div className="split-2col">
        <section className="rounded-2xl border border-slate-400/20 p-4 space-y-3" style={{ backgroundColor: "var(--bg-card)" }}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-bold">Pace &amp; Shot Strategy</h3>
            {stratData && (
              <span className="tabular-num text-xs font-bold px-2.5 py-1 rounded-full bg-sky-500/15 text-sky-300 border border-sky-500/40">
                Model WP {(stratData.model_wp * 100).toFixed(1)}% · Matched (n={stratData.similar_n}): {(stratData.similar_win_rate * 100).toFixed(1)}%
              </span>
            )}
          </div>
          {stratData?.top_recommendation && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-sm tabular-num">
              <strong>Top Call:</strong> {stratData.top_recommendation.strategy} ·{" "}
              {stratData.top_recommendation.expectedWPDelta >= 0 ? "+" : ""}
              {(stratData.top_recommendation.expectedWPDelta * 100).toFixed(2)}% ΔWP ·{" "}
              {stratData.top_recommendation.expectedPPP.toFixed(2)} PPP
            </div>
          )}
          <EChart option={stratBarOption} height={260} />
        </section>

        <section className="rounded-2xl border border-slate-400/20 p-4 space-y-3" style={{ backgroundColor: "var(--bg-card)" }}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-bold">Intentional Foul Decision</h3>
            <div className="inline-flex rounded-xl border border-slate-400/30 p-0.5 gap-1">
              <button type="button" onClick={() => setFoulTab("trailing")} className={`touch-target px-3 rounded-lg text-xs font-bold cursor-pointer ${foulTab === "trailing" ? "bg-orange-500 text-slate-950" : ""}`}>
                Trailing Foul ({trMargin})
              </button>
              <button type="button" onClick={() => setFoulTab("up3")} className={`touch-target px-3 rounded-lg text-xs font-bold cursor-pointer ${foulTab === "up3" ? "bg-orange-500 text-slate-950" : ""}`}>
                Foul Up 3
              </button>
            </div>
          </div>

          {foulTab === "trailing" && trData && (
            <div className="space-y-2.5">
              <div className="rounded-xl border border-amber-400/35 bg-amber-500/10 p-3 tabular-num">
                <div className="font-bold text-base">
                  {trData.recommendation.replace(/_/g, " ")} ({trData.wpDelta >= 0 ? "+" : ""}{(trData.wpDelta * 100).toFixed(2)}% ΔWP)
                </div>
                <div className="text-xs opacity-90 mt-1">
                  Foul {(trData.wpFoul * 100).toFixed(1)}% vs Defend {(trData.wpDefend * 100).toFixed(1)}% · Break-even Clock:{" "}
                  {trData.boundaryAnalysis?.breakevenClockSec ?? "N/A"}s · Opp FT% {(trData.effectiveOppFtPct * 100).toFixed(1)}%
                </div>
                <div className="text-xs mt-1.5 opacity-90">{trData.reason}</div>
              </div>

              <details className="rounded-xl border border-slate-400/20 p-3">
                <summary className="text-xs font-bold cursor-pointer">Break-Even Clock Sensitivity Curve</summary>
                <EChart option={trCurveOption} height={220} />
              </details>
            </div>
          )}

          {foulTab === "up3" && up3Data && (
            <div className="space-y-2.5">
              <div className="rounded-xl border border-amber-400/35 bg-amber-500/10 p-3 tabular-num">
                <div className="font-bold text-base">
                  {up3Data.recommendation.replace(/_/g, " ")} ({up3Data.wpDelta >= 0 ? "+" : ""}{(up3Data.wpDelta * 100).toFixed(2)}% ΔWP)
                </div>
                <div className="text-xs opacity-90 mt-1">
                  Foul {(up3Data.wpFoulUp3 * 100).toFixed(2)}% vs Defend {(up3Data.wpDefendStraightUp * 100).toFixed(2)}% · FT2 Choice: {up3Data.opponentOptimalFt2Choice}
                </div>
                <div className="text-xs mt-1.5 opacity-90">{up3Data.reason}</div>
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs">
                <div>
                  <label className="font-bold">Opp 3PT%: {(opp3pPct * 100).toFixed(0)}%</label>
                  <input type="range" className="sideline-range" min={0.25} max={0.5} step={0.01} value={opp3pPct} onChange={(e) => setOpp3pPct(Number(e.target.value))} />
                </div>
                <div>
                  <label className="font-bold">Miss OREB%: {(orebProb * 100).toFixed(0)}%</label>
                  <input type="range" className="sideline-range" min={0.12} max={0.38} step={0.01} value={orebProb} onChange={(e) => setOrebProb(Number(e.target.value))} />
                </div>
              </div>
              <details className="rounded-xl border border-slate-400/20 p-3">
                <summary className="text-xs font-bold cursor-pointer">Foul-Up-3 Sensitivity by Opponent 3P%</summary>
                <EChart option={up3SensOption} height={210} />
              </details>
            </div>
          )}
        </section>
      </div>

      {/* Clutch FT Targetability & Inbound Safety */}
      {ftData && (
        <div className="split-2col">
          <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <h4 className="text-sm font-bold mb-2">Who to Intentionally Foul ({bundle.oppTricode} On-Court)</h4>
            <div className="overflow-x-auto">
              <table className="w-full text-xs sm:text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-400/25 uppercase opacity-75">
                    <th className="py-1.5 pr-2">Player</th>
                    <th className="py-1.5 pr-2">EB FT%</th>
                    <th className="py-1.5 pr-2">Touch%</th>
                    <th className="py-1.5">Target</th>
                  </tr>
                </thead>
                <tbody>
                  {ftData.foulTargets.map((r) => (
                    <tr key={r.playerId} className="border-b border-slate-400/10 tabular-num">
                      <td className="py-1.5 pr-2 font-semibold">{r.playerName}</td>
                      <td className="py-1.5 pr-2">{(r.shrunkClutchFtPct * 100).toFixed(1)}% <span className="opacity-65">({r.clutchFta} FTA)</span></td>
                      <td className="py-1.5 pr-2">{(r.ballHandlerTouchProb * 100).toFixed(0)}%</td>
                      <td className="py-1.5 font-bold text-amber-300">{r.targetabilityScore.toFixed(0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <h4 className="text-sm font-bold mb-2">Safest Inbounders ({bundle.ownTricode} Bench)</h4>
            <div className="overflow-x-auto">
              <table className="w-full text-xs sm:text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-400/25 uppercase opacity-75">
                    <th className="py-1.5 pr-2">Player</th>
                    <th className="py-1.5 pr-2">EB FT%</th>
                    <th className="py-1.5 pr-2">AST%</th>
                    <th className="py-1.5">Safety</th>
                  </tr>
                </thead>
                <tbody>
                  {ftData.inboundCandidates.map((r) => (
                    <tr key={r.playerId} className="border-b border-slate-400/10 tabular-num">
                      <td className="py-1.5 pr-2 font-semibold">{r.playerName}</td>
                      <td className="py-1.5 pr-2">{(r.shrunkClutchFtPct * 100).toFixed(1)}%</td>
                      <td className="py-1.5 pr-2">{(r.astPct * 100).toFixed(1)}%</td>
                      <td className="py-1.5 font-bold text-emerald-300">{r.inboundSafetyScore.toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
};
