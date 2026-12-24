import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import type { TeamVulnerabilityResponse } from "../../api/types";
import { EChart } from "../../components/charts/EChart";

interface ScoutingCardProps {
  defaultOppTeam: string;
  teams: string[];
}

export const ScoutingCard: React.FC<ScoutingCardProps> = ({ defaultOppTeam, teams }) => {
  const [team, setTeam] = useState(defaultOppTeam || "BOS");
  const [season, setSeason] = useState<string>("ALL");

  const { data: card } = useQuery({
    queryKey: ["teamVulnerability", team, season],
    queryFn: () =>
      api.get<TeamVulnerabilityResponse>(
        `/api/scouting/${encodeURIComponent(team)}/vulnerability?season_year=${encodeURIComponent(season)}&include_league=true`
      ),
  });

  const barOption: EChartsCoreOption = useMemo(() => {
    const rows = card?.leagueComparison ?? [];
    return {
      grid: { left: 48, right: 24, top: 20, bottom: 28 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      xAxis: { type: "value", min: 0, max: 100, axisLabel: { color: "#cbd5e1" } },
      yAxis: {
        type: "category",
        data: rows.map((r) => r.teamTricode),
        axisLabel: { color: "#f8fafc", fontSize: 11 },
      },
      series: [
        {
          type: "bar",
          data: rows.map((r) => ({
            value: r.vulnerabilityScore,
            itemStyle: { color: r.teamTricode === team ? "#f97316" : "#38bdf8" },
          })),
        },
      ],
    };
  }, [card, team]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Opponent Team</label>
          <select value={team} onChange={(e) => setTeam(e.target.value)} className="touch-target rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Season Scope</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)} className="touch-target rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {["ALL", "2026-27", "2025-26", "2024-25", "2023-24"].map((s) => (
              <option key={s} value={s}>{s === "ALL" ? "ALL (Recency-Weighted)" : s}</option>
            ))}
          </select>
        </div>
      </div>

      {card && (
        <>
          {card.smallSampleWarning && (
            <div className="rounded-xl border border-amber-400/40 bg-amber-500/10 px-4 py-2 text-xs text-amber-200">
              Small current-season sample (&lt;100 clutch possessions) — compare alongside &apos;ALL&apos; recency-weighted profile.
            </div>
          )}

          <div className="kpi-grid-6">
            {[
              { k: "Vulnerability", v: `${card.vulnerabilityScore.toFixed(1)}/100`, s: `Rank #${card.leagueRanks.vulnerabilityRank}/${card.leagueRanks.totalTeams}` },
              { k: "Late TOV%", v: `${(card.lateTovRate * 100).toFixed(1)}%`, s: `#${card.leagueRanks.lateTovRank}/${card.leagueRanks.totalTeams} · Live ${(card.lateLiveTovRate * 100).toFixed(1)}%` },
              { k: "Opp 3P% Allowed", v: `${(card.oppLate3pPctAllowed * 100).toFixed(1)}%`, s: `Rank #${card.leagueRanks.opp3pAllowedRank}/${card.leagueRanks.totalTeams}` },
              { k: "Opp Rim% Allowed", v: `${(card.oppLateRimPctAllowed * 100).toFixed(1)}%`, s: `Rank #${card.leagueRanks.oppRimAllowedRank}/${card.leagueRanks.totalTeams}` },
              { k: "Team Clutch FT%", v: `${(card.lateFtPct * 100).toFixed(1)}%`, s: `Weakest FT #${card.leagueRanks.weakestFtRank}/${card.leagueRanks.totalTeams}` },
              { k: "Lead Blown (≥5)", v: `${(card.shrunkLeadBlownRate * 100).toFixed(1)}%`, s: `${card.leadBlownCount}/${card.leadUp5Games} · CB ${(card.comebackWinRate * 100).toFixed(1)}%` },
            ].map((m) => (
              <div key={m.k} className="rounded-xl border border-slate-400/20 p-3 tabular-num" style={{ backgroundColor: "var(--bg-card)" }}>
                <div className="text-xs font-semibold uppercase opacity-75">{m.k}</div>
                <div className="text-lg font-bold mt-1">{m.v}</div>
                <div className="text-xs opacity-75">{m.s}</div>
              </div>
            ))}
          </div>

          <div className="rounded-2xl border border-sky-400/30 bg-sky-500/10 p-4 text-sm">
            <div>
              <strong>Primary Attack Tactic:</strong> <code>{card.primaryAttackTactic}</code> ·{" "}
              <strong>Plan:</strong> {card.recommendations.join(", ") || "Standard execution"}
            </div>
            <div className="mt-1 opacity-90">
              {card.vulnerabilitySummary} · <strong>Weakest Closing Unit:</strong> {card.worstClosingLineup} ({card.worstClosingLineupNetRtg.toFixed(1)} NetRtg)
            </div>
          </div>

          <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <h4 className="text-sm font-bold mb-1">
              League Late-Game Vulnerability Benchmark ({card.seasonUsed}) — Tap Bar to Switch Team
            </h4>
            <EChart
              option={barOption}
              height={540}
              onBarClick={({ name }) => setTeam(name)}
            />
          </div>
        </>
      )}
    </div>
  );
};
