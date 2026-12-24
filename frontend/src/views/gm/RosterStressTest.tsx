import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { GmRosterAuditResponse } from "../../api/types";

interface RosterStressTestProps {
  teams: string[];
  season: string;
}

export const RosterStressTest: React.FC<RosterStressTestProps> = ({ teams, season }) => {
  const [team, setTeam] = useState(teams.includes("OKC") ? "OKC" : (teams[0] ?? "OKC"));
  const [topN, setTopN] = useState(9);

  const { data: audit, isFetching } = useQuery({
    queryKey: ["gmAudit", team, season, topN],
    queryFn: () =>
      api.get<GmRosterAuditResponse>(
        `/api/gm/roster-audit?team_tricode=${encodeURIComponent(team)}&season_year=${encodeURIComponent(season)}&top_n_rotation=${topN}`
      ),
  });

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Franchise</label>
          <select value={team} onChange={(e) => setTeam(e.target.value)} className="touch-target rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Top Rotation Depth: {topN}</label>
          <input type="range" className="sideline-range w-44" min={7} max={10} step={1} value={topN} onChange={(e) => setTopN(Number(e.target.value))} />
        </div>
        {isFetching && <span className="text-xs opacity-75">Evaluating C({topN}, 5) lineups...</span>}
      </div>

      {audit && (
        <>
          <div className="kpi-grid-auto">
            {[
              { k: "Viable Balanced 5s", v: `${audit.viableBalancedCount} / ${audit.totalCombos}`, s: "Rim + 3PT + ≥72% FT" },
              { k: "Rim Protectors", v: String(audit.rimProtectorCount), s: "Need ≥1 to close" },
              { k: "3PT Shooters", v: String(audit.shooterCount), s: "Need ≥3 to space" },
              { k: "Clutch FT Targets (<72%)", v: String(audit.ftLiabilityCount), s: "Hackable risks" },
              { k: "Non-Star NetRtg Gap", v: `${audit.nonStarNetRatingGap >= 0 ? "+" : ""}${audit.nonStarNetRatingGap.toFixed(1)}`, s: "Bench vs stars" },
            ].map((m) => (
              <div key={m.k} className="rounded-xl border border-slate-400/20 p-3 tabular-num" style={{ backgroundColor: "var(--bg-card)" }}>
                <div className="text-xs font-semibold uppercase opacity-75">{m.k}</div>
                <div className="text-lg font-bold mt-1">{m.v}</div>
                <div className="text-xs opacity-75">{m.s}</div>
              </div>
            ))}
          </div>

          <div className="space-y-2">
            {audit.gmDiagnoses.map((d, idx) => {
              const isWarn = d.includes("Defect") || d.includes("Gap") || d.includes("Bleeding");
              return (
                <div
                  key={idx}
                  className={`rounded-xl border px-4 py-2.5 text-sm ${
                    isWarn ? "border-amber-400/40 bg-amber-500/10 text-amber-200" : "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                  }`}
                >
                  {d}
                </div>
              );
            })}
          </div>

          <div className="split-2col">
            <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
              <h3 className="text-base font-bold mb-2">Top Closing 5-Man Lineups ({team})</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs sm:text-sm text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-400/25 uppercase opacity-75">
                      <th className="py-1.5 pr-2">Lineup</th>
                      <th className="py-1.5 pr-2">NetRtg</th>
                      <th className="py-1.5 pr-2">Rim/3PT</th>
                      <th className="py-1.5 pr-2">Min FT</th>
                      <th className="py-1.5">Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {audit.combosDf.slice(0, 12).map((c, idx) => (
                      <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                        <td className="py-1.5 pr-2 font-semibold">{c.lineupNames}</td>
                        <td className="py-1.5 pr-2">{c.avgShrunkNetRtg >= 0 ? "+" : ""}{c.avgShrunkNetRtg.toFixed(1)}</td>
                        <td className="py-1.5 pr-2">{c.rimProtectors}R · {c.shooters}S</td>
                        <td className="py-1.5 pr-2">{(c.minClutchFtPct * 100).toFixed(0)}%</td>
                        <td className={`py-1.5 font-bold ${c.isFullyBalanced ? "text-emerald-300" : "text-amber-300"}`}>
                          {c.closingScore >= 0 ? "+" : ""}{c.closingScore.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
              <h3 className="text-base font-bold mb-2">Playoff Huntability Exposure ({team})</h3>
              {audit.huntedPlayersDf.length === 0 ? (
                <p className="text-sm text-emerald-300">
                  Zero rotation players on {team} show heavy H2H size-hunting bleed (≥+2.5% eFG vs taller scorers).
                </p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs sm:text-sm text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-400/25 uppercase opacity-75">
                        <th className="py-1.5 pr-2">Player</th>
                        <th className="py-1.5 pr-2">Ht / WS</th>
                        <th className="py-1.5 pr-2">FGA</th>
                        <th className="py-1.5 pr-2">eFG Δ</th>
                        <th className="py-1.5">Pts/100 Δ</th>
                      </tr>
                    </thead>
                    <tbody>
                      {audit.huntedPlayersDf.map((h) => (
                        <tr key={h.playerId} className="border-b border-slate-400/10 tabular-num">
                          <td className="py-1.5 pr-2 font-semibold">{h.playerName}</td>
                          <td className="py-1.5 pr-2">{h.heightFormatted} / {h.wingspanInches ? `${h.wingspanInches.toFixed(1)}"` : "—"}</td>
                          <td className="py-1.5 pr-2">{h.vsTallerFGA ?? "—"}</td>
                          <td className="py-1.5 pr-2 text-rose-300 font-bold">
                            {h.vsTallerEfgDelta != null ? `${h.vsTallerEfgDelta >= 0 ? "+" : ""}${(h.vsTallerEfgDelta * 100).toFixed(1)}%` : "—"}
                          </td>
                          <td className="py-1.5">
                            {h.vsTallerPts100Delta != null ? `${h.vsTallerPts100Delta >= 0 ? "+" : ""}${h.vsTallerPts100Delta.toFixed(1)}` : "—"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </div>

          <details className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <summary className="text-sm font-bold cursor-pointer">Full Top-{topN} Rotation Audit Table ({team})</summary>
            <div className="overflow-x-auto mt-3">
              <table className="w-full text-xs sm:text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-400/25 uppercase opacity-75">
                    <th className="py-1.5 pr-2">Player</th>
                    <th className="py-1.5 pr-2">Archetype</th>
                    <th className="py-1.5 pr-2">MPG</th>
                    <th className="py-1.5 pr-2">NetRtg</th>
                    <th className="py-1.5 pr-2">Rim</th>
                    <th className="py-1.5 pr-2">3PT</th>
                    <th className="py-1.5 pr-2">Clutch FT</th>
                    <th className="py-1.5">Resilience</th>
                  </tr>
                </thead>
                <tbody>
                  {audit.rosterAuditDf.map((r) => (
                    <tr key={r.playerId} className="border-b border-slate-400/10 tabular-num">
                      <td className="py-1.5 pr-2 font-semibold">{r.playerName}</td>
                      <td className="py-1.5 pr-2">{r.archetype}</td>
                      <td className="py-1.5 pr-2">{r.minPerGame.toFixed(1)}</td>
                      <td className="py-1.5 pr-2">{r.shrunkNetRating >= 0 ? "+" : ""}{r.shrunkNetRating.toFixed(1)}</td>
                      <td className="py-1.5 pr-2">{r.isRimProtector ? "✓" : "—"}</td>
                      <td className="py-1.5 pr-2">{r.isPerimeterShooter ? "✓" : "—"}</td>
                      <td className="py-1.5 pr-2">{(r.shrunkClutchFtPct * 100).toFixed(1)}%</td>
                      <td className="py-1.5">{r.staminaResilience >= 0 ? "+" : ""}{r.staminaResilience.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </div>
  );
};
