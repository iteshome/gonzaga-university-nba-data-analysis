import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { GmSwapSimulationResponse } from "../../api/types";

interface TradeSwapSimulatorProps {
  teams: string[];
  season: string;
}

interface PoolPlayer {
  playerId: number;
  playerName: string;
  teamTricode: string;
  archetype: string;
  minPerGame: number;
  shrunkNetRating: number;
}

export const TradeSwapSimulator: React.FC<TradeSwapSimulatorProps> = ({ teams, season }) => {
  const [ownTeam, setOwnTeam] = useState(teams.includes("LAL") ? "LAL" : (teams[0] ?? "OKC"));
  const [outId, setOutId] = useState<number | null>(null);
  const [inId, setInId] = useState<number | null>(null);
  const defaultRivals = ["OKC", "BOS", "CLE", "DEN"].filter((t) => t !== ownTeam && teams.includes(t));

  const { data: ownPool } = useQuery({
    queryKey: ["gmOwnPool", season, ownTeam],
    queryFn: () =>
      api.get<PoolPlayer[]>(
        `/api/gm/player-pool?season_year=${encodeURIComponent(season)}&team_tricode=${encodeURIComponent(ownTeam)}&rotation_only=true`
      ),
  });

  const { data: extPool } = useQuery({
    queryKey: ["gmExtPool", season, ownTeam],
    queryFn: () =>
      api.get<PoolPlayer[]>(
        `/api/gm/player-pool?season_year=${encodeURIComponent(season)}&exclude_team=${encodeURIComponent(ownTeam)}&min_mpg=14`
      ),
  });

  useEffect(() => {
    if (ownPool && ownPool.length > 0) {
      setOutId(ownPool[Math.min(ownPool.length - 1, 7)]?.playerId ?? ownPool[0]?.playerId ?? null);
    }
  }, [ownPool]);

  useEffect(() => {
    if (extPool && extPool.length > 0) {
      setInId(extPool[0]?.playerId ?? null);
    }
  }, [extPool]);

  const { data: sim } = useQuery({
    queryKey: ["gmSwapSim", ownTeam, outId, inId, season, defaultRivals],
    enabled: Boolean(outId && inId),
    queryFn: () =>
      api.post<GmSwapSimulationResponse>("/api/gm/simulate-swap", {
        ownTeam,
        outPlayerId: outId,
        inPlayerId: inId,
        seasonYear: season,
        rivalTeams: defaultRivals,
        topNRotation: 9,
      }),
  });

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Your Franchise</label>
          <select value={ownTeam} onChange={(e) => setOwnTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {teams.map((t) => <option key={t} value={t}>{t}</option>)}
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Outgoing Player</label>
          <select value={outId ?? ""} onChange={(e) => setOutId(Number(e.target.value))} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {(ownPool ?? []).slice(0, 10).map((p) => (
              <option key={p.playerId} value={p.playerId}>
                {p.playerName} ({p.archetype}, {p.minPerGame.toFixed(1)}m)
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-bold uppercase opacity-75 mb-1">Incoming Trade / FA Target</label>
          <select value={inId ?? ""} onChange={(e) => setInId(Number(e.target.value))} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold" style={{ backgroundColor: "var(--bg-card)" }}>
            {(extPool ?? []).map((p) => (
              <option key={p.playerId} value={p.playerId}>
                {p.playerName} ({p.teamTricode} · {p.archetype}, {p.shrunkNetRating >= 0 ? "+" : ""}{p.shrunkNetRating.toFixed(1)})
              </option>
            ))}
          </select>
        </div>
      </div>

      {sim && (
        <>
          <div className="kpi-grid-auto">
            {[
              { k: "Closing Score Δ", v: `${sim.closingScoreDelta >= 0 ? "+" : ""}${sim.closingScoreDelta.toFixed(2)}`, s: "Rim + 3PT + FT" },
              { k: "Viable Balanced 5s Δ", v: `${sim.viableBalancedDelta >= 0 ? "+" : ""}${sim.viableBalancedDelta}`, s: `${String(sim.beforeSummary.viableBalancedCount)} → ${String(sim.afterSummary.viableBalancedCount)} combos` },
              { k: "Player NetRtg Δ", v: `${sim.netRtgDelta >= 0 ? "+" : ""}${sim.netRtgDelta.toFixed(2)}`, s: "Shrunk per-100" },
              { k: "Stamina Resilience Δ", v: `${sim.resilienceDelta >= 0 ? "+" : ""}${sim.resilienceDelta.toFixed(2)}`, s: "Tired-shot hold" },
              { k: "Clutch FT% Δ", v: `${sim.clutchFtDelta >= 0 ? "+" : ""}${(sim.clutchFtDelta * 100).toFixed(1)}%`, s: "EB shrunk FT" },
            ].map((m) => (
              <div key={m.k} className="rounded-xl border border-slate-400/20 p-3 tabular-num" style={{ backgroundColor: "var(--bg-card)" }}>
                <div className="text-xs font-semibold uppercase opacity-75">{m.k}</div>
                <div className="text-lg font-bold mt-1">{m.v}</div>
                <div className="text-xs opacity-75">{m.s}</div>
              </div>
            ))}
          </div>

          {sim.guardrailRepaired && (
            <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-4 py-3 text-sm font-semibold text-emerald-200">
              Guardrail Repair: Adding {String(sim.inPlayer.playerName)} unlocks balanced closing lineups for {ownTeam} where zero previously passed all 3 guardrails!
            </div>
          )}

          <section className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <h3 className="text-base font-bold mb-2">Contender Playoff Matchup Fit</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs sm:text-sm text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-400/25 uppercase opacity-75">
                    <th className="py-1.5 pr-3">Rival</th>
                    <th className="py-1.5 pr-3">Vulnerability</th>
                    <th className="py-1.5 pr-3">Primary Weakness</th>
                    <th className="py-1.5 pr-3">Guard Ht Edge</th>
                    <th className="py-1.5">Verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {sim.contenderFitDf.map((r) => (
                    <tr key={r.rival} className="border-b border-slate-400/10 tabular-num">
                      <td className="py-2 pr-3 font-bold">{r.rival}</td>
                      <td className="py-2 pr-3">{r.rivalVulnerabilityScore.toFixed(1)}</td>
                      <td className="py-2 pr-3">{r.rivalPrimaryWeakness}</td>
                      <td className="py-2 pr-3">{r.inHeightEdgeVsRivalGuardsIn >= 0 ? "+" : ""}{r.inHeightEdgeVsRivalGuardsIn.toFixed(1)}&quot;</td>
                      <td className="py-2 font-semibold text-sky-300">{r.matchupVerdict}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
};
