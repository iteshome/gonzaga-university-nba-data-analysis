import React, { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Users, Wrench, X } from "lucide-react";
import { api } from "../../api/client";
import type {
  CoachSidelineBundleResponse,
  OnCourtPlayerRow,
  SubstitutionRecommendResponse,
} from "../../api/types";
import { GuardrailBadge } from "../../components/viz/GuardrailBadge";
import { HydrationMeter } from "../../components/viz/HydrationMeter";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";

interface OnCourtAndSubsProps {
  bundle: CoachSidelineBundleResponse;
  teams: string[];
}

const FoulPips: React.FC<{ fouls: number }> = ({ fouls }) => {
  const clamped = Math.max(0, Math.min(6, fouls));
  return (
    <div className="inline-flex items-center gap-1" title={`${clamped}/6 Personal Fouls`}>
      <span className="flex gap-0.5" aria-hidden="true">
        {Array.from({ length: 6 }, (_, i) => (
          <span
            key={i}
            className={`w-2 h-2 rounded-full ${
              i < clamped ? (clamped >= 4 ? "bg-rose-400" : "bg-amber-400") : "bg-slate-600/50"
            }`}
          />
        ))}
      </span>
      <span className="tabular-num text-xs font-bold">{clamped} PF</span>
    </div>
  );
};

const UnitPanel: React.FC<{
  title: string;
  players: OnCourtPlayerRow[];
  balanceBadge?: string;
}> = ({ title, players, balanceBadge }) => (
  <div
    className="rounded-2xl border border-slate-400/20 p-4"
    style={{ backgroundColor: "var(--bg-card)" }}
  >
    <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
      <h3 className="text-base font-bold">{title}</h3>
      {balanceBadge && (
        <span className="text-xs font-semibold px-2.5 py-1 rounded-full border border-slate-400/30">
          {balanceBadge}
        </span>
      )}
    </div>

    <div className="space-y-2.5">
      {players.map((p) => (
        <div
          key={p.playerId}
          className="rounded-xl border border-slate-400/15 p-2.5 flex flex-wrap items-center justify-between gap-3"
          style={{ backgroundColor: "var(--bg-surface)" }}
        >
          <div className="min-w-[165px]">
            <div className="font-bold text-sm flex items-center gap-1.5">
              <span>{p.playerName}</span>
              {p.isStar && (
                <span className="px-1.5 py-0.2 rounded text-[11px] font-bold bg-amber-500/20 text-amber-300 border border-amber-400/40">
                  STAR
                </span>
              )}
            </div>
            <div className="text-xs opacity-80 mt-0.5 tabular-num">
              {p.archetype} · {p.heightFormatted}
              {p.wingspanInches ? ` / ${p.wingspanInches.toFixed(1)}" WS` : ""} · {p.contMin.toFixed(1)}m stint
            </div>
          </div>

          <div className="flex items-center gap-3 ml-auto">
            <FoulPips fouls={p.fouls} />
            <HydrationMeter score={p.gatoradeScore} tier={p.hydrationTier} />
          </div>
        </div>
      ))}
    </div>
  </div>
);

export const OnCourtAndSubs: React.FC<OnCourtAndSubsProps> = ({ bundle, teams }) => {
  const { weights } = useWorkbenchStore();
  const sub = bundle.substitution;

  const [allSwapsOpen, setAllSwapsOpen] = useState(false);
  const [inactiveOpen, setInactiveOpen] = useState(false);
  const [sandboxOpen, setSandboxOpen] = useState(false);

  const swapsDlgRef = useRef<HTMLDialogElement | null>(null);
  const inactDlgRef = useRef<HTMLDialogElement | null>(null);
  const sbDlgRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = swapsDlgRef.current;
    if (!dlg) return;
    if (allSwapsOpen && !dlg.open) dlg.showModal();
    else if (!allSwapsOpen && dlg.open) dlg.close();
  }, [allSwapsOpen]);

  useEffect(() => {
    const dlg = inactDlgRef.current;
    if (!dlg) return;
    if (inactiveOpen && !dlg.open) dlg.showModal();
    else if (!inactiveOpen && dlg.open) dlg.close();
  }, [inactiveOpen]);

  useEffect(() => {
    const dlg = sbDlgRef.current;
    if (!dlg) return;
    if (sandboxOpen && !dlg.open) dlg.showModal();
    else if (!sandboxOpen && dlg.open) dlg.close();
  }, [sandboxOpen]);

  // Pre-tipoff mismatch fallback
  const { data: preTipMismatches } = useQuery({
    queryKey: ["preTipMismatches", bundle.ownTricode, bundle.oppTricode],
    enabled: bundle.substitutionStatus === "PRE_TIPOFF",
    queryFn: () =>
      api.get<Array<Record<string, unknown>>>(
        `/api/lab/mismatches?season_year=2026-27&own_team=${encodeURIComponent(bundle.ownTricode)}&opp_team=${encodeURIComponent(bundle.oppTricode)}&min_style_sim=0.52&min_height_adv=1.5`
      ),
  });

  // All swaps (fetched lazily when drawer opens)
  const { data: allSwapsData } = useQuery({
    queryKey: ["allSwaps", bundle.gameState.gameId, bundle.coachSide, bundle.gameState.period, bundle.gameState.clockSec, weights],
    enabled: allSwapsOpen && bundle.gameState.homeOnIds.length === 5 && bundle.gameState.awayOnIds.length === 5,
    queryFn: () =>
      api.post<SubstitutionRecommendResponse>("/api/substitutions/recommend", {
        seasonYear: "2026-27",
        ownTeam: bundle.ownTricode,
        oppTeam: bundle.oppTricode,
        ownOnIds: bundle.coachSide === "Home" ? bundle.gameState.homeOnIds : bundle.gameState.awayOnIds,
        oppOnIds: bundle.coachSide === "Home" ? bundle.gameState.awayOnIds : bundle.gameState.homeOnIds,
        playerFatigueState: bundle.gameState.fatigueState,
        gamePeriod: bundle.gameState.period,
        clockSec: bundle.gameState.clockSec,
        scoreMargin: bundle.ownMargin,
        activeOwnIds: bundle.coachSide === "Home" ? bundle.gameState.homeActiveIds : bundle.gameState.awayActiveIds,
        activeOppIds: bundle.coachSide === "Home" ? bundle.gameState.awayActiveIds : bundle.gameState.homeActiveIds,
        foulsMap: bundle.gameState.foulsMap,
        weights,
        includeAllSwaps: true,
      }),
  });

  // Manual 5v5 Sandbox State
  const [sbOwnTeam, setSbOwnTeam] = useState(bundle.ownTricode || "OKC");
  const [sbOppTeam, setSbOppTeam] = useState(bundle.oppTricode || "BOS");
  const [sbOwnIds, setSbOwnIds] = useState<number[]>([]);
  const [sbOppIds, setSbOppIds] = useState<number[]>([]);

  const { data: sbOwnPool } = useQuery({
    queryKey: ["sbPool", sbOwnTeam],
    enabled: sandboxOpen,
    queryFn: () => api.get<Array<{ playerId: number; playerName: string; archetype: string; heightFormatted: string }>>(`/api/gm/player-pool?season_year=2026-27&team_tricode=${encodeURIComponent(sbOwnTeam)}&rotation_only=true`),
  });
  const { data: sbOppPool } = useQuery({
    queryKey: ["sbPool", sbOppTeam],
    enabled: sandboxOpen,
    queryFn: () => api.get<Array<{ playerId: number; playerName: string; archetype: string; heightFormatted: string }>>(`/api/gm/player-pool?season_year=2026-27&team_tricode=${encodeURIComponent(sbOppTeam)}&rotation_only=true`),
  });

  useEffect(() => {
    if (sbOwnPool && sbOwnPool.length >= 5) {
      setSbOwnIds(sbOwnPool.slice(0, 5).map((p) => p.playerId));
    }
  }, [sbOwnPool]);

  useEffect(() => {
    if (sbOppPool && sbOppPool.length >= 5) {
      setSbOppIds(sbOppPool.slice(0, 5).map((p) => p.playerId));
    }
  }, [sbOppPool]);

  const { data: sbResult } = useQuery({
    queryKey: ["sbRecommend", sbOwnTeam, sbOppTeam, sbOwnIds, sbOppIds, weights],
    enabled: sandboxOpen && sbOwnIds.length === 5 && sbOppIds.length === 5,
    queryFn: () =>
      api.post<SubstitutionRecommendResponse>("/api/substitutions/recommend", {
        seasonYear: "2026-27",
        ownTeam: sbOwnTeam,
        oppTeam: sbOppTeam,
        ownOnIds: sbOwnIds,
        oppOnIds: sbOppIds,
        gamePeriod: bundle.gameState.period,
        clockSec: bundle.gameState.clockSec,
        weights,
        includeAllSwaps: false,
      }),
  });

  const toggleSandboxPlayer = (pid: number, current: number[], setter: (ids: number[]) => void) => {
    if (current.includes(pid)) {
      setter(current.filter((id) => id !== pid));
    } else if (current.length < 5) {
      setter([...current, pid]);
    }
  };

  if (bundle.substitutionStatus === "PRE_TIPOFF") {
    return (
      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <h3 className="text-base font-bold mb-2">Pre-Game Same-Type Physical Mismatch Scout</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 text-xs uppercase opacity-75">
                <th className="py-2 pr-3">Own Player</th>
                <th className="py-2 pr-3">Ht / WS</th>
                <th className="py-2 pr-3">Opp Target</th>
                <th className="py-2 pr-3">Ht Edge</th>
                <th className="py-2">Speed Δ</th>
              </tr>
            </thead>
            <tbody>
              {(preTipMismatches ?? []).slice(0, 12).map((row, idx) => (
                <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-2 pr-3 font-semibold">{String(row.ownPlayer)}</td>
                  <td className="py-2 pr-3">{String(row.ownHeight)} · {row.ownWingspanIn ? `${Number(row.ownWingspanIn).toFixed(1)}"` : "—"}</td>
                  <td className="py-2 pr-3">{String(row.oppPlayer)} ({String(row.oppHeight)})</td>
                  <td className="py-2 pr-3 font-bold text-emerald-300">+{Number(row.heightAdvIn ?? 0).toFixed(1)}"</td>
                  <td className="py-2">{Number(row.speedDiffMph ?? 0).toFixed(2)} mph</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {sub?.warning && (
        <div className="rounded-xl border border-amber-400/40 bg-amber-500/15 px-4 py-2.5 text-sm text-amber-200">
          Warning: {sub.warning} ({sub.unmatchedPlayerIds.length} player IDs not in 2026-27 profile index; showing live fatigue placeholders).
        </div>
      )}

      {sub ? (
        <>
          <div className="split-2col">
            <UnitPanel
              title={`${bundle.ownTricode} On Court (Your 5)`}
              players={sub.ownOnCourt}
              balanceBadge={`${sub.context.ownRimProtectorsOn} Rim · ${sub.context.ownShootersOn} 3PT · Avg Hyd ${sub.context.ownAvgGatorade.toFixed(0)}`}
            />
            <UnitPanel
              title={`${bundle.oppTricode} On Court (Opponent 5)`}
              players={sub.oppOnCourt}
              balanceBadge={`${sub.context.oppStarsOn} Stars On · Opp Net ${sub.context.oppAvgNet >= 0 ? "+" : ""}${sub.context.oppAvgNet.toFixed(1)}`}
            />
          </div>

          {/* Top Guardrail-Verified Substitutions */}
          <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
              <h3 className="text-base font-bold">Top Recommended Bench Substitutions</h3>
              <button
                type="button"
                onClick={() => setAllSwapsOpen(true)}
                className="touch-target px-3 py-1.5 rounded-xl text-xs font-bold border border-slate-400/30 cursor-pointer"
              >
                Show All Swap Pairs
              </button>
            </div>

            {sub.topSubInRecommendations.length === 0 ? (
              <p className="text-sm opacity-75">No eligible active bench swap recommendations at this timestamp.</p>
            ) : (
              <div className="space-y-2.5">
                {sub.topSubInRecommendations.slice(0, 6).map((sw, idx) => (
                  <div
                    key={`${sw.subInId}-${sw.subOutId}`}
                    className="rounded-xl border border-slate-400/20 p-3 flex flex-col gap-2"
                    style={{ backgroundColor: "var(--bg-surface)" }}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-sm sm:text-base font-bold tabular-num">
                        <span className="text-orange-400 mr-2">#{idx + 1}</span>
                        IN: {sw.subIn} ({sw.subInArch}, Hyd {sw.subInGatorade.toFixed(0)}) ⇄ OUT: {sw.subOut} (Hyd {sw.subOutGatorade.toFixed(0)})
                      </div>
                      <div className="flex flex-wrap items-center gap-2">
                        <span className={`tabular-num text-sm font-bold px-2.5 py-0.5 rounded-lg ${sw.estNetSwing100 >= 0 ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/15 text-rose-300"}`}>
                          {sw.estNetSwing100 >= 0 ? "+" : ""}{sw.estNetSwing100.toFixed(2)} Net/100
                        </span>
                        <GuardrailBadge
                          rimProtectorsAfter={sw.rimProtectorsAfter}
                          shootersAfter={sw.shootersAfter}
                          guardrailPenalty={sw.guardrailPenalty}
                          guardrailFlags={sw.guardrailFlags}
                        />
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {sw.rationale
                        .split("|")
                        .map((part) => part.trim())
                        .filter(Boolean)
                        .map((tag, ti) => (
                          <span key={ti} className="text-xs px-2 py-0.5 rounded-md bg-slate-700/50 border border-slate-400/20">
                            {tag}
                          </span>
                        ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </>
      ) : (
        <div className="rounded-2xl border border-slate-400/20 p-4 text-sm opacity-85" style={{ backgroundColor: "var(--bg-card)" }}>
          Waiting for 5v5 lineup lock ({bundle.gameState.homeOnIds.length} vs {bundle.gameState.awayOnIds.length} detected).
        </div>
      )}

      {/* Tier-3 Utility Drawer Triggers */}
      <div className="flex flex-wrap gap-3">
        <button
          type="button"
          onClick={() => setInactiveOpen(true)}
          className="touch-target inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold border border-slate-400/30 cursor-pointer"
        >
          <Users className="w-4 h-4" />
          <span>
            Inactive / Out ({bundle.ownTricode}: {bundle.coachSide === "Home" ? bundle.gameState.homeInactive.length : bundle.gameState.awayInactive.length} · {bundle.oppTricode}: {bundle.coachSide === "Home" ? bundle.gameState.awayInactive.length : bundle.gameState.homeInactive.length})
          </span>
        </button>

        <button
          type="button"
          onClick={() => setSandboxOpen(true)}
          className="touch-target inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold border border-slate-400/30 cursor-pointer"
        >
          <Wrench className="w-4 h-4" />
          <span>Open Manual 5v5 Lineup Sandbox</span>
        </button>
      </div>

      {/* All Swaps Drawer */}
      <dialog ref={swapsDlgRef} onClose={() => setAllSwapsOpen(false)} className="sideline-sheet w-[min(95vw,760px)] p-5">
        <div className="flex items-center justify-between pb-3 border-b border-slate-400/20">
          <h3 className="text-lg font-bold">All Active Bench Swap Combinations</h3>
          <button type="button" onClick={() => setAllSwapsOpen(false)} className="touch-target px-2 rounded-xl border border-slate-400/30 cursor-pointer">
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-sm text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-400/25 text-xs uppercase opacity-75">
                <th className="py-2 pr-3">Sub In</th>
                <th className="py-2 pr-3">Sub Out</th>
                <th className="py-2 pr-3">Est Swing</th>
                <th className="py-2">Guardrails</th>
              </tr>
            </thead>
            <tbody>
              {(allSwapsData?.allSwapRecommendations ?? []).map((row, idx) => (
                <tr key={idx} className="border-b border-slate-400/10 tabular-num">
                  <td className="py-2 pr-3 font-semibold">{row.subIn} ({row.subInGatorade.toFixed(0)})</td>
                  <td className="py-2 pr-3">{row.subOut} ({row.subOutGatorade.toFixed(0)})</td>
                  <td className="py-2 pr-3 font-bold">{row.estNetSwing100 >= 0 ? "+" : ""}{row.estNetSwing100.toFixed(2)}</td>
                  <td className="py-2">
                    <GuardrailBadge rimProtectorsAfter={row.rimProtectorsAfter} shootersAfter={row.shootersAfter} guardrailPenalty={row.guardrailPenalty} guardrailFlags={row.guardrailFlags} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </dialog>

      {/* Inactive Players Drawer */}
      <dialog ref={inactDlgRef} onClose={() => setInactiveOpen(false)} className="sideline-sheet w-[min(94vw,620px)] p-5">
        <div className="flex items-center justify-between pb-3 border-b border-slate-400/20">
          <h3 className="text-lg font-bold">Inactive / Filtered Out Players</h3>
          <button type="button" onClick={() => setInactiveOpen(false)} className="touch-target px-2 rounded-xl border border-slate-400/30 cursor-pointer">
            <X className="w-5 h-5" />
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4 text-sm">
          <div>
            <h4 className="font-bold mb-2">{bundle.gameState.homeTricode} (Home)</h4>
            <ul className="space-y-1 opacity-85">
              {bundle.gameState.homeInactive.length === 0 ? <li>None</li> : bundle.gameState.homeInactive.map((p) => <li key={p.playerId}>{p.name} ({p.reason})</li>)}
            </ul>
          </div>
          <div>
            <h4 className="font-bold mb-2">{bundle.gameState.awayTricode} (Away)</h4>
            <ul className="space-y-1 opacity-85">
              {bundle.gameState.awayInactive.length === 0 ? <li>None</li> : bundle.gameState.awayInactive.map((p) => <li key={p.playerId}>{p.name} ({p.reason})</li>)}
            </ul>
          </div>
        </div>
      </dialog>

      {/* Manual 5v5 Sandbox Drawer */}
      <dialog ref={sbDlgRef} onClose={() => setSandboxOpen(false)} className="sideline-sheet w-[min(96vw,840px)] p-5">
        <div className="flex items-center justify-between pb-3 border-b border-slate-400/20">
          <div>
            <h3 className="text-lg font-bold">Manual 5v5 Lineup Sandbox</h3>
            <p className="text-xs opacity-75">Tap up to 5 players per team to test guardrail-enforced substitutions.</p>
          </div>
          <button type="button" onClick={() => setSandboxOpen(false)} className="touch-target px-2 rounded-xl border border-slate-400/30 cursor-pointer">
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-4">
          <div>
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Your Team</label>
            <select value={sbOwnTeam} onChange={(e) => setSbOwnTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold mb-2" style={{ backgroundColor: "var(--bg-card)" }}>
              {teams.map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
            <div className="text-xs mb-1.5 font-semibold">Selected: {sbOwnIds.length}/5</div>
            <div className="flex flex-wrap gap-1.5 max-h-44 overflow-y-auto">
              {(sbOwnPool ?? []).map((p) => {
                const on = sbOwnIds.includes(p.playerId);
                return (
                  <button key={p.playerId} type="button" onClick={() => toggleSandboxPlayer(p.playerId, sbOwnIds, setSbOwnIds)} className={`touch-target px-2.5 py-1 rounded-lg text-xs font-semibold border cursor-pointer ${on ? "bg-orange-500 text-slate-950 border-orange-400" : "border-slate-400/30"}`}>
                    {p.playerName}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <label className="block text-xs font-bold uppercase opacity-75 mb-1">Opponent Team</label>
            <select value={sbOppTeam} onChange={(e) => setSbOppTeam(e.target.value)} className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold mb-2" style={{ backgroundColor: "var(--bg-card)" }}>
              {teams.map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
            <div className="text-xs mb-1.5 font-semibold">Selected: {sbOppIds.length}/5</div>
            <div className="flex flex-wrap gap-1.5 max-h-44 overflow-y-auto">
              {(sbOppPool ?? []).map((p) => {
                const on = sbOppIds.includes(p.playerId);
                return (
                  <button key={p.playerId} type="button" onClick={() => toggleSandboxPlayer(p.playerId, sbOppIds, setSbOppIds)} className={`touch-target px-2.5 py-1 rounded-lg text-xs font-semibold border cursor-pointer ${on ? "bg-sky-500 text-slate-950 border-sky-400" : "border-slate-400/30"}`}>
                    {p.playerName}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {sbResult && sbResult.topSubInRecommendations.length > 0 && (
          <div className="mt-4 pt-3 border-t border-slate-400/20 space-y-2">
            <h4 className="text-sm font-bold">Top Sandbox Swaps</h4>
            {sbResult.topSubInRecommendations.slice(0, 5).map((sw, idx) => (
              <div key={idx} className="flex flex-wrap items-center justify-between gap-2 text-xs p-2 rounded-lg border border-slate-400/20">
                <span className="font-bold">IN: {sw.subIn} ⇄ OUT: {sw.subOut}</span>
                <div className="flex items-center gap-2">
                  <span className="tabular-num font-bold">{sw.estNetSwing100 >= 0 ? "+" : ""}{sw.estNetSwing100.toFixed(2)}</span>
                  <GuardrailBadge rimProtectorsAfter={sw.rimProtectorsAfter} shootersAfter={sw.shootersAfter} guardrailPenalty={sw.guardrailPenalty} guardrailFlags={sw.guardrailFlags} />
                </div>
              </div>
            ))}
          </div>
        )}
      </dialog>
    </div>
  );
};
