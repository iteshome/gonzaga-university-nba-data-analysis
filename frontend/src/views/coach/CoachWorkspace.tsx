import React, { useEffect, useState } from "react";
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { CoachSidelineBundleResponse, CoachTab, SlateResponse } from "../../api/types";
import { PinnedGameBar } from "../../components/layout/PinnedGameBar";
import { useDebouncedClock } from "../../hooks/useDebouncedClock";
import { useLivePolling } from "../../hooks/useLivePolling";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { EndGameCopilot } from "./EndGameCopilot";
import { MatchupsAndRotations } from "./MatchupsAndRotations";
import { OnCourtAndSubs } from "./OnCourtAndSubs";
import { ScoutingCard } from "./ScoutingCard";
import { SidelineDecisionStrip } from "./SidelineDecisionStrip";

interface CoachWorkspaceProps {
  teams: string[];
}

export const CoachWorkspace: React.FC<CoachWorkspaceProps> = ({ teams }) => {
  const {
    gameId,
    coachSide,
    targetPeriod,
    targetClockSec,
    isLiveLocked,
    coachTab,
    weights,
    selectGame,
    setCoachTab,
  } = useWorkbenchStore();

  const [pollErrors, setPollErrors] = useState(0);

  const { data: slateData, refetch: refetchSlate } = useQuery({
    queryKey: ["liveSlate"],
    queryFn: () => api.get<SlateResponse>("/api/games/slate"),
    staleTime: 10000,
  });

  useEffect(() => {
    if (!gameId && slateData?.items?.[0]) {
      const first = slateData.items[0];
      selectGame(first.gameId, first.gameStatus, first.defaultTargetPeriod);
    }
  }, [gameId, slateData, selectGame]);

  const activeGameId = gameId ?? slateData?.items?.[0]?.gameId ?? null;
  const activeSlateItem = slateData?.items.find((g) => g.gameId === activeGameId);
  const { effectivePeriod, effectiveClockSec } = useDebouncedClock(
    targetPeriod,
    targetClockSec,
    isLiveLocked,
    135
  );

  const pollEnabled = activeSlateItem?.gameStatus === 2 && isLiveLocked;
  const refetchInterval = useLivePolling(pollEnabled, pollErrors);

  const {
    data: bundle,
    isFetching,
    error,
    refetch: refetchBundle,
  } = useQuery({
    queryKey: [
      "coachBundle",
      activeGameId,
      coachSide,
      effectivePeriod,
      effectiveClockSec,
      weights,
    ],
    enabled: Boolean(activeGameId),
    placeholderData: keepPreviousData,
    refetchInterval,
    queryFn: async ({ signal }) => {
      try {
        const res = await api.post<CoachSidelineBundleResponse>(
          "/api/coach/sideline-bundle",
          {
            gameId: activeGameId,
            coachSide,
            period: effectivePeriod,
            clockSec: effectiveClockSec,
            weights,
            includeEndgameSummary: true,
            includeBoundaryAnalysis: false,
          },
          signal
        );
        setPollErrors(0);
        return res;
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setPollErrors((c) => c + 1);
        }
        throw err;
      }
    },
  });

  const subViews: Array<{ id: CoachTab; label: string }> = [
    { id: "subs", label: "1. On-Court 5v5 & Subs" },
    { id: "matchups", label: "2. Matchups & Star-Rest" },
    { id: "endgame", label: "3. End-Game & Foul Co-Pilot" },
    { id: "scouting", label: "4. Opponent Scouting" },
  ];

  return (
    <div>
      <PinnedGameBar
        slateItems={slateData?.items ?? []}
        degraded={Boolean(slateData?.degraded)}
        bundle={bundle}
        isFetching={isFetching}
        onRefresh={() => {
          refetchSlate();
          refetchBundle();
        }}
      />

      <main className="workbench-cq max-w-[1440px] mx-auto px-4 py-4 space-y-5 safe-bottom-pad">
        {error && (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-3 text-sm text-rose-200">
            Feed delay or error: {(error as Error).message}. Showing last valid sideline state if available.
          </div>
        )}

        {bundle ? (
          <>
            <SidelineDecisionStrip bundle={bundle} onJumpTab={setCoachTab} />

            {/* Sub-View Pill Switcher */}
            <div className="flex flex-wrap gap-2" role="tablist" aria-label="Coach sideline detail views">
              {subViews.map((v) => {
                const active = coachTab === v.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setCoachTab(v.id)}
                    className={`touch-target px-3.5 py-2 rounded-xl text-sm font-semibold border cursor-pointer transition-colors ${
                      active
                        ? "bg-sky-500 text-slate-950 border-sky-400"
                        : "border-slate-400/30 opacity-85 hover:opacity-100"
                    }`}
                  >
                    {v.label}
                  </button>
                );
              })}
            </div>

            {coachTab === "subs" && <OnCourtAndSubs bundle={bundle} teams={teams} />}
            {coachTab === "matchups" && <MatchupsAndRotations bundle={bundle} />}
            {coachTab === "endgame" && <EndGameCopilot bundle={bundle} />}
            {coachTab === "scouting" && <ScoutingCard defaultOppTeam={bundle.oppTricode} teams={teams} />}
          </>
        ) : (
          <div className="rounded-2xl border border-slate-400/20 p-6 text-center text-sm opacity-80" style={{ backgroundColor: "var(--bg-card)" }}>
            Loading live sideline analytics engine...
          </div>
        )}
      </main>
    </div>
  );
};
