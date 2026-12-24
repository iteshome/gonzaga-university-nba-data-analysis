import React, { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, RefreshCw } from "lucide-react";
import type { CoachSidelineBundleResponse, LiveSlateItem } from "../../api/types";
import { formatClock, maxQuarterSec, periodLabel, useWorkbenchStore } from "../../store/useWorkbenchStore";

interface PinnedGameBarProps {
  slateItems: LiveSlateItem[];
  degraded: boolean;
  bundle?: CoachSidelineBundleResponse;
  isFetching: boolean;
  onRefresh: () => void;
}

export const PinnedGameBar: React.FC<PinnedGameBarProps> = ({
  slateItems,
  degraded,
  bundle,
  isFetching,
  onRefresh,
}) => {
  const {
    gameId,
    coachSide,
    targetPeriod,
    targetClockSec,
    isLiveLocked,
    selectGame,
    setCoachSide,
    setPeriod,
    setClockSec,
    stepClock,
    snapToLive,
  } = useWorkbenchStore();

  const sentinelRef = useRef<HTMLDivElement | null>(null);
  const [isStuck, setIsStuck] = useState(false);
  const [compactOpen, setCompactOpen] = useState(false);

  useEffect(() => {
    const el = sentinelRef.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      ([entry]) => {
        if (entry) {
          setIsStuck(!entry.isIntersecting);
        }
      },
      { threshold: [1] }
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const currentSlate = slateItems.find((g) => g.gameId === gameId) ?? slateItems[0];
  const gs = bundle?.gameState;
  const maxPeriodInGame = Math.max(5, gs?.maxPeriodInGame ?? 5);
  const periodOptions = Array.from({ length: maxPeriodInGame }, (_, i) => i + 1);

  const displayedPeriod = isLiveLocked && gs ? gs.period : targetPeriod;
  const displayedClock = isLiveLocked && gs ? gs.clockSec : targetClockSec;
  const qMax = maxQuarterSec(displayedPeriod);
  const inFineStepWindow =
    (displayedPeriod === 4 && displayedClock <= 300) ||
    displayedPeriod >= 5 ||
    displayedClock <= 120;
  const sliderStep = inFineStepWindow ? 1 : 15;

  const isLiveGame = currentSlate?.gameStatus === 2;
  const isPreTipoff = gs?.gameStatus === 1 && gs?.totalActions === 0;
  const margin = bundle ? bundle.ownMargin : 0;
  const marginTxt = `${margin >= 0 ? "+" : ""}${margin}`;

  return (
    <>
      <div ref={sentinelRef} className="sticky-sentinel" aria-hidden="true" />
      <div className={`pinned-gamestate-bar pinned-bar-cq ${isStuck ? "is-stuck" : ""}`}>
        {/* Compact 375px Slide-Over Row */}
        <div className="pinned-compact-only items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <select
              aria-label="Quarter"
              value={displayedPeriod}
              onChange={(e) => setPeriod(Number(e.target.value))}
              className="touch-target rounded-lg border border-slate-400/30 bg-slate-800/80 px-2 text-sm font-bold text-slate-100"
            >
              {periodOptions.map((p) => (
                <option key={p} value={p}>
                  {periodLabel(p)}
                </option>
              ))}
            </select>
            <span className="tabular-num font-bold text-base px-2 py-1 rounded-lg bg-slate-800/80">
              {formatClock(displayedClock)}
            </span>
            <button
              type="button"
              onClick={() => stepClock(-1)}
              className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer"
            >
              -1s
            </button>
            <button
              type="button"
              onClick={() => stepClock(1)}
              className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer"
            >
              +1s
            </button>
          </div>
          <button
            type="button"
            onClick={() => setCompactOpen((o) => !o)}
            className="touch-target inline-flex items-center gap-1 px-2.5 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer"
          >
            <span className="tabular-num">
              {bundle?.ownTricode ?? currentSlate?.homeTricode ?? ""} {marginTxt}
            </span>
            {compactOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </button>
        </div>

        {/* Full / Expandable Bar */}
        <div className={compactOpen ? "block mt-2 pt-2 border-t border-slate-400/20" : "pinned-full-only"}>
          <div className="flex flex-wrap items-end gap-2.5">
            {/* Game Picker */}
            <div className="flex-1 min-w-[230px]">
              <label className="block text-[12px] font-semibold uppercase tracking-wider opacity-75 mb-1">
                Game {degraded ? "· Offline 2026-27 Sample" : ""}
              </label>
              <select
                value={currentSlate?.gameId ?? ""}
                onChange={(e) => {
                  const found = slateItems.find((g) => g.gameId === e.target.value);
                  if (found) selectGame(found.gameId, found.gameStatus, found.defaultTargetPeriod);
                }}
                className="touch-target w-full rounded-xl border border-slate-400/30 px-3 text-sm font-semibold"
                style={{ backgroundColor: "var(--bg-card)", color: "var(--text-primary)" }}
              >
                {slateItems.map((g) => (
                  <option key={g.gameId} value={g.gameId}>
                    {g.label}
                  </option>
                ))}
              </select>
            </div>

            {/* Coach Side */}
            <div>
              <div className="text-[12px] font-semibold uppercase tracking-wider opacity-75 mb-1">
                Side
              </div>
              <div className="inline-flex rounded-xl border border-slate-400/30 p-0.5 gap-1">
                {(["Home", "Away"] as const).map((side) => (
                  <button
                    key={side}
                    type="button"
                    onClick={() => setCoachSide(side)}
                    className={`touch-target px-3 rounded-lg text-xs font-bold cursor-pointer ${
                      coachSide === side
                        ? "bg-sky-500 text-slate-950"
                        : "opacity-80 hover:opacity-100"
                    }`}
                  >
                    {side}
                  </button>
                ))}
              </div>
            </div>

            {/* Period Pills */}
            <div>
              <div className="text-[12px] font-semibold uppercase tracking-wider opacity-75 mb-1">
                Period
              </div>
              <div className="inline-flex flex-wrap rounded-xl border border-slate-400/30 p-0.5 gap-1">
                {periodOptions.map((p) => {
                  const active = displayedPeriod === p;
                  return (
                    <button
                      key={p}
                      type="button"
                      onClick={() => setPeriod(p)}
                      className={`touch-target px-2.5 rounded-lg text-xs font-bold cursor-pointer ${
                        active ? "bg-orange-500 text-slate-950" : "opacity-80 hover:opacity-100"
                      }`}
                    >
                      {periodLabel(p)}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Clock Left + Dual-Precision Steppers */}
            <div className="flex-1 min-w-[260px]">
              <div className="flex items-center justify-between text-[12px] font-semibold uppercase tracking-wider opacity-75 mb-0.5">
                <span>
                  Clock Left ({isLiveLocked ? "LIVE LOCKED" : isPreTipoff ? "PRE-TIPOFF" : "REPLAY SCRUB"})
                </span>
                <span className="tabular-num text-sm font-bold text-orange-400">
                  {periodLabel(displayedPeriod)} · {formatClock(displayedClock)}
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => stepClock(60)}
                  className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer shrink-0"
                  title="Back 1 minute earlier in quarter"
                >
                  +1m
                </button>
                <button
                  type="button"
                  onClick={() => stepClock(10)}
                  className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer shrink-0"
                >
                  +10s
                </button>
                <input
                  type="range"
                  aria-label="Clock seconds remaining in quarter"
                  className="sideline-range flex-1"
                  min={0}
                  max={qMax}
                  step={sliderStep}
                  // Left = 12:00 (start of quarter), Right = 0:00 (end of quarter)
                  value={qMax - displayedClock}
                  onChange={(e) => setClockSec(qMax - Number(e.target.value))}
                />
                <button
                  type="button"
                  onClick={() => stepClock(-1)}
                  className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer shrink-0"
                >
                  -1s
                </button>
                <button
                  type="button"
                  onClick={() => stepClock(-10)}
                  className="touch-target px-2 rounded-lg border border-slate-400/30 text-xs font-bold cursor-pointer shrink-0"
                >
                  -10s
                </button>
              </div>
            </div>

            {/* LIVE Snap + Refresh */}
            <div className="flex items-center gap-1.5">
              {isLiveGame && (
                <button
                  type="button"
                  onClick={() =>
                    snapToLive(gs?.period ?? currentSlate?.defaultTargetPeriod ?? 4, gs?.clockSec ?? 0)
                  }
                  className={`touch-target px-3 rounded-xl text-xs font-bold border cursor-pointer ${
                    isLiveLocked
                      ? "bg-emerald-500/20 border-emerald-400 text-emerald-300"
                      : "border-orange-400 bg-orange-500/15 text-orange-300"
                  }`}
                >
                  {isLiveLocked ? "● LIVE · 8s" : "● SNAP TO LIVE"}
                </button>
              )}
              <button
                type="button"
                onClick={onRefresh}
                aria-label="Refresh game feed"
                className="touch-target inline-flex items-center justify-center px-3 rounded-xl border border-slate-400/30 cursor-pointer"
              >
                <RefreshCw className={`w-4 h-4 ${isFetching ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>

          {/* Score & Context Strip */}
          {gs && (
            <div className="mt-2 pt-2 border-t border-slate-400/15 flex flex-wrap items-center justify-between gap-2 text-xs sm:text-sm tabular-num">
              <div className="flex flex-wrap items-center gap-2">
                <span className="px-2.5 py-1 rounded-full font-bold border border-slate-400/25">
                  {gs.awayTricode} {gs.scoreAway} – {gs.homeTricode} {gs.scoreHome}
                </span>
                <span
                  className={`px-2.5 py-1 rounded-full font-bold border ${
                    margin > 0
                      ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-300"
                      : margin < 0
                        ? "border-rose-500/40 bg-rose-500/10 text-rose-300"
                        : "border-slate-400/30"
                  }`}
                >
                  Coaching {bundle?.ownTricode} ({marginTxt})
                </span>
                <span className="px-2.5 py-1 rounded-full font-semibold border border-slate-400/25">
                  {periodLabel(gs.period)} · {gs.clockFormatted}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2 opacity-90">
                <span className="px-2.5 py-1 rounded-full border border-slate-400/25">
                  TO Left: <strong>{bundle?.ownTimeoutsRemaining ?? 0}</strong>
                </span>
                <span className="px-2.5 py-1 rounded-full border border-slate-400/25">
                  Opp Run: <strong>{bundle?.oppRecentRun ?? 0}-0</strong>
                </span>
                {((coachSide === "Home" && gs.awayInBonus === 1) ||
                  (coachSide === "Away" && gs.homeInBonus === 1)) && (
                  <span className="px-2.5 py-1 rounded-full font-bold bg-amber-500/15 border border-amber-400/40 text-amber-300">
                    OPP IN BONUS
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </>
  );
};
