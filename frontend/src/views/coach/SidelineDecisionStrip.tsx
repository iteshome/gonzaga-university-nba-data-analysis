import React from "react";
import type { CoachSidelineBundleResponse, CoachTab } from "../../api/types";
import { DecisionCard, type CardTone } from "../../components/viz/DecisionCard";
import { GuardrailBadge } from "../../components/viz/GuardrailBadge";

interface SidelineDecisionStripProps {
  bundle: CoachSidelineBundleResponse;
  onJumpTab: (tab: CoachTab) => void;
}

export const SidelineDecisionStrip: React.FC<SidelineDecisionStripProps> = ({
  bundle,
  onJumpTab,
}) => {
  const { gameState: gs, substitution: sub, timeoutTrigger: toTrig, attackAlerts, starRestAlert, endgameQuickCall, foulTargetsQuick } = bundle;

  // Card 1: Next Substitution Call
  const bestSwap = sub?.topSubInRecommendations?.[0];
  let subHeadline = "Waiting for 5v5 Lock";
  let subBadge: string = bundle.substitutionStatus;
  let subSummary = `Detected ${gs.homeOnIds.length}v${gs.awayOnIds.length} on floor at ${gs.clockFormatted}.`;
  let subTone: CardTone = "amber";

  if (bundle.substitutionStatus === "PRE_TIPOFF") {
    subHeadline = "Pre-Tipoff Matchup Scout";
    subBadge = "PRE-TIPOFF";
    subSummary = `${bundle.ownTricode} vs ${bundle.oppTricode} has not tipped off. Check physical upgrades below.`;
    subTone = "blue";
  } else if (bestSwap) {
    subHeadline = `IN: ${bestSwap.subIn} ⇄ OUT: ${bestSwap.subOut}`;
    subBadge = `${bestSwap.estNetSwing100 >= 0 ? "+" : ""}${bestSwap.estNetSwing100.toFixed(2)} NET/100`;
    subSummary = `Hydration ${bestSwap.subOutGatorade.toFixed(0)} → ${bestSwap.subInGatorade.toFixed(0)} · Target: ${bestSwap.targetOpp}`;
    subTone = bestSwap.estNetSwing100 >= 1.5 ? "green" : "blue";
  } else if (bundle.substitutionStatus === "UNMATCHED_ROSTER") {
    subHeadline = "Unmapped Two-Way Lineup";
    subBadge = "ROSTER WARN";
    subSummary = "Active rotation players missing from 2026-27 profile index; showing partial court cards.";
    subTone = "amber";
  }

  // Card 2: Timeout & Matchup Radar
  let radBadge = "HOLD";
  let radHeadline = "Hold Timeouts — Lineup Fresh";
  let radSummary = `5-Man Hydration Avg: ${toTrig ? toTrig.avgHydration.toFixed(1) : "—"} · Opp Run: ${bundle.oppRecentRun}-0 · ${bundle.ownTimeoutsRemaining} TO left.`;
  let radTone: CardTone = "blue";
  let radTarget: CoachTab = "matchups";

  if (toTrig?.shouldCallTimeout) {
    radBadge = toTrig.urgency;
    radHeadline = `CALL TIMEOUT (+${toTrig.estimatedHydrationGain.toFixed(1)} Hydration)`;
    radSummary = `${toTrig.rationale} (Avg ${toTrig.avgHydration.toFixed(1)} · Opp ${bundle.oppRecentRun}-0 · ${toTrig.timeoutsRemaining} TO)`;
    radTone = toTrig.urgency === "HIGH" ? "red" : "amber";
    radTarget = "subs";
  } else if (attackAlerts.length > 0 && attackAlerts[0]) {
    const a = attackAlerts[0];
    radBadge = "EXPLOIT";
    radHeadline = `ATTACK: ${a.attackerName} vs ${a.defenderName}`;
    radSummary = `${a.heightDeltaIn >= 0 ? "+" : ""}${a.heightDeltaIn.toFixed(1)}" size edge · +${(a.expectedEfgBoost * 100).toFixed(1)}% eFG · +${a.expectedPts100Boost.toFixed(1)} Pts/100`;
    radTone = "green";
    radTarget = "matchups";
  } else if (starRestAlert?.alert) {
    radBadge = "PRE-STAGE";
    radHeadline = "Opp Star-Rest Window Soon";
    radSummary = starRestAlert.alertMessage;
    radTone = "amber";
    radTarget = "matchups";
  }

  // Card 3: Clutch / Rotation Call
  let endBadge = gs.isClutchWindow ? "CLUTCH ACTIVE" : "PRE-CLUTCH";
  let endHeadline = "Pre-Clutch Rotation Control";
  let endSummary = "End-Game Co-Pilot unlocks automatically inside Q4 5:00 & OT.";
  let endTone: CardTone = "blue";

  if (gs.isClutchWindow && endgameQuickCall) {
    const strat = endgameQuickCall.strategySummary;
    const topPlay = strat?.top_recommendation;
    const bt = foulTargetsQuick?.bestFoulTarget as Record<string, unknown> | undefined;
    const bi = foulTargetsQuick?.bestInbounder as Record<string, unknown> | undefined;

    if (endgameQuickCall.foulUp3) {
      const u3 = endgameQuickCall.foulUp3;
      endBadge = u3.recommendation === "FOUL_UP_3" ? "FOUL UP 3" : "DEFEND";
      endHeadline = `${u3.recommendation.replace(/_/g, " ")} (${(u3.wpDelta * 100).toFixed(1)}% WPΔ)`;
    } else if (endgameQuickCall.trailingFoul) {
      const tf = endgameQuickCall.trailingFoul;
      endBadge = tf.recommendation === "INTENTIONAL_FOUL" ? "FOUL NOW" : "DEFEND";
      endHeadline = `${tf.recommendation.replace(/_/g, " ")} (${(tf.wpDelta * 100 >= 0 ? "+" : "")}${(tf.wpDelta * 100).toFixed(1)}% WPΔ)`;
    } else if (topPlay) {
      endBadge = topPlay.paceTier.toUpperCase();
      endHeadline = `Pace: ${topPlay.strategy} (${(topPlay.expectedWPDelta * 100 >= 0 ? "+" : "")}${(topPlay.expectedWPDelta * 100).toFixed(1)}% ΔWP)`;
    }

    const wpStr = strat ? `Model WP ${(strat.model_wp * 100).toFixed(1)}%` : "";
    const ftName = bt?.playerName ? `Foul: ${String(bt.playerName)} (${(Number(bt.shrunkClutchFtPct ?? 0.78) * 100).toFixed(0)}%)` : "";
    const inbName = bi?.playerName ? `Inbound: ${String(bi.playerName)}` : "";
    endSummary = [wpStr, ftName, inbName].filter(Boolean).join(" · ") || endSummary;
    endTone = "amber";
  } else if (sub?.context?.isStarRestingWindow) {
    endBadge = "STARS OFF";
    endHeadline = `${bundle.oppTricode} Resting Stars Now`;
    endSummary = `Resting: ${sub.context.oppStarsResting.join(", ")}. Opp NetRtg ${sub.context.oppAvgNet.toFixed(1)}.`;
    endTone = "green";
  } else if (sub?.context) {
    const ctx = sub.context;
    endHeadline = `${bundle.ownTricode} Balance: ${ctx.ownRimProtectorsOn} Rim · ${ctx.ownShootersOn} 3PT`;
    endSummary = starRestAlert?.alertMessage || endSummary;
  }

  return (
    <div className="decision-grid">
      <DecisionCard
        kicker="1. Next Substitution Call"
        badgeText={subBadge}
        headline={subHeadline}
        summary={subSummary}
        tone={subTone}
        footer={
          bestSwap ? (
            <GuardrailBadge
              rimProtectorsAfter={bestSwap.rimProtectorsAfter}
              shootersAfter={bestSwap.shootersAfter}
              guardrailPenalty={bestSwap.guardrailPenalty}
              guardrailFlags={bestSwap.guardrailFlags}
            />
          ) : undefined
        }
        actionLabel="5v5 & Subs"
        onAction={() => onJumpTab("subs")}
      />

      <DecisionCard
        kicker="2. Timeout & Attack Radar"
        badgeText={radBadge}
        headline={radHeadline}
        summary={radSummary}
        tone={radTone}
        actionLabel="Radar"
        onAction={() => onJumpTab(radTarget)}
      />

      <DecisionCard
        kicker="3. End-Game & Rotation Call"
        badgeText={endBadge}
        headline={endHeadline}
        summary={endSummary}
        tone={endTone}
        actionLabel="Co-Pilot"
        onAction={() => onJumpTab("endgame")}
      />
    </div>
  );
};
