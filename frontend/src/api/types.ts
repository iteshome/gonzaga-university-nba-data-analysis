export type WorkspaceRole = "coach" | "gm" | "lab";
export type CoachTab = "subs" | "matchups" | "endgame" | "scouting";
export type GmTab = "stress" | "trade" | "specialists";
export type LabTab = "fatigue" | "h2h" | "mismatches" | "hydration" | "comeback" | "replay";
export type ThemeMode = "arena" | "daylight";
export type HydrationTier = "PEAK" | "NORMAL" | "FATIGUED" | "REDLINE";

export interface SubstitutionWeightsSchema {
  talent_weight: number;
  star_attack_weight: number;
  fatigue_weight: number;
  matchup_length_weight: number;
  foul_protect_weight: number;
  same_pos_weight: number;
  gatorade_sensitivity: number;
  rim_guardrail_penalty: number;
  spacing_guardrail_penalty: number;
}

export interface TeamsSeasonsResponse {
  seasons: string[];
  teamsBySeason: Record<string, string[]>;
  defaultWeights: SubstitutionWeightsSchema;
  philosophyPresets: Record<string, SubstitutionWeightsSchema>;
}

export interface LiveSlateItem {
  gameId: string;
  gameStatus: number; // 1=Scheduled, 2=LIVE, 3=Final
  period: number | null;
  defaultTargetPeriod: number;
  awayTricode: string;
  homeTricode: string;
  awayScore: number;
  homeScore: number;
  label: string;
  source: "today_scoreboard" | "recent_2026_27";
}

export interface SlateResponse {
  items: LiveSlateItem[];
  degraded: boolean;
  liveFeedStatus: "LIVE_OK" | "FALLBACK_2026_27";
  cachedAtIso: string;
}

export interface InactivePlayer {
  playerId: number;
  name: string;
  reason: string;
}

export interface FatigueStateItem {
  contSec: number;
  cumSec: number;
  recentBenchSec: number;
}

export interface LiveGameStateResponse {
  gameId: string;
  gameStatus: number;
  gameStatusText: string;
  homeTeamId: number;
  awayTeamId: number;
  homeTricode: string;
  awayTricode: string;
  scoreHome: number;
  scoreAway: number;
  period: number;
  clockSec: number;
  clockFormatted: string;
  maxPeriodInGame: number;
  elapsedGameSec: number;
  isClutchWindow: boolean;
  possessionTeamId: number;
  homeActiveIds: number[];
  awayActiveIds: number[];
  homeInactive: InactivePlayer[];
  awayInactive: InactivePlayer[];
  homeOnIds: number[];
  awayOnIds: number[];
  lastSubInHome: number | null;
  lastSubInAway: number | null;
  fatigueState: Record<string, FatigueStateItem>;
  foulsMap: Record<string, number>;
  homeInBonus: number;
  awayInBonus: number;
  homeTimeoutsUsed: number;
  awayTimeoutsUsed: number;
  homeTimeoutsRemaining: number;
  awayTimeoutsRemaining: number;
  homeRecentRun: number;
  awayRecentRun: number;
  homeUnansweredRun: number;
  awayUnansweredRun: number;
  homeLast3MinPts: number;
  awayLast3MinPts: number;
  homeLast3MinNet: number;
  awayLast3MinNet: number;
  lastScoringTeamId: number;
  homePreORtg: number;
  awayPreORtg: number;
  homePreSec: number;
  awayPreSec: number;
  totalActions: number;
  replayedActions: number;
  cacheHit: boolean;
}

export interface OnCourtPlayerRow {
  playerId: number;
  playerName: string;
  archetype: string;
  isStar: boolean;
  gatoradeScore: number;
  hydrationTier: HydrationTier;
  contMin: number;
  cumMin: number;
  fouls: number;
  heightInches: number | null;
  heightFormatted: string;
  wingspanInches: number | null;
  avgSpeed: number | null;
  netRating: number;
}

export interface SwapRecommendationRow {
  subInId: number;
  subIn: string;
  subInArch: string;
  subInGatorade: number;
  subInHeight: string;
  subInWingspan: number | null;
  subInSpeed: number | null;
  subOutId: number;
  subOut: string;
  subOutGatorade: number;
  talentDiff: number;
  gatoradeDiff: number;
  matchupBonus: number;
  starAttackBonus: number;
  rawNetSwing100: number;
  rimProtectorsAfter: number;
  shootersAfter: number;
  guardrailPenalty: number;
  guardrailFlags: string[];
  estNetSwing100: number;
  targetOpp: string;
  rationale: string;
}

export interface SubstitutionContext {
  seasonYear: string;
  ownTeam: string;
  oppTeam: string;
  period: number;
  clockSec: number;
  scoreMargin: number;
  ownStarsOn: number;
  oppStarsOn: number;
  oppStarsResting: string[];
  isStarRestingWindow: boolean;
  ownAvgNet: number;
  oppAvgNet: number;
  ownAvgGatorade: number;
  oppAvgGatorade: number;
  oppMinGatorade: number;
  ownRimProtectorsOn: number;
  ownShootersOn: number;
  oppRimProtectorsOn: number;
  oppShootersOn: number;
}

export interface SubstitutionRecommendResponse {
  context: SubstitutionContext;
  ownOnCourt: OnCourtPlayerRow[];
  oppOnCourt: OnCourtPlayerRow[];
  topSubInRecommendations: SwapRecommendationRow[];
  allSwapRecommendations: SwapRecommendationRow[];
  unmatchedPlayerIds: number[];
  warning: string | null;
}

export interface TimeoutTriggerResponse {
  shouldCallTimeout: boolean;
  urgency: "LOW" | "MEDIUM" | "HIGH";
  avgHydration: number;
  minHydration: number;
  starAvgHydration: number | null;
  oppScoringRun: number;
  estimatedHydrationGain: number;
  timeoutsRemaining: number;
  fatiguedPlayers: string[];
  rationale: string;
}

export interface AttackAlertItem {
  alertType: string;
  attackerId: number;
  attackerName: string;
  attackerTeam: string;
  attackerArchetype: string;
  attackerHeight: string;
  attackerHeightIn: number;
  attackerWingspanIn: number | null;
  attackerOnCourt: boolean;
  defenderId: number;
  defenderName: string;
  defenderTeam: string;
  defenderArchetype: string;
  defenderHeight: string;
  defenderHeightIn: number;
  defenderWingspanIn: number | null;
  heightDeltaIn: number;
  wingspanDeltaIn: number | null;
  expectedEfgBoost: number;
  expectedPts100Boost: number;
  defenderSampleFGA: number;
  alertScore: number;
  headline: string;
  reason: string;
}

export interface StarRestAlertResponse {
  alert: boolean;
  status: string;
  inWindowNow: boolean;
  isUpcoming: boolean;
  oppTeam: string;
  period: number;
  clockSec: number;
  secondsUntilWindow: number | null;
  windowPeriod: number | null;
  clockWindowStart: string;
  clockWindowEnd: string;
  expectedStarOffPct: number;
  nonStarNetRatingGap: number;
  starNames: string;
  primaryWindowMetric: string;
  alertMessage: string;
}

export interface StrategyPlayRow {
  strategy: string;
  paceTier: string;
  expectedSec: number;
  expectedPPP: number;
  tovRisk: number;
  localSampleN: number;
  expectedWPAfter: number;
  expectedWPDelta: number;
  clockEffectWPDelta: number;
  p0: number;
  p1: number;
  p2: number;
  p3: number;
}

export interface EndGameStrategyResponse {
  role: "Leading" | "Trailing" | "Tied";
  start_clock: number;
  margin_off: number;
  model_wp: number;
  similar_n: number;
  similar_win_rate: number;
  similar_ci_95: [number, number];
  winners_profile: Record<string, number | null>;
  losers_profile: Record<string, number | null>;
  pace_comparison: Array<Record<string, unknown>>;
  strategy_recommendations: StrategyPlayRow[];
  top_recommendation: StrategyPlayRow;
  outcome_breakdown: Array<Record<string, unknown>>;
  similar_games: Array<Record<string, unknown>>;
}

export interface TrailingFoulResponse {
  recommendation: "INTENTIONAL_FOUL" | "DEFEND_STRAIGHT_UP";
  reason: string;
  wpFoul: number;
  wpDefend: number;
  wpDelta: number;
  secondsRemaining: number;
  margin: number;
  oppInBonus: boolean;
  timeoutsLeft: number;
  effectiveOppFtPct: number;
  worstOppFtPct: number;
  meanOppFtPct: number | null;
  clockAfterFoul: number | null;
  boundaryAnalysis: {
    breakevenClockSec?: number | null;
    breakevenOppFtPct?: number | null;
    clockCurve?: Array<{ clockSec: number; wpFoul: number; wpDefend: number; wpDelta: number }>;
    ftPctCurve?: Array<{ ftPct: number; wpFoul: number; wpDefend: number; wpDelta: number }>;
  };
}

export interface FoulUp3Response {
  recommendation: "FOUL_UP_3" | "DEFEND_STRAIGHT_UP";
  reason: string;
  wpFoulUp3: number;
  wpDefendStraightUp: number;
  wpDelta: number;
  secondsRemaining: number;
  opponentOptimalFt2Choice: string;
  breakdown: Record<string, number>;
  sensitivity: {
    byOpp3pPct?: Array<{ opp3pPct: number; wpDelta: number; recommendation: string }>;
    byIntentionalMissOrebProb?: Array<{ orebProb: number; wpDelta: number; recommendation: string }>;
  };
}

export interface FoulTargetRow {
  playerId: number;
  playerName: string;
  teamTricode: string;
  archetype: string;
  shrunkClutchFtPct: number;
  fatigueAdjFtPct: number;
  ebPriorFtPct: number;
  rawClutchFtPct: number | null;
  clutchFta: number;
  fatigueMinutesAvg: number;
  ballHandlerTouchProb: number;
  targetabilityScore: number;
  expectedPtsPer2FT: number;
  foulRecommendationNote: string;
}

export interface InbounderRow {
  playerId: number;
  playerName: string;
  teamTricode: string;
  archetype: string;
  shrunkClutchFtPct: number;
  fatigueAdjFtPct: number;
  ebPriorFtPct: number;
  rawClutchFtPct: number | null;
  clutchFta: number;
  astPct: number;
  usgPct: number;
  inboundSafetyScore: number;
  expectedPtsPer2FT: number;
}

export interface FoulTargetsResponse {
  foulTargets: FoulTargetRow[];
  inboundCandidates: InbounderRow[];
  ownOnCourtFtSummary: InbounderRow[];
  bestFoulTarget: FoulTargetRow | Record<string, unknown>;
  bestInbounder: InbounderRow | Record<string, unknown>;
  worstTargetableFtPct: number;
}

export interface EndgameQuickCallSchema {
  strategySummary: EndGameStrategyResponse | null;
  trailingFoul: TrailingFoulResponse | null;
  foulUp3: FoulUp3Response | null;
}

export interface CoachSidelineBundleResponse {
  gameState: LiveGameStateResponse;
  coachSide: "Home" | "Away";
  ownTricode: string;
  oppTricode: string;
  ownScore: number;
  oppScore: number;
  ownMargin: number;
  ownTimeoutsRemaining: number;
  oppTimeoutsRemaining: number;
  oppRecentRun: number;
  ownBenchIds: number[];
  substitution: SubstitutionRecommendResponse | null;
  substitutionStatus: "READY" | "WAITING_5V5_LOCK" | "PRE_TIPOFF" | "UNMATCHED_ROSTER";
  timeoutTrigger: TimeoutTriggerResponse | null;
  attackAlerts: AttackAlertItem[];
  starRestAlert: StarRestAlertResponse | null;
  endgameQuickCall: EndgameQuickCallSchema | null;
  foulTargetsQuick: FoulTargetsResponse | null;
}

export interface TeamVulnerabilityResponse {
  teamTricode: string;
  seasonRequested: string;
  seasonUsed: string;
  smallSampleWarning: boolean;
  vulnerabilityScore: number;
  vulnerabilityTier: string;
  primaryAttackTactic: string;
  recommendations: string[];
  vulnerabilitySummary: string;
  lateOffPoss: number;
  clutchNetRating: number;
  shrunkClutchNetRating: number;
  lateTovRate: number;
  lateLiveTovRate: number;
  oppLate3pPctAllowed: number;
  oppLateRimPctAllowed: number;
  lateFtPct: number;
  shrunkLeadBlownRate: number;
  leadBlownCount: number;
  leadUp5Games: number;
  comebackWinRate: number;
  worstClosingLineup: string;
  worstClosingLineupNetRtg: number;
  worstClosingPlayers: string;
  leagueRanks: {
    vulnerabilityRank: number;
    lateTovRank: number;
    opp3pAllowedRank: number;
    oppRimAllowedRank: number;
    weakestFtRank: number;
    leadBlownRank: number;
    totalTeams: number;
  };
  leagueComparison: Array<{
    teamTricode: string;
    vulnerabilityScore: number;
    vulnerabilityTier: string;
    lateTovRate: number;
    oppLate3pPctAllowed: number;
    oppLateRimPctAllowed: number;
    lateFtPct: number;
    shrunkLeadBlownRate: number;
    primaryAttackTactic: string;
  }>;
}

export interface OpponentRotationsResponse {
  teamTricode: string;
  seasonRequested: string;
  seasonUsed: string;
  starNames: string;
  primaryStarName: string;
  primaryWindowMetric: string;
  starOnNetRating: number;
  nonStarNetRating: number;
  nonStarNetRatingGap: number;
  nonStarPoss: number;
  quarterWindows: Array<{
    period: number;
    quarterLabel: string;
    restStartElapsedMin: number;
    restEndElapsedMin: number;
    clockWindowStart: string;
    clockWindowEnd: string;
    windowAvgStarOffPct: number;
    primaryWindowMetric: string;
    qtrNonStarNetRatingGap: number;
  }>;
  timeline: Array<{
    period: number;
    quarterLabel: string;
    binIdx: number;
    gameElapsedMin: number;
    clockBinLabel: string;
    starOffPct: number;
    primaryStarOffPct: number;
    avgStarsOn: number;
    sampleMinutes: number;
    isPrimaryRestWindow: boolean;
  }>;
}

export interface GmRosterAuditResponse {
  teamTricode: string;
  seasonYear: string;
  totalCombos: number;
  viableBalancedCount: number;
  rimProtectorCount: number;
  shooterCount: number;
  ftLiabilityCount: number;
  nonStarNetRatingGap: number;
  bestOverallClosing: Record<string, unknown>;
  bestBalancedClosing: Record<string, unknown>;
  gmDiagnoses: string[];
  combosDf: Array<{
    lineupNames: string;
    fullNames: string;
    playerIds: number[];
    avgShrunkNetRtg: number;
    rimProtectors: number;
    shooters: number;
    minClutchFtPct: number;
    huntedDefenders: number;
    avgResilience: number;
    guardrailPenalty: number;
    guardrailFlags: string[];
    isFullyBalanced: boolean;
    closingScore: number;
  }>;
  huntedPlayersDf: Array<{
    playerId: number;
    playerName: string;
    heightFormatted: string;
    wingspanInches: number | null;
    vsTallerFGA: number | null;
    vsTallerEfgDelta: number | null;
    vsTallerPts100Delta: number | null;
  }>;
  rosterAuditDf: Array<{
    playerId: number;
    playerName: string;
    archetype: string;
    minPerGame: number;
    shrunkNetRating: number;
    isRimProtector: boolean;
    isPerimeterShooter: boolean;
    shrunkClutchFtPct: number;
    staminaResilience: number;
    isPlayoffHunted: boolean;
    heightFormatted: string;
    wingspanInches: number | null;
  }>;
}

export interface GmSwapSimulationResponse {
  ownTeam: string;
  seasonYear: string;
  outPlayer: Record<string, unknown>;
  inPlayer: Record<string, unknown>;
  closingScoreDelta: number;
  viableBalancedDelta: number;
  netRtgDelta: number;
  resilienceDelta: number;
  clutchFtDelta: number;
  guardrailRepaired: boolean;
  beforeSummary: Record<string, unknown>;
  afterSummary: Record<string, unknown>;
  contenderFitDf: Array<{
    rival: string;
    rivalVulnerabilityScore: number;
    rivalPrimaryWeakness: string;
    inHeightEdgeVsRivalGuardsIn: number;
    matchupVerdict: string;
  }>;
}

export interface GmSpecialistRow {
  playerId: number;
  playerName: string;
  teamTricode: string;
  archetype: string;
  minPerGame: number;
  shrunkNetRating: number;
  staminaResilience: number;
  shrunkClutchFtPct: number;
  fg3aShare: number | null;
  heightFormatted: string;
  heightVsPeerIn: number | null;
  wingspanVsPeerIn: number | null;
  speedVsPeerMph: number | null;
  isPlayoffHunted: boolean;
  workhorseScore: number | null;
  lengthOutlierScore: number | null;
  unhackable3DScore: number | null;
  gmCompositeScore: number | null;
}
