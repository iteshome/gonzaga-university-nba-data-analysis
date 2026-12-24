import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type {
  CoachTab,
  GmTab,
  LabTab,
  SubstitutionWeightsSchema,
  ThemeMode,
  WorkspaceRole,
} from "../api/types";

export const DEFAULT_WEIGHTS: SubstitutionWeightsSchema = {
  talent_weight: 0.77,
  star_attack_weight: 1.47,
  fatigue_weight: 1.0,
  matchup_length_weight: 0.26,
  foul_protect_weight: 2.6,
  same_pos_weight: 0.5,
  gatorade_sensitivity: 1.0,
  rim_guardrail_penalty: 2.5,
  spacing_guardrail_penalty: 1.25,
};

export function maxQuarterSec(period: number): number {
  return period >= 5 ? 300 : 720;
}

export function formatClock(sec: number): string {
  const clamped = Math.max(0, sec);
  const m = Math.floor(clamped / 60);
  const s = clamped - m * 60;
  if (clamped < 60) {
    return `0:${s.toFixed(1).padStart(4, "0")}`;
  }
  return `${m}:${String(Math.round(s)).padStart(2, "0")}`;
}

export function periodLabel(period: number): string {
  return period <= 4 ? `Q${period}` : `OT${period - 4}`;
}

const STORAGE_WEIGHTS_KEY = "gonzaga_sub_weights_v1";
const STORAGE_THEME_KEY = "gonzaga_theme_v1";

interface WorkbenchState {
  role: WorkspaceRole;
  coachTab: CoachTab;
  gmTab: GmTab;
  labTab: LabTab;
  theme: ThemeMode;
  gameId: string | null;
  coachSide: "Home" | "Away";
  targetPeriod: number;
  targetClockSec: number;
  isLiveLocked: boolean;
  weights: SubstitutionWeightsSchema;
  activePresetName: string;
  customDiffCount: number;
  weightsDrawerOpen: boolean;
}

interface WorkbenchContextValue extends WorkbenchState {
  setRole: (role: WorkspaceRole) => void;
  setCoachTab: (tab: CoachTab) => void;
  setGmTab: (tab: GmTab) => void;
  setLabTab: (tab: LabTab) => void;
  toggleTheme: () => void;
  selectGame: (gameId: string, gameStatus: number, defaultPeriod: number) => void;
  setCoachSide: (side: "Home" | "Away") => void;
  setPeriod: (newPeriod: number) => void;
  setClockSec: (sec: number) => void;
  stepClock: (deltaSec: number) => void;
  snapToLive: (livePeriod: number, liveClockSec: number) => void;
  setWeights: (weights: SubstitutionWeightsSchema, presetName?: string) => void;
  resetWeights: () => void;
  setWeightsDrawerOpen: (open: boolean) => void;
}

const WorkbenchContext = createContext<WorkbenchContextValue | null>(null);

function countWeightDiffs(w: SubstitutionWeightsSchema): number {
  let diffs = 0;
  (Object.keys(DEFAULT_WEIGHTS) as Array<keyof SubstitutionWeightsSchema>).forEach((k) => {
    if (Math.abs(w[k] - DEFAULT_WEIGHTS[k]) > 0.005) {
      diffs += 1;
    }
  });
  return diffs;
}

export const WorkbenchProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const params = useMemo(() => new URLSearchParams(window.location.search), []);

  const [role, setRoleState] = useState<WorkspaceRole>(() => {
    const r = params.get("role");
    return r === "gm" || r === "lab" ? r : "coach";
  });
  const [coachTab, setCoachTab] = useState<CoachTab>("subs");
  const [gmTab, setGmTab] = useState<GmTab>("stress");
  const [labTab, setLabTab] = useState<LabTab>("fatigue");

  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem(STORAGE_THEME_KEY);
    return saved === "daylight" ? "daylight" : "arena";
  });

  const [gameId, setGameId] = useState<string | null>(() => params.get("game"));
  const [coachSide, setCoachSide] = useState<"Home" | "Away">(() =>
    params.get("side") === "Away" ? "Away" : "Home"
  );
  const [targetPeriod, setTargetPeriod] = useState<number>(() => {
    const q = Number(params.get("q"));
    return Number.isFinite(q) && q >= 1 && q <= 10 ? q : 4;
  });
  const [targetClockSec, setTargetClockSec] = useState<number>(() => {
    const clk = Number(params.get("clk"));
    const q = Number(params.get("q")) || 4;
    const maxS = maxQuarterSec(q);
    return Number.isFinite(clk) && clk >= 0 && clk <= maxS ? clk : 180;
  });
  const [isLiveLocked, setIsLiveLocked] = useState<boolean>(false);

  const [weights, setWeightsState] = useState<SubstitutionWeightsSchema>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_WEIGHTS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as Partial<SubstitutionWeightsSchema>;
        return { ...DEFAULT_WEIGHTS, ...parsed };
      }
    } catch {
      // ignore invalid storage
    }
    return DEFAULT_WEIGHTS;
  });
  const [activePresetName, setActivePresetName] = useState<string>("Data-Calibrated Optimal (Default)");
  const [weightsDrawerOpen, setWeightsDrawerOpen] = useState<boolean>(false);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme === "daylight" ? "daylight" : "arena");
    localStorage.setItem(STORAGE_THEME_KEY, theme);
  }, [theme]);

  useEffect(() => {
    const next = new URLSearchParams(window.location.search);
    next.set("role", role);
    if (gameId) next.set("game", gameId);
    next.set("side", coachSide);
    next.set("q", String(targetPeriod));
    next.set("clk", String(Math.round(targetClockSec)));
    window.history.replaceState(null, "", `?${next.toString()}`);
  }, [role, gameId, coachSide, targetPeriod, targetClockSec]);

  const setRole = useCallback((nextRole: WorkspaceRole) => setRoleState(nextRole), []);
  const toggleTheme = useCallback(() => setTheme((t) => (t === "arena" ? "daylight" : "arena")), []);

  const selectGame = useCallback((nextGameId: string, gameStatus: number, defaultPeriod: number) => {
    setGameId(nextGameId);
    if (gameStatus === 2) {
      setIsLiveLocked(true);
      setTargetPeriod(defaultPeriod >= 1 ? defaultPeriod : 4);
    } else if (gameStatus === 1) {
      setIsLiveLocked(false);
      setTargetPeriod(1);
      setTargetClockSec(720);
    } else {
      setIsLiveLocked(false);
      const p = defaultPeriod >= 1 ? defaultPeriod : 4;
      setTargetPeriod(p);
      setTargetClockSec(p >= 5 ? 120 : 180);
    }
  }, []);

  const setPeriod = useCallback((newPeriod: number) => {
    setIsLiveLocked(false);
    setTargetPeriod(newPeriod);
    setTargetClockSec((prev) => {
      const cap = maxQuarterSec(newPeriod);
      if (prev <= 0) return cap;
      return Math.min(prev, cap);
    });
  }, []);

  const setClockSec = useCallback((sec: number) => {
    setIsLiveLocked(false);
    setTargetClockSec(() => Math.max(0, Math.min(sec, maxQuarterSec(targetPeriod))));
  }, [targetPeriod]);

  const stepClock = useCallback((deltaSec: number) => {
    setIsLiveLocked(false);
    setTargetClockSec((prev) => {
      const cap = maxQuarterSec(targetPeriod);
      return Math.max(0, Math.min(cap, Math.round(prev + deltaSec)));
    });
  }, [targetPeriod]);

  const snapToLive = useCallback((livePeriod: number, liveClockSec: number) => {
    setTargetPeriod(livePeriod >= 1 ? livePeriod : 4);
    setTargetClockSec(Math.max(0, liveClockSec));
    setIsLiveLocked(true);
  }, []);

  const setWeights = useCallback((nextW: SubstitutionWeightsSchema, presetName = "Custom") => {
    setWeightsState(nextW);
    setActivePresetName(presetName);
    localStorage.setItem(STORAGE_WEIGHTS_KEY, JSON.stringify(nextW));
  }, []);

  const resetWeights = useCallback(() => {
    setWeights(DEFAULT_WEIGHTS, "Data-Calibrated Optimal (Default)");
  }, [setWeights]);

  const customDiffCount = useMemo(() => countWeightDiffs(weights), [weights]);

  const value: WorkbenchContextValue = {
    role,
    coachTab,
    gmTab,
    labTab,
    theme,
    gameId,
    coachSide,
    targetPeriod,
    targetClockSec,
    isLiveLocked,
    weights,
    activePresetName,
    customDiffCount,
    weightsDrawerOpen,
    setRole,
    setCoachTab,
    setGmTab,
    setLabTab,
    toggleTheme,
    selectGame,
    setCoachSide,
    setPeriod,
    setClockSec,
    stepClock,
    snapToLive,
    setWeights,
    resetWeights,
    setWeightsDrawerOpen,
  };

  return React.createElement(WorkbenchContext.Provider, { value }, children);
};

export function useWorkbenchStore(): WorkbenchContextValue {
  const ctx = useContext(WorkbenchContext);
  if (!ctx) throw new Error("useWorkbenchStore must be used inside WorkbenchProvider");
  return ctx;
}
