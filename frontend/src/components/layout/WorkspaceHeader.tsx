import React from "react";
import { Building2, FlaskConical, Moon, Radio, Settings2, Sun } from "lucide-react";
import type { WorkspaceRole } from "../../api/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";

export const WorkspaceHeader: React.FC = () => {
  const {
    role,
    setRole,
    theme,
    toggleTheme,
    customDiffCount,
    setWeightsDrawerOpen,
  } = useWorkbenchStore();

  const roles: Array<{ id: WorkspaceRole; label: string; icon: React.ReactNode }> = [
    { id: "coach", label: "Coach: Sideline", icon: <Radio className="w-4 h-4" /> },
    { id: "gm", label: "GM: Front Office", icon: <Building2 className="w-4 h-4" /> },
    { id: "lab", label: "Model Lab", icon: <FlaskConical className="w-4 h-4" /> },
  ];

  return (
    <header
      className="border-b border-slate-400/20 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3"
      style={{
        backgroundColor: "var(--bg-surface)",
        paddingTop: "max(10px, env(safe-area-inset-top, 0px))",
      }}
    >
      <div className="flex items-center gap-2.5">
        <span className="text-xl" aria-hidden="true">🏀</span>
        <div>
          <h1 className="text-base sm:text-lg font-bold tracking-tight leading-tight">
            Gonzaga NBA Tactical &amp; GM
          </h1>
          <p className="text-xs opacity-75 hidden sm:block">
            USC Sports Analytics · iPad Sideline &amp; Front-Office Platform
          </p>
        </div>
      </div>

      <nav className="flex flex-wrap items-center gap-2" aria-label="Workspace switcher">
        {roles.map((r) => {
          const active = role === r.id;
          return (
            <button
              key={r.id}
              type="button"
              onClick={() => setRole(r.id)}
              className={`touch-target inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-sm font-semibold border transition-colors cursor-pointer ${
                active
                  ? "bg-orange-500 text-slate-950 border-orange-400"
                  : "border-slate-400/30 opacity-85 hover:opacity-100"
              }`}
            >
              {r.icon}
              <span>{r.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="flex items-center gap-2">
        {role === "coach" && (
          <button
            type="button"
            onClick={() => setWeightsDrawerOpen(true)}
            className={`touch-target inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-bold border transition-colors cursor-pointer ${
              customDiffCount > 0
                ? "border-amber-400 bg-amber-500/15 text-amber-300"
                : "border-slate-400/30"
            }`}
            title="Inspect and tune 9 SubstitutionWeights assumptions"
          >
            <Settings2 className="w-4 h-4" />
            <span>
              {customDiffCount > 0 ? `Custom Weights (${customDiffCount} Δ)` : "Weights: Optimal (WLS)"}
            </span>
          </button>
        )}

        <button
          type="button"
          onClick={toggleTheme}
          aria-label={theme === "arena" ? "Switch to Daylight High-Contrast" : "Switch to Arena Dark"}
          title={theme === "arena" ? "Daylight High-Contrast" : "Arena Dark"}
          className="touch-target inline-flex items-center justify-center px-2.5 rounded-xl border border-slate-400/30 cursor-pointer"
        >
          {theme === "arena" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
        </button>
      </div>
    </header>
  );
};
