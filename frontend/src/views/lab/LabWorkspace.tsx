import React from "react";
import type { LabTab } from "../../api/types";
import { useWorkbenchStore } from "../../store/useWorkbenchStore";
import { ComebackLandscape } from "./ComebackLandscape";
import { FatigueCurves } from "./FatigueCurves";
import { H2HTracking } from "./H2HTracking";
import { HydrationProof } from "./HydrationProof";
import { MismatchScout } from "./MismatchScout";
import { WpReplayBenchmarks } from "./WpReplayBenchmarks";

interface LabWorkspaceProps {
  seasons: string[];
  teamsBySeason: Record<string, string[]>;
}

export const LabWorkspace: React.FC<LabWorkspaceProps> = ({ seasons, teamsBySeason }) => {
  const { labTab, setLabTab } = useWorkbenchStore();

  const modules: Array<{ id: LabTab; label: string }> = [
    { id: "fatigue", label: "1. Fatigue Curves" },
    { id: "h2h", label: "2. 1v1 H2H Tracking (3.71M)" },
    { id: "mismatches", label: "3. Physical Mismatch Scout" },
    { id: "hydration", label: "4. Hydration & Star-Off Proof" },
    { id: "comeback", label: "5. Comeback & Pace" },
    { id: "replay", label: "6. 2026–27 Replay & Benchmarks" },
  ];

  return (
    <main className="workbench-cq max-w-[1440px] mx-auto px-4 py-4 space-y-5 safe-bottom-pad">
      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <h2 className="text-lg font-bold">Research &amp; Model Validation Lab</h2>
        <p className="text-xs opacity-80">
          Empirical evidence across 3,976 NBA games, 535,195 shots, and 3.71M 1v1 tracking possessions — cleanly isolated for judge Q&amp;A.
        </p>
      </div>

      <div className="flex flex-wrap gap-2" role="tablist">
        {modules.map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => setLabTab(m.id)}
            className={`touch-target px-3.5 py-2 rounded-xl text-xs sm:text-sm font-semibold border cursor-pointer ${
              labTab === m.id ? "bg-sky-500 text-slate-950 border-sky-400" : "border-slate-400/30 opacity-85"
            }`}
          >
            {m.label}
          </button>
        ))}
      </div>

      {labTab === "fatigue" && <FatigueCurves />}
      {labTab === "h2h" && <H2HTracking />}
      {labTab === "mismatches" && <MismatchScout seasons={seasons} teamsBySeason={teamsBySeason} />}
      {labTab === "hydration" && <HydrationProof />}
      {labTab === "comeback" && <ComebackLandscape />}
      {labTab === "replay" && <WpReplayBenchmarks />}
    </main>
  );
};
