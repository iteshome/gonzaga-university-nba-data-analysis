import React, { useEffect } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api/client";
import type { TeamsSeasonsResponse } from "./api/types";
import { WeightsDrawer } from "./components/layout/WeightsDrawer";
import { WorkspaceHeader } from "./components/layout/WorkspaceHeader";
import { useWorkbenchStore, WorkbenchProvider } from "./store/useWorkbenchStore";
import { CoachWorkspace } from "./views/coach/CoachWorkspace";
import { GmWorkspace } from "./views/gm/GmWorkspace";
import { LabWorkspace } from "./views/lab/LabWorkspace";

const WorkbenchShell: React.FC = () => {
  const { role } = useWorkbenchStore();

  useEffect(() => {
    const vv = window.visualViewport;
    if (!vv) return;
    const onResize = () => {
      const kbHeight = Math.max(0, window.innerHeight - vv.height - vv.offsetTop);
      document.documentElement.style.setProperty("--kb-height", `${kbHeight}px`);
    };
    vv.addEventListener("resize", onResize);
    return () => vv.removeEventListener("resize", onResize);
  }, []);

  const { data: meta } = useQuery({
    queryKey: ["teamsSeasonsMeta"],
    queryFn: () => api.get<TeamsSeasonsResponse>("/api/meta/teams-seasons"),
    staleTime: 1000 * 60 * 30,
  });

  const seasons = meta?.seasons ?? ["2026-27", "2025-26", "2024-25", "2023-24"];
  const teamsBySeason = meta?.teamsBySeason ?? {};
  const activeTeams = teamsBySeason["2026-27"] ?? teamsBySeason["2025-26"] ?? [];

  return (
    <div className="min-h-dvh">
      <WorkspaceHeader />
      <WeightsDrawer presets={meta?.philosophyPresets ?? {}} />

      {role === "coach" && <CoachWorkspace teams={activeTeams} />}
      {role === "gm" && <GmWorkspace seasons={seasons} teamsBySeason={teamsBySeason} />}
      {role === "lab" && <LabWorkspace seasons={seasons} teamsBySeason={teamsBySeason} />}
    </div>
  );
};

export const App: React.FC = () => (
  <WorkbenchProvider>
    <WorkbenchShell />
  </WorkbenchProvider>
);

export default App;
