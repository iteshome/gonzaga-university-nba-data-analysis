import React, { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import type { EChartsCoreOption } from "echarts/core";
import { api } from "../../api/client";
import { EChart } from "../../components/charts/EChart";

interface ComebackResp {
  comebackRatesFrom5m: Array<{ deficit_bucket_at_5m: string; comeback_win_rate: number; leader_hold_rate: number }>;
  rolePaceSummary: Array<{ offRole: string; paceTier: string; mean_wp_delta: number; sample_n: number }>;
}

export const ComebackLandscape: React.FC = () => {
  const { data } = useQuery({
    queryKey: ["labComebackLandscape"],
    queryFn: () => api.get<ComebackResp>("/api/lab/comeback-landscape"),
  });

  const cbOpt: EChartsCoreOption = useMemo(() => {
    const rows = data?.comebackRatesFrom5m ?? [];
    return {
      grid: { left: 48, right: 16, top: 32, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      legend: { top: 2, textStyle: { color: "#cbd5e1" } },
      xAxis: { type: "category", data: rows.map((r) => r.deficit_bucket_at_5m), axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${Math.round(v * 100)}%` } },
      series: [
        { name: "Trailing Comeback%", type: "bar", stack: "win", data: rows.map((r) => r.comeback_win_rate), itemStyle: { color: "#f97316" } },
        { name: "Leader Hold%", type: "bar", stack: "win", data: rows.map((r) => r.leader_hold_rate), itemStyle: { color: "#38bdf8" } },
      ],
    };
  }, [data]);

  const rpOpt: EChartsCoreOption = useMemo(() => {
    const rows = data?.rolePaceSummary ?? [];
    const roles = Array.from(new Set(rows.map((r) => r.offRole)));
    const paces = Array.from(new Set(rows.map((r) => r.paceTier)));
    return {
      grid: { left: 52, right: 16, top: 32, bottom: 32 },
      tooltip: { trigger: "axis", triggerOn: "click|mousemove" },
      legend: { top: 2, textStyle: { color: "#cbd5e1" } },
      xAxis: { type: "category", data: roles, axisLabel: { color: "#cbd5e1" } },
      yAxis: { type: "value", axisLabel: { color: "#cbd5e1", formatter: (v: number) => `${(v * 100).toFixed(2)}%` } },
      series: paces.map((p) => ({
        name: p,
        type: "bar",
        data: roles.map((role) => rows.find((r) => r.offRole === role && r.paceTier === p)?.mean_wp_delta ?? 0),
      })),
    };
  }, [data]);

  return (
    <div className="split-2col">
      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <h4 className="text-sm font-bold mb-1">Win Rates from 5:00 Q4 Mark by Deficit</h4>
        <EChart option={cbOpt} height={320} />
      </div>
      <div className="rounded-2xl border border-slate-400/20 p-4" style={{ backgroundColor: "var(--bg-card)" }}>
        <h4 className="text-sm font-bold mb-1">Empirical ΔWP by Role × Pace Tier</h4>
        <EChart option={rpOpt} height={320} />
      </div>
    </div>
  );
};
