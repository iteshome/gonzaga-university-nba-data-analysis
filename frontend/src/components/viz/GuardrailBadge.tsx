import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";

interface GuardrailBadgeProps {
  rimProtectorsAfter: number;
  shootersAfter: number;
  guardrailPenalty: number;
  guardrailFlags?: string[];
}

export const GuardrailBadge: React.FC<GuardrailBadgeProps> = ({
  rimProtectorsAfter,
  shootersAfter,
  guardrailPenalty,
  guardrailFlags = [],
}) => {
  const passed = guardrailPenalty <= 0;
  if (passed) {
    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-300 border border-emerald-500/40 whitespace-nowrap">
        <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
        <span className="tabular-num">BALANCED ({rimProtectorsAfter} Rim · {shootersAfter} 3PT)</span>
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/40 whitespace-nowrap">
      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
      <span className="tabular-num">
        -{guardrailPenalty.toFixed(2)} {guardrailFlags.length > 0 ? `[${guardrailFlags.join(", ")}]` : ""}
      </span>
    </span>
  );
};
