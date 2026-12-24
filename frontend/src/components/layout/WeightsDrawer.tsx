import React, { useEffect, useRef } from "react";
import { RotateCcw, X } from "lucide-react";
import type { SubstitutionWeightsSchema } from "../../api/types";
import { DEFAULT_WEIGHTS, useWorkbenchStore } from "../../store/useWorkbenchStore";

interface WeightsDrawerProps {
  presets: Record<string, SubstitutionWeightsSchema>;
}

const SLIDER_META: Array<{
  key: keyof SubstitutionWeightsSchema;
  label: string;
  min: number;
  max: number;
  step: number;
}> = [
  { key: "talent_weight", label: "Talent / Shrunk NetRtg Weight", min: 0.1, max: 1.5, step: 0.05 },
  { key: "star_attack_weight", label: "Opponent Star-Resting Attack", min: 0.0, max: 3.5, step: 0.1 },
  { key: "fatigue_weight", label: "Hydration Sponsor Fatigue Relief", min: 0.0, max: 2.5, step: 0.1 },
  { key: "matchup_length_weight", label: "Physical Length Edge (per inch)", min: 0.0, max: 0.8, step: 0.02 },
  { key: "foul_protect_weight", label: "Foul-Trouble Protection", min: 0.0, max: 5.0, step: 0.2 },
  { key: "same_pos_weight", label: "Same-Position Fit Weight", min: 0.0, max: 1.5, step: 0.05 },
  { key: "gatorade_sensitivity", label: "Banister Drain Sensitivity", min: 0.5, max: 1.6, step: 0.05 },
  { key: "rim_guardrail_penalty", label: "No-Rim-Protector Guardrail Penalty", min: 0.0, max: 5.0, step: 0.25 },
  { key: "spacing_guardrail_penalty", label: "Low-Spacing Penalty (per shooter <3)", min: 0.0, max: 3.0, step: 0.25 },
];

export const WeightsDrawer: React.FC<WeightsDrawerProps> = ({ presets }) => {
  const {
    weights,
    activePresetName,
    weightsDrawerOpen,
    setWeights,
    resetWeights,
    setWeightsDrawerOpen,
  } = useWorkbenchStore();

  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (weightsDrawerOpen && !dlg.open) {
      dlg.showModal();
    } else if (!weightsDrawerOpen && dlg.open) {
      dlg.close();
    }
  }, [weightsDrawerOpen]);

  return (
    <dialog
      ref={dialogRef}
      onClose={() => setWeightsDrawerOpen(false)}
      className="sideline-sheet w-[min(94vw,460px)] p-5 shadow-2xl"
    >
      <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-400/20">
        <div>
          <h2 className="text-lg font-bold">Model Assumptions &amp; Weights</h2>
          <p className="text-xs opacity-75">
            Defaults calibrated via 96,868-stint WLS &amp; 535K-shot fixed effects.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setWeightsDrawerOpen(false)}
          aria-label="Close weights drawer"
          className="touch-target inline-flex items-center justify-center rounded-xl border border-slate-400/30 cursor-pointer"
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      <div className="mt-4">
        <div className="text-xs font-bold uppercase tracking-wider opacity-75 mb-2">
          Coaching Philosophy Presets
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {Object.entries(presets).map(([name, w]) => {
            const active = activePresetName === name;
            return (
              <button
                key={name}
                type="button"
                onClick={() => setWeights(w, name)}
                className={`touch-target text-left px-3 py-2 rounded-xl text-xs font-semibold border cursor-pointer ${
                  active
                    ? "bg-orange-500/20 border-orange-400 text-orange-300"
                    : "border-slate-400/25 opacity-90"
                }`}
              >
                {name}
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-5 space-y-3">
        {SLIDER_META.map((item) => {
          const val = weights[item.key];
          const defVal = DEFAULT_WEIGHTS[item.key];
          const modified = Math.abs(val - defVal) > 0.005;
          return (
            <div key={item.key} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold">{item.label}</span>
                <span className={`tabular-num font-bold ${modified ? "text-amber-300" : "opacity-80"}`}>
                  {val.toFixed(2)} {modified ? `(def ${defVal.toFixed(2)})` : ""}
                </span>
              </div>
              <input
                type="range"
                className="sideline-range"
                min={item.min}
                max={item.max}
                step={item.step}
                value={val}
                onChange={(e) =>
                  setWeights(
                    { ...weights, [item.key]: Number(e.target.value) },
                    "Custom"
                  )
                }
              />
            </div>
          );
        })}
      </div>

      <div className="mt-5 pt-3 border-t border-slate-400/20 flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={resetWeights}
          className="touch-target inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold border border-slate-400/30 cursor-pointer"
        >
          <RotateCcw className="w-4 h-4" />
          <span>Reset to WLS Defaults</span>
        </button>
        <button
          type="button"
          onClick={() => setWeightsDrawerOpen(false)}
          className="touch-target px-4 py-2 rounded-xl text-sm font-bold bg-orange-500 text-slate-950 cursor-pointer"
        >
          Apply &amp; Close
        </button>
      </div>
    </dialog>
  );
};
