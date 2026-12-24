import { useEffect, useState } from "react";

/**
 * Debounces continuous slider clock changes by delayMs (135ms),
 * while allowing instant flushes when disabled (e.g. button clicks or LIVE mode).
 */
export function useDebouncedClock(
  period: number,
  clockSec: number,
  isLiveLocked: boolean,
  delayMs = 135
): { effectivePeriod: number | null; effectiveClockSec: number | null } {
  const [debounced, setDebounced] = useState<{ p: number; c: number }>({ p: period, c: clockSec });

  useEffect(() => {
    if (isLiveLocked) {
      setDebounced({ p: period, c: clockSec });
      return;
    }
    const timer = window.setTimeout(() => {
      setDebounced({ p: period, c: clockSec });
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [period, clockSec, isLiveLocked, delayMs]);

  if (isLiveLocked) {
    return { effectivePeriod: null, effectiveClockSec: null };
  }
  return { effectivePeriod: debounced.p, effectiveClockSec: debounced.c };
}
