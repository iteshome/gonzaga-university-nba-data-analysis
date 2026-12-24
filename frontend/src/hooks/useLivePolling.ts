import { useEffect, useState } from "react";

/**
 * Tracks page visibility and computes exponential backoff polling interval (8s -> 16s -> 32s -> 60s)
 * when a live game is active and locked.
 */
export function useLivePolling(
  enabled: boolean,
  errorCount: number,
  onReturnVisible?: () => void
): number | false {
  const [isVisible, setIsVisible] = useState<boolean>(() =>
    typeof document === "undefined" ? true : document.visibilityState !== "hidden"
  );

  useEffect(() => {
    const onVis = () => {
      const vis = document.visibilityState !== "hidden";
      setIsVisible(vis);
      if (vis && enabled && onReturnVisible) {
        onReturnVisible();
      }
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [enabled, onReturnVisible]);

  if (!enabled || !isVisible) {
    return false;
  }
  if (errorCount <= 0) {
    return 8000;
  }
  return Math.min(60000, 8000 * Math.pow(2, Math.min(errorCount, 3)));
}
