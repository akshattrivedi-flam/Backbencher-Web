import type { BenchmarkSample } from "./types";

interface PerformanceMemory {
  usedJSHeapSize: number;
}

type BrowserPerformance = Performance & {
  memory?: PerformanceMemory;
};

export function getHeapUsedBytes(): number | undefined {
  const perf = performance as BrowserPerformance;
  return perf.memory?.usedJSHeapSize;
}

export function getVisibilityState(): DocumentVisibilityState | "unknown" {
  if (typeof document === "undefined") return "unknown";
  return document.visibilityState;
}

export function createLongTaskCounter(): {
  read: () => number;
  disconnect: () => void;
} {
  if (typeof PerformanceObserver === "undefined") {
    return { read: () => 0, disconnect: () => undefined };
  }

  let total = 0;
  try {
    const obs = new PerformanceObserver((list) => {
      total += list.getEntries().length;
    });
    obs.observe({ entryTypes: ["longtask"] });
    return {
      read: () => total,
      disconnect: () => obs.disconnect()
    };
  } catch {
    return { read: () => 0, disconnect: () => undefined };
  }
}

export async function measureEventLoopLagMs(): Promise<number> {
  const t0 = performance.now();
  await Promise.resolve();
  const t1 = performance.now();
  return Math.max(0, t1 - t0);
}

export function analyzeStability(samples: BenchmarkSample[]): {
  visibilityThrottlingDetected: boolean;
  longTaskInflationDetected: boolean;
  nonDeterministic: boolean;
  memoryPeakBytes?: number;
  memoryWaterMarkBytes?: number;
} {
  const memoryPoints = samples
    .map((s) => s.heapUsedBytes)
    .filter((x): x is number => typeof x === "number");

  const visibilityThrottlingDetected = samples.some(
    (s) => s.visibilityState !== "visible" && s.latencyMs > 100
  );

  const longTaskInflationDetected = samples.some(
    (s) => s.longTasksObserved > 0 && s.latencyMs > 50
  );

  return {
    visibilityThrottlingDetected,
    longTaskInflationDetected,
    nonDeterministic: visibilityThrottlingDetected || longTaskInflationDetected,
    memoryPeakBytes: memoryPoints.length ? Math.max(...memoryPoints) : undefined,
    memoryWaterMarkBytes: memoryPoints.length ? memoryPoints[memoryPoints.length - 1] : undefined
  };
}
