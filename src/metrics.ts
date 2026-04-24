import type { BenchmarkSample, LatencyStats } from "./types";

function quantile(sortedAsc: number[], ratio: number): number {
  if (sortedAsc.length === 0) return 0;
  if (sortedAsc.length === 1) return sortedAsc[0];

  const idx = ratio * (sortedAsc.length - 1);
  const lower = Math.floor(idx);
  const upper = Math.ceil(idx);
  const weight = idx - lower;
  return sortedAsc[lower] * (1 - weight) + sortedAsc[upper] * weight;
}

export function computeLatencyStats(latenciesMs: number[]): LatencyStats {
  if (latenciesMs.length === 0) {
    return {
      meanLatencyMs: 0,
      medianLatencyMs: 0,
      stdDeviationLatencyMs: 0,
      p50LatencyMs: 0,
      p90LatencyMs: 0,
      p99LatencyMs: 0,
      minLatencyMs: 0,
      maxLatencyMs: 0
    };
  }

  const sorted = [...latenciesMs].sort((a, b) => a - b);
  const mean = sorted.reduce((sum, x) => sum + x, 0) / sorted.length;
  const variance = sorted.reduce((sum, x) => sum + (x - mean) ** 2, 0) / sorted.length;

  return {
    meanLatencyMs: mean,
    medianLatencyMs: quantile(sorted, 0.5),
    stdDeviationLatencyMs: Math.sqrt(variance),
    p50LatencyMs: quantile(sorted, 0.5),
    p90LatencyMs: quantile(sorted, 0.9),
    p99LatencyMs: quantile(sorted, 0.99),
    minLatencyMs: sorted[0],
    maxLatencyMs: sorted[sorted.length - 1]
  };
}

export function computeThroughputIps(samples: BenchmarkSample[]): number {
  if (samples.length === 0) return 0;
  const totalLatencyMs = samples.reduce((sum, s) => sum + s.latencyMs, 0);
  if (totalLatencyMs <= 0) return 0;
  return samples.length / (totalLatencyMs / 1000);
}

export function visibilityTransitions(samples: BenchmarkSample[]): number {
  if (samples.length < 2) return 0;

  let transitions = 0;
  for (let i = 1; i < samples.length; i += 1) {
    if (samples[i].visibilityState !== samples[i - 1].visibilityState) {
      transitions += 1;
    }
  }
  return transitions;
}
