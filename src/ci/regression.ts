import type { BenchmarkReport } from "../types";

export interface RegressionRule {
  maxP99RegressionPercent: number;
  maxMeanRegressionPercent: number;
}

export interface RegressionViolation {
  modelId: string;
  reason: string;
}

function pctDelta(current: number, baseline: number): number {
  if (baseline <= 0) return 0;
  return ((current - baseline) / baseline) * 100;
}

export function detectRegressions(
  baseline: BenchmarkReport,
  current: BenchmarkReport,
  rule: RegressionRule
): RegressionViolation[] {
  const violations: RegressionViolation[] = [];

  const baselineByModel = new Map(
    baseline.results.map((item) => [item.modelId, item])
  );

  for (const result of current.results) {
    const base = baselineByModel.get(result.modelId);
    if (!base) continue;

    const meanDelta = pctDelta(result.metrics.latency.meanLatencyMs, base.metrics.latency.meanLatencyMs);
    const p99Delta = pctDelta(result.metrics.latency.p99LatencyMs, base.metrics.latency.p99LatencyMs);

    if (meanDelta > rule.maxMeanRegressionPercent) {
      violations.push({
        modelId: result.modelId,
        reason: `mean latency regression ${meanDelta.toFixed(2)}%`
      });
    }

    if (p99Delta > rule.maxP99RegressionPercent) {
      violations.push({
        modelId: result.modelId,
        reason: `p99 latency regression ${p99Delta.toFixed(2)}%`
      });
    }

    if (result.metrics.nonDeterministic) {
      violations.push({
        modelId: result.modelId,
        reason: "run marked non-deterministic"
      });
    }
  }

  return violations;
}
