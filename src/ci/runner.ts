import { benchmarkModels } from "../benchmark";
import { withBenchmarkDefaults } from "../defaults";
import type { BenchmarkModelsArgs } from "../types";

export async function runBenchmarkInHeadless(config: Partial<BenchmarkModelsArgs>): Promise<string> {
  const normalized = withBenchmarkDefaults(config);
  const report = await benchmarkModels(normalized);
  return JSON.stringify(report);
}

if (typeof window !== "undefined") {
  (window as Window & { runBenchmarkInHeadless?: typeof runBenchmarkInHeadless }).runBenchmarkInHeadless =
    runBenchmarkInHeadless;
}
