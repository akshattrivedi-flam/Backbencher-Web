import type { BenchmarkConfig } from "./types";

export function withBenchmarkDefaults(config: Partial<BenchmarkConfig>): BenchmarkConfig {
  if (!config.modelList || config.modelList.length === 0) {
    throw new Error("modelList is required");
  }

  return {
    modelList: config.modelList,
    backendPriority: config.backendPriority ?? ["webgpu", "webgl2", "wasm-simd", "wasm"],
    executionPreference: config.executionPreference ?? "default",
    warmupRuns: config.warmupRuns ?? 10,
    measuredRuns: config.measuredRuns ?? 50,
    fixedDurationSeconds: config.fixedDurationSeconds,
    multiModelMode: config.multiModelMode ?? "sequential",
    workerCount: config.workerCount ?? 1,
    useWorkers: config.useWorkers ?? true,
    useSimd: config.useSimd ?? true,
    visibilityGuardEnabled: config.visibilityGuardEnabled ?? true,
    disableBackgroundExecution: config.disableBackgroundExecution ?? true,
    webglHighPrecisionMode: config.webglHighPrecisionMode ?? true,
    concurrencyLevel: config.concurrencyLevel ?? 1,
    batchSize: config.batchSize ?? 1,
    limitInitializationTime: config.limitInitializationTime ?? false,
    checkRamConstraints: config.checkRamConstraints ?? false,
    seed: config.seed,
    buildVersion: config.buildVersion ?? "dev",
    runTag: config.runTag,
    uploadTelemetry: config.uploadTelemetry ?? false
  };
}
