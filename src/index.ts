export { selectBackend } from "./backend";
export { benchmarkModels, runBenchmarkForCi } from "./benchmark";
export { detectWebCapabilities } from "./capabilities";
export { withBenchmarkDefaults } from "./defaults";
export { createFirestoreTelemetryClient } from "./firestoreTelemetry";
export { computeLatencyStats, computeThroughputIps } from "./metrics";
export { loadModel } from "./modelLoader";
export { resolveAdapter } from "./runtimes/registry";
export { createNoopTelemetryClient, createQueuedTelemetryClient, registerBackgroundSync } from "./telemetry";
export { detectRegressions } from "./ci/regression";
export type {
  BackendType,
  BenchmarkConfig,
  BenchmarkMetrics,
  BenchmarkModelsArgs,
  BenchmarkReport,
  BenchmarkResult,
  BenchmarkSample,
  DeviceCapabilities,
  ExecutionPreference,
  InferenceAdapter,
  LatencyStats,
  LoadedModel,
  ModelFormat,
  ModelInputSpec,
  ModelMetadata,
  ModelSpec,
  MultiModelMode,
  RuntimeRegistration,
  RuntimeContext,
  TensorDataType,
  TelemetryClient
} from "./types";
export type { RegressionRule, RegressionViolation } from "./ci/regression";
