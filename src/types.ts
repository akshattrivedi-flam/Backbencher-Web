export type BackendType = "webgpu" | "webgl2" | "wasm-simd" | "wasm";

export type ModelFormat = "onnx" | "tflite" | "tfjs";

export type MultiModelMode = "sequential" | "parallel";

export type ExecutionPreference = "default" | "fast_single_answer" | "sustained" | "low_power";

export type TensorDataType =
  | "float32"
  | "float64"
  | "float16"
  | "int32"
  | "int16"
  | "int8"
  | "uint8"
  | "uint16"
  | "uint32"
  | "int64"
  | "uint64"
  | "bool";

export interface BrowserInfo {
  name: string;
  version: string;
  userAgent: string;
  os: string;
}

export interface DeviceCapabilities {
  browser: BrowserInfo;
  webgpu: boolean;
  webgl2: boolean;
  wasm: boolean;
  wasmSIMD: boolean;
  sharedArrayBuffer: boolean;
  hardwareConcurrency: number;
  deviceMemoryGB?: number;
  gpuRenderer?: string;
}

export interface ModelSpec {
  id: string;
  version: string;
  url: string;
  format: ModelFormat;
  precision?: "fp32" | "fp16" | "int8" | "int4";
  checksumSha256?: string;
  signedUrlExpiresAtIso?: string;
  metadata?: ModelMetadata;
}

export interface ModelInputSpec {
  name?: string;
  shape: number[];
  dtype?: TensorDataType;
}

export interface ModelMetadata {
  inputSpecs?: ModelInputSpec[];
  localFiles?: File[];
  originalName?: string;
  sizeBytes?: number;
  uploadedFromDevice?: boolean;
  [key: string]: unknown;
}

export interface BenchmarkConfig {
  modelList: ModelSpec[];
  backendPriority: BackendType[];
  executionPreference?: ExecutionPreference;
  warmupRuns: number;
  measuredRuns: number;
  fixedDurationSeconds?: number;
  multiModelMode?: MultiModelMode;
  workerCount: number;
  useWorkers: boolean;
  useSimd: boolean;
  visibilityGuardEnabled: boolean;
  disableBackgroundExecution: boolean;
  webglHighPrecisionMode: boolean;
  concurrencyLevel: number;
  batchSize: number;
  limitInitializationTime: boolean;
  checkRamConstraints: boolean;
  seed?: number;
  buildVersion: string;
  runTag?: string;
  uploadTelemetry: boolean;
}

export interface LoadedModel {
  id: string;
  version: string;
  format: ModelFormat;
  bytes: ArrayBuffer;
  sourceUrl: string;
  checksumSha256?: string;
  loadedAtIso: string;
  metadata?: ModelMetadata;
}

export interface RuntimeContext {
  backend: BackendType;
  model: LoadedModel;
  batchSize: number;
}

export interface InferenceAdapter {
  name: string;
  supports(modelFormat: ModelFormat): boolean;
  init(context: RuntimeContext): Promise<void>;
  infer(context: RuntimeContext): Promise<void>;
  dispose(context: RuntimeContext): Promise<void>;
}

export interface BenchmarkSample {
  latencyMs: number;
  heapUsedBytes?: number;
  visibilityState: DocumentVisibilityState | "unknown";
  longTasksObserved: number;
  eventLoopLagMs?: number;
  timestampMs: number;
}

export interface LatencyStats {
  meanLatencyMs: number;
  medianLatencyMs: number;
  stdDeviationLatencyMs: number;
  p50LatencyMs: number;
  p90LatencyMs: number;
  p99LatencyMs: number;
  minLatencyMs: number;
  maxLatencyMs: number;
}

export interface BenchmarkMetrics {
  runCount: number;
  warmupRunsDiscarded: number;
  latency: LatencyStats;
  throughputIps: number;
  memoryPeakBytes?: number;
  memoryWaterMarkBytes?: number;
  visibilityThrottlingDetected: boolean;
  longTaskInflationDetected: boolean;
  nonDeterministic: boolean;
  backgroundVisibilityTransitions: number;
  interferenceDeltaPercent?: number;
  backendFallbackEvents: string[];
}

export interface BenchmarkResult {
  browser: string;
  backend: BackendType;
  modelId: string;
  multiModelMode: boolean;
  concurrencyLevel: number;
  metrics: BenchmarkMetrics;
  deviceCapabilities: DeviceCapabilities;
  benchmarkConfigSnapshot: BenchmarkConfig;
  timestamp: string;
  buildVersion: string;
  runTag?: string;
}

export interface BenchmarkReport {
  runId: string;
  selectedBackend: BackendType;
  startedAtIso: string;
  completedAtIso: string;
  durationMs: number;
  results: BenchmarkResult[];
}

export interface TelemetryClient {
  uploadMany(results: BenchmarkResult[]): Promise<void>;
}

export interface BenchmarkModelsArgs extends BenchmarkConfig {
  adapter?: InferenceAdapter;
  telemetryClient?: TelemetryClient;
}

export interface WorkerJob {
  iterations?: number;
  durationMs?: number;
  modelBytes: Uint8Array;
  batchSize: number;
  inputSpecs?: ModelInputSpec[];
  completionState?: SharedArrayBuffer;
}

export interface WorkerJobResult {
  samples: Array<Pick<BenchmarkSample, "latencyMs" | "timestampMs">>;
}

export interface RuntimeRegistration {
  backend: BackendType;
  adapter: InferenceAdapter;
}
