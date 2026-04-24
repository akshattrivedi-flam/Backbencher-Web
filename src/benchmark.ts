import { selectBackend } from "./backend";
import { detectWebCapabilities } from "./capabilities";
import { computeLatencyStats, computeThroughputIps, visibilityTransitions } from "./metrics";
import { loadModel } from "./modelLoader";
import { analyzeStability } from "./profiling";
import { resolveAdapter } from "./runtimes/registry";
import { runMainThreadPhases, runWorkerPhases, supportsWorkerBenchmark } from "./scheduler";
import type { BenchmarkConfig, BenchmarkModelsArgs, BenchmarkReport, BenchmarkResult, DeviceCapabilities, LoadedModel } from "./types";

function generateRunId(): string {
  return `web_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
}

function validateConfig(config: BenchmarkModelsArgs): void {
  if (config.modelList.length === 0) throw new Error("modelList must have at least one model");
  if (config.measuredRuns < 1 && !config.fixedDurationSeconds) {
    throw new Error("measuredRuns must be >= 1 unless fixedDurationSeconds is set");
  }
  if (config.warmupRuns < 0) throw new Error("warmupRuns must be >= 0");
  if (config.workerCount < 1) throw new Error("workerCount must be >= 1");
  if (config.concurrencyLevel < 1) throw new Error("concurrencyLevel must be >= 1");
}

function snapshotConfig(args: BenchmarkModelsArgs): BenchmarkConfig {
  const { adapter: _adapter, telemetryClient: _telemetryClient, ...snapshot } = args;
  return snapshot;
}

function adapterSupportsBackend(model: LoadedModel, backend: BenchmarkResult["backend"]): boolean {
  if (model.format === "onnx") {
    return backend === "webgpu" || backend === "wasm-simd" || backend === "wasm";
  }

  if (model.format === "tfjs") {
    return backend === "webgpu" || backend === "webgl2";
  }

  if (model.format === "tflite") {
    return backend === "wasm-simd" || backend === "wasm";
  }

  return false;
}

function resolveEffectiveBackend(params: {
  model: LoadedModel;
  requestedBackend: BenchmarkResult["backend"];
  args: BenchmarkModelsArgs;
  capabilities: DeviceCapabilities;
}): { backend: BenchmarkResult["backend"]; events: string[] } {
  const { model, requestedBackend, args, capabilities } = params;
  if (adapterSupportsBackend(model, requestedBackend)) {
    return { backend: requestedBackend, events: [] };
  }

  const supportedPriority = args.backendPriority.filter((backend) => adapterSupportsBackend(model, backend));
  const { backend } = selectBackend(
    args.useSimd ? supportedPriority : supportedPriority.filter((item) => item !== "wasm-simd"),
    capabilities
  );

  return {
    backend,
    events: [`backend_fell_back_from_${requestedBackend}_to_${backend}_for_${model.format}`]
  };
}

async function runSingleModel(params: {
  model: LoadedModel;
  args: BenchmarkModelsArgs;
  backend: BenchmarkResult["backend"];
  fallbackEvents: string[];
  isolatedMeanLatencyMs?: number;
  capabilities: DeviceCapabilities;
}): Promise<BenchmarkResult> {
  const { model, args, backend, fallbackEvents, isolatedMeanLatencyMs, capabilities } = params;

  const adapter = resolveAdapter(model, args.adapter);
  const backendResolution = resolveEffectiveBackend({
    model,
    requestedBackend: backend,
    args,
    capabilities
  });
  const effectiveBackend = backendResolution.backend;
  const executionEvents = [...fallbackEvents, ...backendResolution.events];
  const workerExecutionEnabled = args.useWorkers && supportsWorkerBenchmark(model, effectiveBackend);
  const effectiveConcurrencyLevel = workerExecutionEnabled ? args.concurrencyLevel : 1;

  if (!workerExecutionEnabled && args.concurrencyLevel > 1) {
    executionEvents.push(`main_thread_concurrency_reduced_from_${args.concurrencyLevel}_to_1_for_${model.format}_${effectiveBackend}`);
  }

  const phases =
    workerExecutionEnabled
      ? await runWorkerPhases({ model, backend: effectiveBackend, config: args })
      : await runMainThreadPhases({
          model,
          backend: effectiveBackend,
          config: {
            ...args,
            concurrencyLevel: effectiveConcurrencyLevel
          },
          adapter
        });

  if (args.useWorkers && !workerExecutionEnabled) {
    executionEvents.push(`worker_mode_fell_back_to_main_thread_for_${model.format}_${effectiveBackend}`);
  }

  const measured = phases.measured;
  const latency = computeLatencyStats(measured.map((x) => x.latencyMs));
  const throughputIps = computeThroughputIps(measured);
  const stability = analyzeStability(measured);
  const transitions = visibilityTransitions(measured);

  const interferenceDeltaPercent =
    typeof isolatedMeanLatencyMs === "number" && isolatedMeanLatencyMs > 0
      ? ((latency.meanLatencyMs - isolatedMeanLatencyMs) / isolatedMeanLatencyMs) * 100
      : undefined;

  return {
    browser: `${capabilities.browser.name} ${capabilities.browser.version}`,
    backend: effectiveBackend,
    modelId: model.id,
    multiModelMode: (args.multiModelMode ?? "sequential") === "parallel",
    concurrencyLevel: effectiveConcurrencyLevel,
    metrics: {
      runCount: measured.length,
      warmupRunsDiscarded: phases.warmup.length,
      latency,
      throughputIps,
      memoryPeakBytes: stability.memoryPeakBytes,
      memoryWaterMarkBytes: stability.memoryWaterMarkBytes,
      visibilityThrottlingDetected: stability.visibilityThrottlingDetected,
      longTaskInflationDetected: stability.longTaskInflationDetected,
      nonDeterministic: stability.nonDeterministic || transitions > 0,
      backgroundVisibilityTransitions: transitions,
      interferenceDeltaPercent,
      backendFallbackEvents: executionEvents
    },
    deviceCapabilities: capabilities,
    benchmarkConfigSnapshot: snapshotConfig(args),
    timestamp: new Date().toISOString(),
    buildVersion: args.buildVersion,
    runTag: args.runTag
  };
}

async function computeBaselines(
  models: LoadedModel[],
  args: BenchmarkModelsArgs,
  backend: BenchmarkResult["backend"],
  fallbackEvents: string[],
  capabilities: DeviceCapabilities
): Promise<Map<string, number>> {
  const baselineArgs: BenchmarkModelsArgs = {
    ...args,
    multiModelMode: "sequential",
    useWorkers: false,
    fixedDurationSeconds: undefined,
    measuredRuns: Math.max(10, Math.min(20, args.measuredRuns))
  };

  const baselineMap = new Map<string, number>();
  for (const model of models) {
    const result = await runSingleModel({
      model,
      args: baselineArgs,
      backend,
      fallbackEvents,
      capabilities
    });
    baselineMap.set(model.id, result.metrics.latency.meanLatencyMs);
  }
  return baselineMap;
}

export async function benchmarkModels(args: BenchmarkModelsArgs): Promise<BenchmarkReport> {
  validateConfig(args);

  const startPerf = performance.now();
  const startedAtIso = new Date().toISOString();

  const capabilities = await detectWebCapabilities();
  const backendPriority = args.useSimd
    ? args.backendPriority
    : args.backendPriority.filter((backendName) => backendName !== "wasm-simd");
  const { backend, fallbackEvents } = selectBackend(backendPriority, capabilities);

  const loadedModels = await Promise.all(args.modelList.map((m) => loadModel(m)));
  const mode = args.multiModelMode ?? "sequential";

  const baselines =
    mode === "parallel" ? await computeBaselines(loadedModels, args, backend, fallbackEvents, capabilities) : new Map<string, number>();

  const results: BenchmarkResult[] =
    mode === "parallel"
      ? await Promise.all(
          loadedModels.map((model) =>
            runSingleModel({
              model,
              args,
              backend,
              fallbackEvents,
              isolatedMeanLatencyMs: baselines.get(model.id),
              capabilities
            })
          )
        )
      : await loadedModels.reduce(async (accP, model) => {
          const acc = await accP;
          acc.push(
            await runSingleModel({
              model,
              args,
              backend,
              fallbackEvents,
              isolatedMeanLatencyMs: baselines.get(model.id),
              capabilities
            })
          );
          return acc;
        }, Promise.resolve([] as BenchmarkResult[]));

  if (args.uploadTelemetry && args.telemetryClient) {
    await args.telemetryClient.uploadMany(results);
  }

  return {
    runId: generateRunId(),
    selectedBackend: results.length === 1 ? results[0].backend : backend,
    startedAtIso,
    completedAtIso: new Date().toISOString(),
    durationMs: performance.now() - startPerf,
    results
  };
}

export async function runBenchmarkForCi(args: BenchmarkModelsArgs): Promise<string> {
  const report = await benchmarkModels(args);
  return JSON.stringify(report);
}
