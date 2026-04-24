import { createLongTaskCounter, getHeapUsedBytes, getVisibilityState, measureEventLoopLagMs } from "./profiling";
import type { BenchmarkConfig, BenchmarkSample, InferenceAdapter, LoadedModel, RuntimeContext, WorkerJobResult } from "./types";

function createWorker(): Worker {
  return new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
}

async function yieldToBrowser(): Promise<void> {
  await new Promise<void>((resolve) => {
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => resolve());
      return;
    }

    setTimeout(resolve, 0);
  });
}

async function sampleSingleRun(adapter: InferenceAdapter, context: RuntimeContext, readLongTasks: () => number): Promise<BenchmarkSample> {
  const longBefore = readLongTasks();
  const t0 = performance.now();
  await adapter.infer(context);
  const t1 = performance.now();
  const longAfter = readLongTasks();
  const lag = await measureEventLoopLagMs();

  return {
    latencyMs: t1 - t0,
    heapUsedBytes: getHeapUsedBytes(),
    visibilityState: getVisibilityState(),
    longTasksObserved: Math.max(0, longAfter - longBefore),
    eventLoopLagMs: lag,
    timestampMs: t1
  };
}

async function runFixedIterations(params: {
  iterations: number;
  concurrency: number;
  execute: () => Promise<BenchmarkSample>;
}): Promise<BenchmarkSample[]> {
  const { iterations, concurrency, execute } = params;
  const count = Math.max(1, concurrency);

  const perLane = Math.floor(iterations / count);
  const remainder = iterations % count;

  const jobs = Array.from({ length: count }, (_, lane) => {
    const laneIterations = perLane + (lane < remainder ? 1 : 0);
    return (async (): Promise<BenchmarkSample[]> => {
      const out: BenchmarkSample[] = [];
      for (let i = 0; i < laneIterations; i += 1) {
        out.push(await execute());
        await yieldToBrowser();
      }
      return out;
    })();
  });

  const resolved = await Promise.all(jobs);
  return resolved.flat();
}

async function runFixedDuration(params: {
  durationMs: number;
  concurrency: number;
  execute: () => Promise<BenchmarkSample>;
}): Promise<BenchmarkSample[]> {
  const { durationMs, concurrency, execute } = params;
  const stop = performance.now() + durationMs;

  const jobs = Array.from({ length: Math.max(1, concurrency) }, async () => {
    const out: BenchmarkSample[] = [];
    while (performance.now() < stop) {
      out.push(await execute());
      await yieldToBrowser();
    }
    return out;
  });

  const resolved = await Promise.all(jobs);
  return resolved.flat();
}

export async function runMainThreadPhases(params: {
  model: LoadedModel;
  backend: RuntimeContext["backend"];
  config: BenchmarkConfig;
  adapter: InferenceAdapter;
}): Promise<{ warmup: BenchmarkSample[]; measured: BenchmarkSample[] }> {
  const { model, backend, config, adapter } = params;

  const context: RuntimeContext = { model, backend, batchSize: config.batchSize };
  await adapter.init(context);

  const longTaskCounter = createLongTaskCounter();
  const execute = async (): Promise<BenchmarkSample> => {
    if (config.disableBackgroundExecution && config.visibilityGuardEnabled && getVisibilityState() !== "visible") {
      throw new Error("Benchmark aborted: document is not visible.");
    }
    return sampleSingleRun(adapter, context, longTaskCounter.read);
  };

  try {
    const warmup = await runFixedIterations({
      iterations: Math.max(0, config.warmupRuns),
      concurrency: Math.max(1, config.concurrencyLevel),
      execute
    });

    const measured =
      typeof config.fixedDurationSeconds === "number" && config.fixedDurationSeconds > 0
        ? await runFixedDuration({
            durationMs: config.fixedDurationSeconds * 1000,
            concurrency: Math.max(1, config.concurrencyLevel),
            execute
          })
        : await runFixedIterations({
            iterations: Math.max(30, config.measuredRuns),
            concurrency: Math.max(1, config.concurrencyLevel),
            execute
          });

    return { warmup, measured };
  } finally {
    longTaskCounter.disconnect();
    await adapter.dispose(context);
  }
}

async function runWorkers(params: {
  workerCount: number;
  model: LoadedModel;
  batchSize: number;
  iterations?: number;
  durationMs?: number;
}): Promise<BenchmarkSample[]> {
  const { workerCount, model, batchSize, iterations, durationMs } = params;
  const workers = Array.from({ length: workerCount }, createWorker);
  const completionState =
    typeof SharedArrayBuffer !== "undefined" ? new SharedArrayBuffer(Int32Array.BYTES_PER_ELEMENT) : undefined;

  try {
    const resultPromises = workers.map(
      (worker) =>
        new Promise<WorkerJobResult>((resolve, reject) => {
          worker.onmessage = (event: MessageEvent<WorkerJobResult>) => resolve(event.data);
          worker.onerror = () => reject(new Error("Worker execution failed"));
          worker.postMessage({
            iterations,
            durationMs,
            modelBytes: new Uint8Array(model.bytes.slice(0)),
            batchSize,
            inputSpecs: model.metadata?.inputSpecs,
            completionState
          });
        })
    );

    const resolved = await Promise.all(resultPromises);
    const visibility = getVisibilityState();
    return resolved.flatMap((item) =>
      item.samples.map((sample) => ({
        latencyMs: sample.latencyMs,
        timestampMs: sample.timestampMs,
        heapUsedBytes: undefined,
        visibilityState: visibility,
        longTasksObserved: 0,
        eventLoopLagMs: undefined
      }))
    );
  } finally {
    workers.forEach((worker) => worker.terminate());
  }
}

export function supportsWorkerBenchmark(model: LoadedModel, backend: RuntimeContext["backend"]): boolean {
  return model.format === "onnx" && (backend === "wasm" || backend === "wasm-simd");
}

export async function runWorkerPhases(params: {
  model: LoadedModel;
  backend: RuntimeContext["backend"];
  config: BenchmarkConfig;
}): Promise<{ warmup: BenchmarkSample[]; measured: BenchmarkSample[] }> {
  const { model, backend, config } = params;
  if (config.disableBackgroundExecution && config.visibilityGuardEnabled && getVisibilityState() !== "visible") {
    throw new Error("Benchmark aborted: document is not visible.");
  }
  if (!supportsWorkerBenchmark(model, backend)) {
    throw new Error(`Worker benchmarking is not supported for ${model.format.toUpperCase()} on ${backend.toUpperCase()}.`);
  }
  const workerCount = Math.max(1, config.workerCount);

  const warmup = await runWorkers({
    workerCount,
    model,
    batchSize: config.batchSize,
    iterations: Math.max(0, config.warmupRuns)
  });

  const measured =
    typeof config.fixedDurationSeconds === "number" && config.fixedDurationSeconds > 0
      ? await runWorkers({
          workerCount,
          model,
          batchSize: config.batchSize,
          durationMs: config.fixedDurationSeconds * 1000
        })
      : await runWorkers({
          workerCount,
          model,
          batchSize: config.batchSize,
          iterations: Math.max(30, config.measuredRuns)
        });

  return { warmup, measured };
}
