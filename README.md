# BackBencher Web Benchmark App

Web-first benchmark engine for ONNX / TFLite / TF.js style workloads with backend priority selection (`webgpu -> webgl2 -> wasm-simd -> wasm`), warmup + measured loops, worker concurrency, stability checks, and telemetry upload hooks.

## Implemented coverage

- Capability detection: browser, version, OS, WebGPU/WebGL2/WASM/SIMD/SAB, logical cores, device memory, GPU renderer.
- Model loading: signed URL expiry guard + SHA-256 verification.
- Backend fallback policy with fallback event logging.
- Concurrency: single/multi worker, fixed iterations, fixed duration.
- Statistical rigor: mean/median/std/P50/P90/P99/min/max.
- Stability signals: visibility throttling detection, long-task inflation, non-deterministic flagging.
- Multi-model orchestration: sequential and parallel with interference delta.
- Telemetry: pluggable client, Firestore client, offline queue and online flush.
- CI hooks: window-level runner + headless helper in `src/ci`.

## Quick start

```bash
npm install
npm run dev
```

Expose config via `window.BENCHMARK_CONFIG` or call `window.runBackBencherBenchmark(config)`.

## Example config

```ts
await window.runBackBencherBenchmark({
  modelList: [
    {
      id: "resnet50",
      version: "1.0.0",
      url: "https://cdn.example.com/resnet50.onnx",
      format: "onnx",
      checksumSha256: "<sha256>"
    }
  ],
  backendPriority: ["webgpu", "webgl2", "wasm-simd", "wasm"],
  warmupRuns: 10,
  measuredRuns: 50,
  fixedDurationSeconds: 0,
  useWorkers: true,
  workerCount: 2,
  concurrencyLevel: 2,
  batchSize: 1,
  visibilityGuardEnabled: true,
  disableBackgroundExecution: true,
  useSimd: true,
  webglHighPrecisionMode: true,
  limitInitializationTime: false,
  checkRamConstraints: false,
  buildVersion: "dev",
  uploadTelemetry: false
});
```

## Firestore telemetry

```ts
import { createFirestoreTelemetryClient, createQueuedTelemetryClient } from "./src/index";

const client = createQueuedTelemetryClient(
  createFirestoreTelemetryClient({
    firebaseConfig: {
      apiKey: "...",
      authDomain: "...",
      projectId: "...",
      appId: "..."
    }
  })
);
```

Pass `telemetryClient: client` and `uploadTelemetry: true` in benchmark config.

## CI usage

- Browser hook: `window.runBackBencherBenchmark(...)`
- Headless helper: `src/ci/runner.ts`
- Playwright reference: `src/ci/playwright-example.ts`

