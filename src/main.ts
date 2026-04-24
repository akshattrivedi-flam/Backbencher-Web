import { benchmarkModels } from "./benchmark";
import { detectWebCapabilities } from "./capabilities";
import { withBenchmarkDefaults } from "./defaults";
import { registerBackgroundSync } from "./telemetry";
import type {
  BackendType,
  BenchmarkModelsArgs,
  BenchmarkReport,
  DeviceCapabilities,
  ModelFormat,
  ModelSpec
} from "./types";

declare global {
  interface Window {
    BENCHMARK_CONFIG?: Partial<BenchmarkModelsArgs>;
    runBackBencherBenchmark?: (config: Partial<BenchmarkModelsArgs>) => Promise<BenchmarkReport>;
    __LAST_BENCHMARK_REPORT__?: BenchmarkReport;
    __BACKBENCHER_TFLITE_BASE__?: string;
  }
}

const REPORT_HISTORY_KEY = "backbencher.reportHistory.v1";
const CONTROL_STATE_KEY = "backbencher.controlState.v1";
const MAX_HISTORY_ITEMS = 8;

let uploadedModels: ModelSpec[] = [];

interface ScenarioPreset {
  warmupRuns: number;
  measuredRuns: number;
  fixedDurationSeconds: number;
  workerCount: number;
  concurrencyLevel: number;
  batchSize: number;
  executionPreference: BenchmarkModelsArgs["executionPreference"];
  multiModelMode: BenchmarkModelsArgs["multiModelMode"];
}

const SCENARIO_PRESETS: Record<string, ScenarioPreset> = {
  balanced: {
    warmupRuns: 10,
    measuredRuns: 30,
    fixedDurationSeconds: 0,
    workerCount: 2,
    concurrencyLevel: 2,
    batchSize: 1,
    executionPreference: "default",
    multiModelMode: "sequential"
  },
  latency: {
    warmupRuns: 12,
    measuredRuns: 40,
    fixedDurationSeconds: 0,
    workerCount: 1,
    concurrencyLevel: 1,
    batchSize: 1,
    executionPreference: "fast_single_answer",
    multiModelMode: "sequential"
  },
  throughput: {
    warmupRuns: 16,
    measuredRuns: 60,
    fixedDurationSeconds: 20,
    workerCount: 4,
    concurrencyLevel: 4,
    batchSize: 2,
    executionPreference: "sustained",
    multiModelMode: "parallel"
  },
  torture: {
    warmupRuns: 20,
    measuredRuns: 80,
    fixedDurationSeconds: 30,
    workerCount: 6,
    concurrencyLevel: 6,
    batchSize: 4,
    executionPreference: "sustained",
    multiModelMode: "parallel"
  }
};

function inferFormat(name: string): ModelFormat {
  const lower = name.toLowerCase();
  if (lower.endsWith(".tflite")) return "tflite";
  if (lower.endsWith(".json")) return "tfjs";
  return "onnx";
}

function formatNumber(value: number | undefined, digits = 2): string {
  if (typeof value !== "number" || Number.isNaN(value)) return "--";
  return value.toFixed(digits);
}

function readHistory(): BenchmarkReport[] {
  const raw = localStorage.getItem(REPORT_HISTORY_KEY);
  if (!raw) return [];

  try {
    const parsed = JSON.parse(raw) as BenchmarkReport[];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeHistory(report: BenchmarkReport): void {
  const next = [report, ...readHistory()].slice(0, MAX_HISTORY_ITEMS);
  localStorage.setItem(REPORT_HISTORY_KEY, JSON.stringify(next));
}

function readControlState(): Record<string, string | boolean> {
  const raw = localStorage.getItem(CONTROL_STATE_KEY);
  if (!raw) return {};

  try {
    const parsed = JSON.parse(raw) as Record<string, string | boolean>;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function writeControlState(state: Record<string, string | boolean>): void {
  localStorage.setItem(CONTROL_STATE_KEY, JSON.stringify(state));
}

function computeBenchmarkIndex(report: BenchmarkReport): number {
  if (report.results.length === 0) return 0;

  const totalThroughput = report.results.reduce((sum, result) => sum + result.metrics.throughputIps, 0);
  const avgP99 =
    report.results.reduce((sum, result) => sum + result.metrics.latency.p99LatencyMs, 0) / report.results.length;
  const stabilityPenalty = report.results.filter((result) => result.metrics.nonDeterministic).length * 14;
  return Math.max(0, totalThroughput * 10 - avgP99 - stabilityPenalty);
}

function cloneReport(report: BenchmarkReport): BenchmarkReport {
  return JSON.parse(JSON.stringify(report)) as BenchmarkReport;
}

function buildRunDescriptor(config: Partial<BenchmarkModelsArgs>): string {
  return `${config.modelList?.length ?? 0} model(s) · ${config.workerCount ?? 1} worker(s) · ${(config.backendPriority ?? []).join(" -> ")}`;
}

function collectControlIds(): string[] {
  return [
    "modelUrl",
    "modelId",
    "modelVersion",
    "modelChecksum",
    "inputShape",
    "inputDtype",
    "scenarioPreset",
    "warmupRuns",
    "measuredRuns",
    "fixedDurationSeconds",
    "workerCount",
    "concurrencyLevel",
    "batchSize",
    "executionPreference",
    "multiModelMode",
    "buildVersion",
    "runTag",
    "seed",
    "tfliteAssetBase",
    "backendWebGpu",
    "backendWebGl2",
    "backendWasmSimd",
    "backendWasm",
    "useWorkers",
    "useSimd",
    "visibilityGuardEnabled",
    "disableBackgroundExecution",
    "webglHighPrecisionMode",
    "limitInitializationTime",
    "checkRamConstraints",
    "uploadTelemetry"
  ];
}

function saveControlState(): void {
  const nextState: Record<string, string | boolean> = {};

  for (const id of collectControlIds()) {
    const element = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
    if (!element) continue;

    if (element instanceof HTMLInputElement && element.type === "checkbox") {
      nextState[id] = element.checked;
    } else {
      nextState[id] = element.value;
    }
  }

  writeControlState(nextState);
}

function restoreControlState(): void {
  const state = readControlState();

  for (const id of collectControlIds()) {
    const element = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
    if (!element) continue;

    const value = state[id];
    if (typeof value === "undefined") continue;

    if (element instanceof HTMLInputElement && element.type === "checkbox") {
      element.checked = Boolean(value);
    } else if (typeof value === "string") {
      element.value = value;
    }
  }
}

function buildBackendPriorityFromUi(): BackendType[] {
  const values = [
    { id: "backendWebGpu", value: "webgpu" as const },
    { id: "backendWebGl2", value: "webgl2" as const },
    { id: "backendWasmSimd", value: "wasm-simd" as const },
    { id: "backendWasm", value: "wasm" as const }
  ];

  const selected = values
    .filter((item) => (document.getElementById(item.id) as HTMLInputElement).checked)
    .map((item) => item.value);

  return selected.length > 0 ? selected : ["webgpu", "webgl2", "wasm-simd", "wasm"];
}

function getSelectedMode(): "sequential" | "parallel" {
  return (document.getElementById("multiModelMode") as HTMLSelectElement).value === "parallel"
    ? "parallel"
    : "sequential";
}

function appendLog(text: string): void {
  const logEl = document.getElementById("log") as HTMLPreElement;
  const timestamp = new Date().toLocaleTimeString();
  logEl.textContent = `[${timestamp}] ${text}\n${logEl.textContent ?? ""}`;
}

function setStatus(text: string): void {
  const statusEl = document.getElementById("statusText") as HTMLSpanElement;
  statusEl.textContent = text;
}

function setRunMeta(text: string): void {
  const metaEl = document.getElementById("runMeta") as HTMLDivElement;
  metaEl.textContent = text;
}

function syncTfliteAssetBase(): void {
  const input = document.getElementById("tfliteAssetBase") as HTMLInputElement | null;
  if (!input) return;

  const value = input.value.trim();
  window.__BACKBENCHER_TFLITE_BASE__ = value || undefined;
}

function ensureTfliteAssetBaseField(): void {
  const input = document.getElementById("tfliteAssetBase") as HTMLInputElement | null;
  if (!input) return;

  const effectiveBase = window.__BACKBENCHER_TFLITE_BASE__ ?? import.meta.env.VITE_TFLITE_ASSET_BASE ?? "";
  if (!input.value && effectiveBase) {
    input.value = effectiveBase;
  }
}

function createRemoteModelFromInputs(): ModelSpec | null {
  const modelUrl = (document.getElementById("modelUrl") as HTMLInputElement).value.trim();
  if (!modelUrl) return null;

  const modelId = (document.getElementById("modelId") as HTMLInputElement).value.trim() || "remote-model";
  const version = (document.getElementById("modelVersion") as HTMLInputElement).value.trim() || "1.0.0";
  const checksum = (document.getElementById("modelChecksum") as HTMLInputElement).value.trim();

  return {
    id: modelId,
    version,
    url: modelUrl,
    format: inferFormat(modelUrl),
    checksumSha256: checksum || undefined,
    metadata: {
      inputSpecs: readInputSpecsFromUi()
    }
  };
}

function readInputSpecsFromUi(): { shape: number[]; dtype?: "float32" | "int32" | "bool" }[] | undefined {
  const shapeRaw = (document.getElementById("inputShape") as HTMLInputElement | null)?.value.trim() ?? "";
  const dtypeRaw = ((document.getElementById("inputDtype") as HTMLSelectElement | null)?.value ?? "float32") as
    | "float32"
    | "int32"
    | "bool";

  if (!shapeRaw) {
    return undefined;
  }

  const shape = shapeRaw
    .split(",")
    .map((item) => Number(item.trim()))
    .filter((value) => Number.isFinite(value) && value > 0);

  return shape.length > 0 ? [{ shape, dtype: dtypeRaw }] : undefined;
}

function createUploadedModels(files: File[]): ModelSpec[] {
  const jsonFiles = files.filter((file) => file.name.toLowerCase().endsWith(".json"));
  const nonJsonFiles = files.filter((file) => !file.name.toLowerCase().endsWith(".json"));

  const tfjsModels = jsonFiles.map((jsonFile) => ({
    id: jsonFile.name.replace(/\.[^.]+$/, "") || "tfjs-model",
    version: "local-upload",
    url: URL.createObjectURL(jsonFile),
    format: "tfjs" as const,
    metadata: {
      originalName: jsonFile.name,
      sizeBytes: jsonFile.size,
      uploadedFromDevice: true,
      localFiles: [jsonFile, ...nonJsonFiles]
    }
  }));

  const otherFiles = files
    .filter((file) => !file.name.toLowerCase().endsWith(".json") && !file.name.toLowerCase().endsWith(".bin"))
    .map((file, index) => ({
      id: file.name.replace(/\.[^.]+$/, "") || `uploaded-model-${index + 1}`,
      version: "local-upload",
      url: URL.createObjectURL(file),
      format: inferFormat(file.name),
      metadata: {
        originalName: file.name,
        sizeBytes: file.size,
        uploadedFromDevice: true,
        localFiles: [file]
      }
    }));

  return [...tfjsModels, ...otherFiles];
}

function getAllModels(): ModelSpec[] {
  const remoteModel = createRemoteModelFromInputs();
  const inputSpecs = readInputSpecsFromUi();
  const normalizedUploads = uploadedModels.map((model) => ({
    ...model,
    metadata: {
      ...model.metadata,
      inputSpecs
    }
  }));

  return remoteModel ? [remoteModel, ...normalizedUploads] : normalizedUploads;
}

function renderModelQueue(): void {
  const container = document.getElementById("modelQueue") as HTMLDivElement;
  const models = getAllModels();

  if (models.length === 0) {
    container.innerHTML = `<div class="empty-state">No models loaded. Add a remote URL or upload files from your device.</div>`;
    return;
  }

  container.innerHTML = models
    .map(
      (model, index) => `
        <article class="model-chip">
          <div>
            <strong>${model.id}</strong>
            <div class="subtle">${model.format.toUpperCase()} · ${model.version}</div>
          </div>
          <button class="ghost-button" data-model-remove="${index}">Remove</button>
        </article>
      `
    )
    .join("");

  container.querySelectorAll<HTMLButtonElement>("[data-model-remove]").forEach((button) => {
    button.onclick = () => {
      const index = Number(button.dataset.modelRemove);
      const remotePresent = !!createRemoteModelFromInputs();
      if (remotePresent && index === 0) {
        (document.getElementById("modelUrl") as HTMLInputElement).value = "";
        (document.getElementById("modelChecksum") as HTMLInputElement).value = "";
        (document.getElementById("modelId") as HTMLInputElement).value = "remote-model";
      } else {
        const uploadedIndex = remotePresent ? index - 1 : index;
        const removed = uploadedModels[uploadedIndex];
        if (removed?.url.startsWith("blob:")) {
          URL.revokeObjectURL(removed.url);
        }
        uploadedModels = uploadedModels.filter((_, itemIndex) => itemIndex !== uploadedIndex);
      }
      renderModelQueue();
      appendLog("Updated model queue.");
    };
  });
}

function renderOverviewRail(): void {
  const overviewEl = document.getElementById("overviewRail") as HTMLDivElement | null;
  if (!overviewEl) return;

  const models = getAllModels();
  const history = readHistory();
  const lastReport = history[0];
  const lastIndex = lastReport ? computeBenchmarkIndex(lastReport) : undefined;
  const stableRuns = history.filter((report) => report.results.every((result) => !result.metrics.nonDeterministic)).length;

  overviewEl.innerHTML = `
    <div class="overview-tile">
      <span>Queued Models</span>
      <strong>${models.length}</strong>
      <p>${models.length > 0 ? buildRunDescriptor(buildConfigFromUi()) : "No models loaded yet"}</p>
    </div>
    <div class="overview-tile accent-card">
      <span>Latest Benchmark Index</span>
      <strong>${formatNumber(lastIndex, 0)}</strong>
      <p>${lastReport ? `${lastReport.selectedBackend.toUpperCase()} winner profile` : "Run the first benchmark to seed history"}</p>
    </div>
    <div class="overview-tile">
      <span>Stable Reports</span>
      <strong>${stableRuns}/${history.length}</strong>
      <p>Runs without instability flags in local history</p>
    </div>
    <div class="overview-tile">
      <span>Deploy Posture</span>
      <strong>${window.__BACKBENCHER_TFLITE_BASE__ ? "Self-Hosted" : "Hybrid"}</strong>
      <p>${window.__BACKBENCHER_TFLITE_BASE__ ? "TFLite assets served from your controlled origin" : "TFLite assets default to CDN until overridden"}</p>
    </div>
  `;
}

function renderHistory(): void {
  const historyEl = document.getElementById("historyList") as HTMLDivElement;
  const history = readHistory();

  if (history.length === 0) {
    historyEl.innerHTML = `<div class="empty-state">No completed runs yet.</div>`;
    return;
  }

  historyEl.innerHTML = history
    .map((report, index) => {
      const modelCount = report.results.length;
      return `
        <button class="history-item" data-history-index="${index}">
          <strong>${report.selectedBackend.toUpperCase()}</strong>
          <span>${modelCount} model${modelCount === 1 ? "" : "s"} · ${formatNumber(report.durationMs, 0)} ms</span>
        </button>
      `;
    })
    .join("");

  historyEl.querySelectorAll<HTMLButtonElement>("[data-history-index]").forEach((button) => {
    button.onclick = () => {
      const index = Number(button.dataset.historyIndex);
      const report = readHistory()[index];
      if (!report) return;
      window.__LAST_BENCHMARK_REPORT__ = report;
      renderReport(report);
      appendLog(`Loaded historical report ${report.runId}.`);
    };
  });
}

function renderInsights(): void {
  const panel = document.getElementById("insightsPanel") as HTMLDivElement;
  const history = readHistory();

  if (history.length === 0) {
    panel.innerHTML = `<div class="empty-state">Run a few scenarios and this panel will surface the fastest backend, strongest benchmark index, and stability leaders.</div>`;
    return;
  }

  const ranked = [...history].sort((a, b) => computeBenchmarkIndex(b) - computeBenchmarkIndex(a));
  const best = ranked[0];
  const stableCount = history.filter((report) => report.results.every((result) => !result.metrics.nonDeterministic)).length;
  const backendWins = history.reduce<Record<string, number>>((acc, report) => {
    acc[report.selectedBackend] = (acc[report.selectedBackend] ?? 0) + 1;
    return acc;
  }, {});
  const topBackend = Object.entries(backendWins).sort((a, b) => b[1] - a[1])[0];

  panel.innerHTML = `
    <div class="insight-card accent-card">
      <span>Top Benchmark Index</span>
      <strong>${formatNumber(computeBenchmarkIndex(best), 0)}</strong>
      <p>${best.selectedBackend.toUpperCase()} · ${best.results.length} model${best.results.length === 1 ? "" : "s"}</p>
    </div>
    <div class="insight-card">
      <span>Most Repeated Winner</span>
      <strong>${topBackend ? topBackend[0].toUpperCase() : "--"}</strong>
      <p>${topBackend ? `${topBackend[1]} historical win(s)` : "No runs yet"}</p>
    </div>
    <div class="insight-card">
      <span>Stable Reports</span>
      <strong>${stableCount}/${history.length}</strong>
      <p>Reports without throttle or long-task instability flags</p>
    </div>
  `;
}

function renderCapabilities(capabilities: DeviceCapabilities): void {
  const panel = document.getElementById("capabilitiesPanel") as HTMLDivElement;
  panel.innerHTML = `
    <div class="metric-card"><span>Browser</span><strong>${capabilities.browser.name} ${capabilities.browser.version}</strong></div>
    <div class="metric-card"><span>OS</span><strong>${capabilities.browser.os}</strong></div>
    <div class="metric-card"><span>GPU Renderer</span><strong>${capabilities.gpuRenderer ?? "Unavailable"}</strong></div>
    <div class="metric-card"><span>WebGPU</span><strong>${capabilities.webgpu ? "Yes" : "No"}</strong></div>
    <div class="metric-card"><span>WebGL2</span><strong>${capabilities.webgl2 ? "Yes" : "No"}</strong></div>
    <div class="metric-card"><span>WASM SIMD</span><strong>${capabilities.wasmSIMD ? "Yes" : "No"}</strong></div>
    <div class="metric-card"><span>SharedArrayBuffer</span><strong>${capabilities.sharedArrayBuffer ? "Yes" : "No"}</strong></div>
    <div class="metric-card"><span>Logical Cores</span><strong>${capabilities.hardwareConcurrency}</strong></div>
    <div class="metric-card"><span>Device Memory</span><strong>${capabilities.deviceMemoryGB ?? "--"} GB</strong></div>
  `;
}

function renderReport(report: BenchmarkReport): void {
  const summaryEl = document.getElementById("reportSummary") as HTMLDivElement;
  const resultsEl = document.getElementById("reportResults") as HTMLDivElement;

  const aggregateThroughput = report.results.reduce((sum, item) => sum + item.metrics.throughputIps, 0);
  const maxP99 = report.results.reduce((max, item) => Math.max(max, item.metrics.latency.p99LatencyMs), 0);
  const nonDeterministicCount = report.results.filter((item) => item.metrics.nonDeterministic).length;
  const benchmarkIndex = computeBenchmarkIndex(report);

  summaryEl.innerHTML = `
    <div class="metric-card hero-card accent-card"><span>Benchmark Index</span><strong>${formatNumber(benchmarkIndex, 0)}</strong></div>
    <div class="metric-card hero-card"><span>Selected Backend</span><strong>${report.selectedBackend.toUpperCase()}</strong></div>
    <div class="metric-card hero-card"><span>Aggregate Throughput</span><strong>${formatNumber(aggregateThroughput)} inf/s</strong></div>
    <div class="metric-card hero-card"><span>Peak P99</span><strong>${formatNumber(maxP99)} ms</strong></div>
    <div class="metric-card hero-card"><span>Non-Deterministic Runs</span><strong>${nonDeterministicCount}</strong></div>
    <div class="metric-card hero-card"><span>Total Duration</span><strong>${formatNumber(report.durationMs, 0)} ms</strong></div>
    <div class="metric-card hero-card"><span>Models</span><strong>${report.results.length}</strong></div>
  `;

  resultsEl.innerHTML = report.results
    .map(
      (result) => `
        <article class="result-card">
          <div class="result-header">
            <div>
              <h3>${result.modelId}</h3>
              <p>${result.backend.toUpperCase()} · concurrency ${result.concurrencyLevel}</p>
            </div>
            <div class="result-badge ${result.metrics.nonDeterministic ? "warn" : "ok"}">
              ${result.metrics.nonDeterministic ? "Flagged" : "Stable"}
            </div>
          </div>
          <div class="result-grid">
            <div><span>Mean</span><strong>${formatNumber(result.metrics.latency.meanLatencyMs)} ms</strong></div>
            <div><span>P50</span><strong>${formatNumber(result.metrics.latency.p50LatencyMs)} ms</strong></div>
            <div><span>P90</span><strong>${formatNumber(result.metrics.latency.p90LatencyMs)} ms</strong></div>
            <div><span>P99</span><strong>${formatNumber(result.metrics.latency.p99LatencyMs)} ms</strong></div>
            <div><span>Std Dev</span><strong>${formatNumber(result.metrics.latency.stdDeviationLatencyMs)} ms</strong></div>
            <div><span>Throughput</span><strong>${formatNumber(result.metrics.throughputIps)} inf/s</strong></div>
            <div><span>Memory Peak</span><strong>${formatNumber(result.metrics.memoryPeakBytes, 0)} B</strong></div>
            <div><span>Interference</span><strong>${formatNumber(result.metrics.interferenceDeltaPercent)}%</strong></div>
          </div>
        </article>
      `
    )
    .join("");

  setRunMeta(
    `Run ${report.runId} finished at ${new Date(report.completedAtIso).toLocaleString()} with ${report.results.length} result${report.results.length === 1 ? "" : "s"}.`
  );
}

function renderEmptyReportState(): void {
  const summaryEl = document.getElementById("reportSummary") as HTMLDivElement;
  const resultsEl = document.getElementById("reportResults") as HTMLDivElement;

  summaryEl.innerHTML = `
    <div class="empty-state">Run a benchmark to populate elite performance summary cards.</div>
  `;
  resultsEl.innerHTML = "";
}

function applyPreset(name: string): void {
  const preset = SCENARIO_PRESETS[name];
  if (!preset) return;

  (document.getElementById("warmupRuns") as HTMLInputElement).value = String(preset.warmupRuns);
  (document.getElementById("measuredRuns") as HTMLInputElement).value = String(preset.measuredRuns);
  (document.getElementById("fixedDurationSeconds") as HTMLInputElement).value = String(preset.fixedDurationSeconds);
  (document.getElementById("workerCount") as HTMLInputElement).value = String(preset.workerCount);
  (document.getElementById("concurrencyLevel") as HTMLInputElement).value = String(preset.concurrencyLevel);
  (document.getElementById("batchSize") as HTMLInputElement).value = String(preset.batchSize);
  (document.getElementById("executionPreference") as HTMLSelectElement).value = preset.executionPreference ?? "default";
  (document.getElementById("multiModelMode") as HTMLSelectElement).value = preset.multiModelMode ?? "sequential";
  appendLog(`Applied ${name} scenario preset.`);
}

function buildConfigFromUi(): Partial<BenchmarkModelsArgs> {
  const models = getAllModels();

  return {
    modelList: models,
    buildVersion: (document.getElementById("buildVersion") as HTMLInputElement).value.trim() || "dev",
    runTag: (document.getElementById("runTag") as HTMLInputElement).value.trim() || undefined,
    backendPriority: buildBackendPriorityFromUi(),
    measuredRuns: Number((document.getElementById("measuredRuns") as HTMLInputElement).value) || 30,
    warmupRuns: Number((document.getElementById("warmupRuns") as HTMLInputElement).value) || 10,
    fixedDurationSeconds: Number((document.getElementById("fixedDurationSeconds") as HTMLInputElement).value) || undefined,
    useWorkers: (document.getElementById("useWorkers") as HTMLInputElement).checked,
    workerCount: Number((document.getElementById("workerCount") as HTMLInputElement).value) || 1,
    concurrencyLevel: Number((document.getElementById("concurrencyLevel") as HTMLInputElement).value) || 1,
    batchSize: Number((document.getElementById("batchSize") as HTMLInputElement).value) || 1,
    multiModelMode: getSelectedMode(),
    uploadTelemetry: (document.getElementById("uploadTelemetry") as HTMLInputElement).checked,
    useSimd: (document.getElementById("useSimd") as HTMLInputElement).checked,
    visibilityGuardEnabled: (document.getElementById("visibilityGuardEnabled") as HTMLInputElement).checked,
    disableBackgroundExecution: (document.getElementById("disableBackgroundExecution") as HTMLInputElement).checked,
    webglHighPrecisionMode: (document.getElementById("webglHighPrecisionMode") as HTMLInputElement).checked,
    limitInitializationTime: (document.getElementById("limitInitializationTime") as HTMLInputElement).checked,
    checkRamConstraints: (document.getElementById("checkRamConstraints") as HTMLInputElement).checked,
    executionPreference: (document.getElementById("executionPreference") as HTMLSelectElement).value as BenchmarkModelsArgs["executionPreference"],
    seed: Number((document.getElementById("seed") as HTMLInputElement).value) || undefined
  };
}

function exportReport(): void {
  const report = window.__LAST_BENCHMARK_REPORT__;
  if (!report) {
    appendLog("No report available to export.");
    return;
  }

  const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `${report.runId}.json`;
  anchor.click();
  URL.revokeObjectURL(url);
  appendLog(`Exported ${report.runId}.json`);
}

function installUi(): void {
  document.body.innerHTML = `
    <main class="app-shell">
      <section class="topbar">
        <div class="topbar-brand">
          <div class="topbar-mark">BB</div>
          <div>
            <div class="eyebrow">State Of The Art Web Inference Lab</div>
            <strong>BackBencher Operator Console</strong>
          </div>
        </div>
        <div class="topbar-deploy">
          <label>
            <span>TFLite Asset Base</span>
            <input id="tfliteAssetBase" placeholder="https://your-origin.example.com/tflite/" />
          </label>
        </div>
      </section>

      <section class="hero">
        <div class="hero-copy">
          <div class="eyebrow">Elite Web Benchmark Lab</div>
          <h1>BackBencher Control Room</h1>
          <p>
            Load local or remote models, push concurrency, sweep runtimes, capture stability, and review
            regression-grade telemetry from one dashboard.
          </p>
        </div>
        <div class="hero-side">
          <div class="hero-panel">
            <span>System Status</span>
            <strong id="statusText">Ready</strong>
            <div id="runMeta" class="subtle">No completed runs yet.</div>
          </div>
        </div>
      </section>

      <section id="overviewRail" class="overview-rail"></section>

      <section class="dashboard-grid">
        <section class="panel">
          <div class="panel-header">
            <h2>Model Intake</h2>
            <span class="subtle">Remote URL + local device uploads</span>
          </div>

          <div class="form-grid">
            <label>
              <span>Remote Model URL</span>
              <input id="modelUrl" placeholder="https://cdn.example.com/model.onnx" />
            </label>
            <label>
              <span>Model ID</span>
              <input id="modelId" value="remote-model" />
            </label>
            <label>
              <span>Version</span>
              <input id="modelVersion" value="1.0.0" />
            </label>
            <label>
              <span>SHA-256 Checksum</span>
              <input id="modelChecksum" placeholder="optional" />
            </label>
            <label>
              <span>Input Shape Override</span>
              <input id="inputShape" placeholder="1,224,224,3" />
            </label>
            <label>
              <span>Input DType</span>
              <select id="inputDtype">
                <option value="float32">float32</option>
                <option value="int32">int32</option>
                <option value="bool">bool</option>
              </select>
            </label>
          </div>

          <label class="upload-drop">
            <input id="fileUpload" type="file" multiple accept=".onnx,.tflite,.json" hidden />
            <strong>Upload model files from this device</strong>
            <span>Supports ONNX, TFLite, and TFJS graph JSON. Files are kept local via blob URLs.</span>
          </label>

          <div id="modelQueue" class="stack"></div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2>Run Controls</h2>
            <span class="subtle">Tune stress, stability, and throughput</span>
          </div>

          <div class="command-strip">
            <div class="command-card">
              <span>Scenario Preset</span>
              <select id="scenarioPreset">
                <option value="balanced">Balanced Lab</option>
                <option value="latency">Latency Hunter</option>
                <option value="throughput">Throughput Push</option>
                <option value="torture">Torture Test</option>
              </select>
            </div>
            <div class="command-card">
              <span>Automation</span>
              <strong>One-click backend sweep and concurrency ladder</strong>
            </div>
          </div>

          <div class="form-grid dense">
            <label>
              <span>Warmup Runs</span>
              <input id="warmupRuns" type="number" min="0" value="10" />
            </label>
            <label>
              <span>Measured Runs</span>
              <input id="measuredRuns" type="number" min="1" value="30" />
            </label>
            <label>
              <span>Fixed Duration (s)</span>
              <input id="fixedDurationSeconds" type="number" min="0" value="0" />
            </label>
            <label>
              <span>Worker Count</span>
              <input id="workerCount" type="number" min="1" value="2" />
            </label>
            <label>
              <span>Concurrency Level</span>
              <input id="concurrencyLevel" type="number" min="1" value="2" />
            </label>
            <label>
              <span>Batch Size</span>
              <input id="batchSize" type="number" min="1" value="1" />
            </label>
            <label>
              <span>Execution Preference</span>
              <select id="executionPreference">
                <option value="default">Default</option>
                <option value="fast_single_answer">Fast Single Answer</option>
                <option value="sustained">Sustained</option>
                <option value="low_power">Low Power</option>
              </select>
            </label>
            <label>
              <span>Multi-Model Mode</span>
              <select id="multiModelMode">
                <option value="sequential">Sequential</option>
                <option value="parallel">Parallel</option>
              </select>
            </label>
            <label>
              <span>Build Version</span>
              <input id="buildVersion" value="dev" />
            </label>
            <label>
              <span>Run Tag</span>
              <input id="runTag" placeholder="nightly-webgpu" />
            </label>
            <label>
              <span>Seed</span>
              <input id="seed" type="number" min="0" placeholder="optional" />
            </label>
          </div>

          <div class="checkbox-grid">
            <label><input id="backendWebGpu" type="checkbox" checked /> WebGPU</label>
            <label><input id="backendWebGl2" type="checkbox" checked /> WebGL2</label>
            <label><input id="backendWasmSimd" type="checkbox" checked /> WASM SIMD</label>
            <label><input id="backendWasm" type="checkbox" checked /> WASM</label>
            <label><input id="useWorkers" type="checkbox" checked /> Use Workers</label>
            <label><input id="useSimd" type="checkbox" checked /> Allow SIMD</label>
            <label><input id="visibilityGuardEnabled" type="checkbox" checked /> Visibility Guard</label>
            <label><input id="disableBackgroundExecution" type="checkbox" checked /> Stop Hidden Tab Runs</label>
            <label><input id="webglHighPrecisionMode" type="checkbox" checked /> WebGL High Precision</label>
            <label><input id="limitInitializationTime" type="checkbox" /> Limit Init Time</label>
            <label><input id="checkRamConstraints" type="checkbox" /> RAM Guardrail</label>
            <label><input id="uploadTelemetry" type="checkbox" /> Upload Telemetry</label>
          </div>

          <div class="button-row">
            <button id="runBtn" class="primary-button">Run Benchmark</button>
            <button id="sweepBtn" class="secondary-button">Backend Sweep</button>
            <button id="ladderBtn" class="secondary-button">Concurrency Ladder</button>
            <button id="scanBtn" class="secondary-button">Scan Capabilities</button>
            <button id="exportBtn" class="secondary-button">Export JSON</button>
            <button id="clearLogBtn" class="secondary-button">Clear Log</button>
          </div>
        </section>
      </section>

      <section class="report-shell">
        <div class="panel">
          <div class="panel-header">
            <h2>System Capabilities</h2>
            <span class="subtle">Live browser and runtime support</span>
          </div>
          <div id="capabilitiesPanel" class="metrics-grid"></div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2>Run Summary</h2>
            <span class="subtle">Topline output from the latest benchmark</span>
          </div>
          <div id="reportSummary" class="metrics-grid"></div>
          <div id="reportResults" class="results-stack"></div>
        </div>
      </section>

      <section class="dashboard-grid">
        <section class="panel">
          <div class="panel-header">
            <h2>Performance Intelligence</h2>
            <span class="subtle">Ranking and stability insights from local history</span>
          </div>
          <div id="insightsPanel" class="metrics-grid"></div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2>Run History</h2>
            <span class="subtle">Stored locally in this browser</span>
          </div>
          <div id="historyList" class="stack"></div>
        </section>

        <section class="panel">
          <div class="panel-header">
            <h2>Telemetry Log</h2>
            <span class="subtle">Execution stream, errors, and exported reports</span>
          </div>
          <pre id="log" class="log-panel"></pre>
        </section>
      </section>
    </main>
  `;

  const existingStyle = document.getElementById("backbencher-dashboard-style");
  if (existingStyle) {
    existingStyle.remove();
  }

  const style = document.createElement("style");
  style.id = "backbencher-dashboard-style";
  style.textContent = `
    :root {
      --bg: #efe7da;
      --bg-deep: #d8c8b4;
      --panel: rgba(255, 252, 246, 0.78);
      --panel-strong: rgba(255, 252, 246, 0.94);
      --ink: #111111;
      --muted: #64594f;
      --line: rgba(17, 17, 17, 0.12);
      --accent: #bb3e03;
      --accent-2: #005f73;
      --warn: #ae2012;
      --ok: #386641;
      --shadow: 0 18px 40px rgba(27, 20, 14, 0.1);
      --shadow-strong: 0 28px 70px rgba(27, 20, 14, 0.16);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(0, 95, 115, 0.22), transparent 28%),
        radial-gradient(circle at 85% 15%, rgba(187, 62, 3, 0.18), transparent 24%),
        radial-gradient(circle at 50% 100%, rgba(123, 44, 191, 0.07), transparent 25%),
        linear-gradient(180deg, #f6f0e7 0%, var(--bg) 65%, var(--bg-deep) 100%);
      font-family: "Avenir Next", "Iowan Old Style", "Helvetica Neue", sans-serif;
    }

    input, select, button {
      font: inherit;
    }

    .app-shell {
      width: min(1400px, calc(100vw - 32px));
      margin: 24px auto 56px;
    }

    .topbar {
      display: grid;
      grid-template-columns: 1.3fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }

    .topbar-brand, .topbar-deploy {
      background: rgba(255, 250, 242, 0.7);
      border: 1px solid var(--line);
      border-radius: 22px;
      box-shadow: var(--shadow);
      backdrop-filter: blur(16px);
      padding: 18px 20px;
    }

    .topbar-brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .topbar-brand strong {
      display: block;
      font-size: 1.25rem;
      letter-spacing: -0.03em;
    }

    .topbar-mark {
      width: 48px;
      height: 48px;
      border-radius: 16px;
      display: grid;
      place-items: center;
      font-weight: 700;
      color: white;
      background: linear-gradient(135deg, var(--accent), var(--accent-2));
      box-shadow: 0 10px 24px rgba(0, 95, 115, 0.2);
    }

    .hero {
      display: grid;
      grid-template-columns: 1.7fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }

    .hero-copy, .hero-panel, .panel {
      background: var(--panel);
      backdrop-filter: blur(16px);
      border: 1px solid var(--line);
      box-shadow: var(--shadow-strong);
      border-radius: 24px;
    }

    .hero-copy {
      padding: 28px;
    }

    .hero-copy h1 {
      margin: 10px 0 12px;
      font-size: clamp(2.2rem, 4vw, 4.7rem);
      line-height: 0.96;
      letter-spacing: -0.04em;
    }

    .hero-copy p {
      max-width: 60ch;
      color: var(--muted);
      font-size: 1rem;
      line-height: 1.6;
      margin: 0;
    }

    .eyebrow {
      display: inline-block;
      padding: 6px 10px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.35);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.12em;
    }

    .hero-panel {
      height: 100%;
      padding: 24px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      background:
        linear-gradient(180deg, rgba(255, 252, 246, 0.98), rgba(255, 246, 236, 0.84)),
        linear-gradient(135deg, rgba(0, 95, 115, 0.08), rgba(187, 62, 3, 0.08));
    }

    .overview-rail {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }

    .overview-tile {
      padding: 16px 18px;
      border-radius: 20px;
      border: 1px solid var(--line);
      background: rgba(255, 252, 246, 0.72);
      box-shadow: var(--shadow);
      backdrop-filter: blur(14px);
      display: grid;
      gap: 8px;
    }

    .overview-tile span {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .overview-tile strong {
      font-size: 1.55rem;
      letter-spacing: -0.05em;
    }

    .overview-tile p {
      margin: 0;
      color: var(--muted);
      line-height: 1.45;
      font-size: 0.88rem;
    }

    .hero-panel strong {
      font-size: 2rem;
      letter-spacing: -0.04em;
    }

    .dashboard-grid, .report-shell {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 20px;
      margin-bottom: 20px;
    }

    .panel {
      padding: 22px;
    }

    .panel-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 16px;
    }

    .panel-header h2 {
      margin: 0;
      font-size: 1.1rem;
      letter-spacing: -0.02em;
    }

    .subtle {
      color: var(--muted);
      font-size: 0.92rem;
    }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }

    .form-grid.dense {
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }

    label {
      display: grid;
      gap: 7px;
      color: var(--muted);
      font-size: 0.88rem;
    }

    input, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: var(--panel-strong);
      padding: 12px 14px;
      color: var(--ink);
    }

    .upload-drop {
      padding: 18px;
      border: 1px dashed rgba(17, 17, 17, 0.24);
      border-radius: 18px;
      background: linear-gradient(135deg, rgba(187, 62, 3, 0.06), rgba(0, 95, 115, 0.06));
      cursor: pointer;
      margin-bottom: 16px;
    }

    .upload-drop strong {
      color: var(--ink);
      font-size: 1rem;
    }

    .upload-drop span {
      color: var(--muted);
      line-height: 1.5;
    }

    .checkbox-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }

    .command-strip {
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 12px;
      margin-bottom: 16px;
    }

    .command-card {
      padding: 14px 16px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background:
        linear-gradient(180deg, rgba(255, 255, 255, 0.68), rgba(255, 248, 242, 0.88)),
        linear-gradient(135deg, rgba(0, 95, 115, 0.08), rgba(187, 62, 3, 0.08));
      display: grid;
      gap: 8px;
    }

    .command-card span {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .command-card strong {
      font-size: 0.98rem;
      letter-spacing: -0.02em;
    }

    .checkbox-grid label {
      display: flex;
      align-items: center;
      gap: 8px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.45);
      color: var(--ink);
    }

    .button-row {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
    }

    .primary-button, .secondary-button, .ghost-button {
      border-radius: 999px;
      padding: 11px 16px;
      cursor: pointer;
      transition: transform 140ms ease, box-shadow 140ms ease, background 140ms ease;
    }

    .primary-button:hover, .secondary-button:hover, .ghost-button:hover, .history-item:hover {
      transform: translateY(-1px);
    }

    .primary-button {
      border: 0;
      color: white;
      background: linear-gradient(135deg, var(--accent), #ca6702);
      box-shadow: 0 12px 22px rgba(187, 62, 3, 0.22);
    }

    .secondary-button, .ghost-button, .history-item {
      border: 1px solid var(--line);
      background: var(--panel-strong);
      color: var(--ink);
    }

    .ghost-button {
      padding: 8px 12px;
    }

    .stack, .results-stack {
      display: grid;
      gap: 10px;
    }

    .model-chip, .history-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 14px 16px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.5);
    }

    .history-item {
      width: 100%;
      text-align: left;
      cursor: pointer;
    }

    .empty-state {
      padding: 16px;
      border-radius: 16px;
      border: 1px dashed var(--line);
      color: var(--muted);
      background: rgba(255, 255, 255, 0.35);
    }

    .metrics-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
    }

    .metric-card {
      padding: 14px 16px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: rgba(255, 255, 255, 0.5);
      display: grid;
      gap: 6px;
    }

    .hero-card strong, .metric-card strong {
      font-size: 1.05rem;
      letter-spacing: -0.02em;
    }

    .accent-card {
      background:
        linear-gradient(135deg, rgba(0, 95, 115, 0.16), rgba(187, 62, 3, 0.14)),
        rgba(255, 255, 255, 0.72);
    }

    .metric-card span {
      font-size: 0.82rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .result-card {
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background:
        linear-gradient(180deg, rgba(255, 255, 255, 0.66), rgba(255, 245, 235, 0.7)),
        rgba(255, 255, 255, 0.58);
    }

    .result-header {
      display: flex;
      justify-content: space-between;
      align-items: start;
      gap: 12px;
      margin-bottom: 12px;
    }

    .result-header h3 {
      margin: 0 0 4px;
      font-size: 1.1rem;
    }

    .result-header p {
      margin: 0;
      color: var(--muted);
    }

    .result-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }

    .result-grid div {
      display: grid;
      gap: 5px;
      padding: 10px 12px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.64);
      border: 1px solid rgba(17, 17, 17, 0.07);
    }

    .result-grid span {
      font-size: 0.74rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .result-badge {
      border-radius: 999px;
      padding: 8px 10px;
      font-size: 0.84rem;
      border: 1px solid currentColor;
    }

    .result-badge.warn {
      color: var(--warn);
      background: rgba(174, 32, 18, 0.08);
    }

    .result-badge.ok {
      color: var(--ok);
      background: rgba(56, 102, 65, 0.08);
    }

    .log-panel {
      min-height: 320px;
      overflow: auto;
      margin: 0;
      padding: 18px;
      border-radius: 18px;
      border: 1px solid rgba(17, 17, 17, 0.08);
      background:
        radial-gradient(circle at top left, rgba(0, 95, 115, 0.22), transparent 22%),
        linear-gradient(180deg, #14110f 0%, #1f1a17 100%);
      color: #f6f1eb;
      white-space: pre-wrap;
      line-height: 1.55;
      font-family: "IBM Plex Mono", "SFMono-Regular", "Menlo", monospace;
    }

    .insight-card {
      padding: 16px;
      border-radius: 18px;
      border: 1px solid var(--line);
      background: rgba(255, 255, 255, 0.5);
      display: grid;
      gap: 8px;
      min-height: 132px;
    }

    .insight-card span {
      color: var(--muted);
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }

    .insight-card strong {
      font-size: 1.4rem;
      letter-spacing: -0.04em;
    }

    .insight-card p {
      margin: 0;
      color: var(--muted);
      line-height: 1.45;
    }

    @media (max-width: 1100px) {
      .topbar, .hero, .dashboard-grid, .report-shell {
        grid-template-columns: 1fr;
      }

      .form-grid.dense, .metrics-grid, .result-grid, .checkbox-grid, .command-strip, .overview-rail {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }

    @media (max-width: 720px) {
      .app-shell {
        width: min(100vw - 18px, 100%);
        margin-top: 10px;
      }

      .hero-copy h1 {
        font-size: 2.4rem;
      }

      .form-grid, .form-grid.dense, .metrics-grid, .result-grid, .checkbox-grid, .command-strip, .overview-rail {
        grid-template-columns: 1fr;
      }
    }
  `;
  document.head.appendChild(style);
}

async function scanCapabilities(): Promise<void> {
  setStatus("Scanning capabilities");
  const capabilities = await detectWebCapabilities();
  renderCapabilities(capabilities);
  appendLog(`Capability scan complete for ${capabilities.browser.name} ${capabilities.browser.version}.`);
  setStatus("Ready");
}

async function runFromDashboard(): Promise<void> {
  try {
    const rawConfig = buildConfigFromUi();
    const merged = withBenchmarkDefaults(rawConfig);

    if (merged.modelList.length === 0) {
      throw new Error("Add at least one model URL or upload a local file before running.");
    }

    setStatus("Running benchmark");
    appendLog(
      `Starting run with ${merged.modelList.length} model(s), ${merged.workerCount} worker(s), backend priority ${merged.backendPriority.join(" -> ")}.`
    );

    const report = await benchmarkModels(merged);
    window.__LAST_BENCHMARK_REPORT__ = report;
    renderReport(report);
    writeHistory(report);
    renderHistory();
    renderInsights();
    appendLog(`Run ${report.runId} completed successfully.`);
    appendLog(JSON.stringify(report, null, 2));
    setStatus("Completed");
  } catch (error) {
    setStatus("Failed");
    appendLog(`Error: ${error instanceof Error ? error.message : String(error)}`);
  }
}

async function runBackendSweep(): Promise<void> {
  try {
    const rawConfig = buildConfigFromUi();
    const merged = withBenchmarkDefaults(rawConfig);
    const selectedBackends = merged.backendPriority;

    if (merged.modelList.length === 0) {
      throw new Error("Add at least one model URL or upload a local file before running a backend sweep.");
    }

    setStatus("Running backend sweep");
    appendLog(`Starting backend sweep across ${selectedBackends.join(", ")}.`);

    const reports: BenchmarkReport[] = [];
    for (const backend of selectedBackends) {
      const report = await benchmarkModels({
        ...merged,
        backendPriority: [backend]
      });
      reports.push(report);
      writeHistory(report);
      appendLog(`Sweep finished for ${backend.toUpperCase()} with index ${formatNumber(computeBenchmarkIndex(report), 0)}.`);
    }

    const best = [...reports].sort((a, b) => computeBenchmarkIndex(b) - computeBenchmarkIndex(a))[0];
    if (best) {
      const bestReport = cloneReport(best);
      window.__LAST_BENCHMARK_REPORT__ = bestReport;
      renderReport(bestReport);
      setRunMeta(
        `Backend sweep winner: ${bestReport.selectedBackend.toUpperCase()} with benchmark index ${formatNumber(computeBenchmarkIndex(bestReport), 0)}.`
      );
    }

    renderHistory();
    renderInsights();
    setStatus("Backend sweep complete");
  } catch (error) {
    setStatus("Sweep failed");
    appendLog(`Backend sweep error: ${error instanceof Error ? error.message : String(error)}`);
  }
}

async function runConcurrencyLadder(): Promise<void> {
  try {
    const rawConfig = buildConfigFromUi();
    const merged = withBenchmarkDefaults(rawConfig);

    if (merged.modelList.length === 0) {
      throw new Error("Add at least one model before running a concurrency ladder.");
    }

    const ladder = [1, 2, 4, 8].filter((value) => value <= Math.max(8, merged.workerCount * 2));
    setStatus("Running concurrency ladder");
    appendLog(`Starting concurrency ladder at levels ${ladder.join(", ")}.`);

    const reports: BenchmarkReport[] = [];
    for (const level of ladder) {
      const report = await benchmarkModels({
        ...merged,
        workerCount: Math.max(1, Math.min(level, 8)),
        concurrencyLevel: level,
        runTag: `${merged.runTag ?? "ladder"}-c${level}`
      });
      reports.push(report);
      writeHistory(report);
      const throughput = report.results.reduce((sum, result) => sum + result.metrics.throughputIps, 0);
      appendLog(`Concurrency ${level}: throughput ${formatNumber(throughput)} inf/s.`);
    }

    const winner = [...reports].sort((a, b) => computeBenchmarkIndex(b) - computeBenchmarkIndex(a))[0];
    if (winner) {
      const winnerClone = cloneReport(winner);
      window.__LAST_BENCHMARK_REPORT__ = winnerClone;
      renderReport(winnerClone);
      setRunMeta(
        `Concurrency ladder winner: level ${winnerClone.results[0]?.concurrencyLevel ?? "--"} on ${winnerClone.selectedBackend.toUpperCase()}.`
      );
    }

    renderHistory();
    renderInsights();
    setStatus("Concurrency ladder complete");
  } catch (error) {
    setStatus("Ladder failed");
    appendLog(`Concurrency ladder error: ${error instanceof Error ? error.message : String(error)}`);
  }
}

function wireEvents(): void {
  (document.getElementById("scenarioPreset") as HTMLSelectElement).onchange = (event) => {
    applyPreset((event.target as HTMLSelectElement).value);
  };

  (document.getElementById("modelUrl") as HTMLInputElement).addEventListener("input", () => {
    renderModelQueue();
    renderOverviewRail();
    saveControlState();
  });

  (document.getElementById("modelId") as HTMLInputElement).addEventListener("input", () => {
    renderModelQueue();
    renderOverviewRail();
    saveControlState();
  });

  (document.getElementById("modelVersion") as HTMLInputElement).addEventListener("input", () => {
    renderModelQueue();
    renderOverviewRail();
    saveControlState();
  });

  (document.getElementById("inputShape") as HTMLInputElement).addEventListener("input", () => {
    renderModelQueue();
    saveControlState();
  });

  (document.getElementById("inputDtype") as HTMLSelectElement).addEventListener("change", () => {
    renderModelQueue();
    saveControlState();
  });

  (document.getElementById("tfliteAssetBase") as HTMLInputElement).addEventListener("input", () => {
    syncTfliteAssetBase();
    renderOverviewRail();
    saveControlState();
  });

  (document.getElementById("fileUpload") as HTMLInputElement).addEventListener("change", (event) => {
    const input = event.target as HTMLInputElement;
    const files = Array.from(input.files ?? []);

    const nextModels = createUploadedModels(files);

    uploadedModels = [...uploadedModels, ...nextModels];
    input.value = "";
    renderModelQueue();
    renderOverviewRail();
    appendLog(`Queued ${nextModels.length} local model file(s) from device storage.`);
  });

  (document.getElementById("runBtn") as HTMLButtonElement).onclick = () => {
    void runFromDashboard();
  };

  (document.getElementById("sweepBtn") as HTMLButtonElement).onclick = () => {
    void runBackendSweep();
  };

  (document.getElementById("ladderBtn") as HTMLButtonElement).onclick = () => {
    void runConcurrencyLadder();
  };

  (document.getElementById("scanBtn") as HTMLButtonElement).onclick = () => {
    void scanCapabilities();
  };

  (document.getElementById("exportBtn") as HTMLButtonElement).onclick = () => {
    exportReport();
  };

  (document.getElementById("clearLogBtn") as HTMLButtonElement).onclick = () => {
    (document.getElementById("log") as HTMLPreElement).textContent = "";
    appendLog("Cleared telemetry log.");
  };

  for (const id of collectControlIds()) {
    const element = document.getElementById(id) as HTMLInputElement | HTMLSelectElement | null;
    if (!element || id === "modelUrl" || id === "modelId" || id === "modelVersion" || id === "inputShape" || id === "inputDtype" || id === "tfliteAssetBase") {
      continue;
    }

    element.addEventListener("change", () => {
      renderOverviewRail();
      saveControlState();
    });
  }
}

function mountDashboard(): void {
  installUi();
  const hasSavedState = Object.keys(readControlState()).length > 0;
  restoreControlState();
  ensureTfliteAssetBaseField();
  syncTfliteAssetBase();
  renderModelQueue();
  renderHistory();
  renderInsights();
  renderEmptyReportState();
  wireEvents();
  if (!hasSavedState) {
    applyPreset("balanced");
  }
  renderOverviewRail();
  appendLog("Dashboard initialized. Add a remote URL or upload local files to begin.");
  void scanCapabilities();
}

mountDashboard();

window.runBackBencherBenchmark = async (config: Partial<BenchmarkModelsArgs>): Promise<BenchmarkReport> => {
  const merged = withBenchmarkDefaults(config);
  const report = await benchmarkModels(merged);
  window.__LAST_BENCHMARK_REPORT__ = report;
  renderReport(report);
  writeHistory(report);
  renderHistory();
  renderInsights();
  return report;
};

if (window.BENCHMARK_CONFIG) {
  appendLog("Auto-run config detected. Executing benchmark.");
  void benchmarkModels(withBenchmarkDefaults(window.BENCHMARK_CONFIG))
    .then((report) => {
      window.__LAST_BENCHMARK_REPORT__ = report;
      renderReport(report);
      writeHistory(report);
      renderHistory();
      renderInsights();
      appendLog(`Auto-run ${report.runId} completed.`);
    })
    .catch((error) => {
      appendLog(`Auto-run failed: ${error instanceof Error ? error.message : String(error)}`);
      setStatus("Failed");
    });
}

void registerBackgroundSync();
