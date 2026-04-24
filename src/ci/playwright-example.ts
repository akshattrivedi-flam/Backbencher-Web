async function main(): Promise<void> {
  const moduleName = "playwright";
  const pw = (await import(moduleName)) as unknown as {
    chromium: { launch(args: { headless: boolean }): Promise<any> };
  };
  const { chromium } = pw;
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage();

  await page.goto("http://127.0.0.1:5173", { waitUntil: "networkidle" });

  const json = await page.evaluate(async () => {
    if (!window.runBackBencherBenchmark) throw new Error("benchmark hook not found");

    const report = await window.runBackBencherBenchmark({
      modelList: [
        {
          id: "resnet50",
          version: "1.0.0",
          url: "https://cdn.example.com/resnet50.onnx",
          format: "onnx",
          checksumSha256: "replace_me"
        }
      ],
      buildVersion: "ci-build",
      backendPriority: ["webgpu", "webgl2", "wasm-simd", "wasm"],
      measuredRuns: 30,
      warmupRuns: 10,
      useWorkers: true,
      workerCount: 2,
      concurrencyLevel: 2,
      batchSize: 1,
      uploadTelemetry: false
    });

    return JSON.stringify(report);
  });

  console.log(json);
  await browser.close();
}

void main();
