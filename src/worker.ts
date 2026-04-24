import { createOrtFeeds } from "./inputFactory";
import type { WorkerJob, WorkerJobResult } from "./types";

interface OrtLike {
  InferenceSession: {
    create(buffer: Uint8Array, options?: Record<string, unknown>): Promise<OrtSessionLike>;
  };
  Tensor: new (type: string, data: unknown, dims: number[]) => unknown;
}

interface OrtSessionLike {
  inputMetadata: Array<{
    name: string;
    isTensor: boolean;
    type: string;
    shape: ReadonlyArray<number | string>;
  }>;
  run(feeds: Record<string, unknown>): Promise<Record<string, unknown>>;
  release?(): Promise<void>;
}

async function execute(job: WorkerJob): Promise<WorkerJobResult> {
  const ort = (await import("onnxruntime-web/wasm")) as unknown as OrtLike;
  const session = await ort.InferenceSession.create(job.modelBytes, {
    executionProviders: ["wasm"]
  });

  try {
    const samples: WorkerJobResult["samples"] = [];

    const runOnce = async (): Promise<void> => {
      const t0 = performance.now();
      const feeds = createOrtFeeds({
        metadata: session.inputMetadata,
        inputSpecs: job.inputSpecs,
        batchSize: job.batchSize,
        ort
      });
      await session.run(feeds);
      const t1 = performance.now();
      samples.push({ latencyMs: t1 - t0, timestampMs: t1 });
    };

    if (typeof job.durationMs === "number" && job.durationMs > 0) {
      const stopAt = performance.now() + job.durationMs;
      while (performance.now() < stopAt) {
        await runOnce();
      }
    } else {
      const iterations = Math.max(0, job.iterations ?? 0);
      for (let i = 0; i < iterations; i += 1) {
        await runOnce();
      }
    }

    return { samples };
  } finally {
    if (session.release) {
      await session.release();
    }
  }
}

self.onmessage = (event: MessageEvent<WorkerJob>): void => {
  void execute(event.data)
    .then((result) => {
      if (event.data.completionState) {
        const counter = new Int32Array(event.data.completionState);
        Atomics.add(counter, 0, 1);
        Atomics.notify(counter, 0, 1);
      }
      self.postMessage(result);
    })
    .catch((error: unknown) => {
      throw error instanceof Error ? error : new Error(String(error));
    });
};
