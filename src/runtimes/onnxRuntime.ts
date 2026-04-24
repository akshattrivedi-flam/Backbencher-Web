import { createOrtFeeds } from "../inputFactory";
import type { InferenceAdapter, RuntimeContext } from "../types";
import ortWasmSimdThreadedMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import ortWasmSimdThreadedWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import ortWasmSimdThreadedAsyncifyMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.mjs?url";
import ortWasmSimdThreadedAsyncifyWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.asyncify.wasm?url";

interface OrtLike {
  InferenceSession: {
    create(buffer: Uint8Array, options?: Record<string, unknown>): Promise<OrtSessionLike>;
  };
  Tensor: new (type: string, data: unknown, dims: number[]) => unknown;
  env?: {
    logLevel?: "verbose" | "info" | "warning" | "error" | "fatal";
    wasm?: {
      wasmPaths?: string | { mjs?: string; wasm?: string };
    };
  };
}

interface OrtSessionLike {
  inputNames: string[];
  inputMetadata: Array<{
    name: string;
    isTensor: boolean;
    type: string;
    shape: ReadonlyArray<number | string>;
  }>;
  run(feeds: Record<string, unknown>): Promise<Record<string, unknown>>;
  release?(): Promise<void>;
}

const sessions = new Map<string, OrtSessionLike>();

function configureOrtWasmPaths(ort: OrtLike, backend: RuntimeContext["backend"]): void {
  if (!ort.env) return;
  ort.env.logLevel = "error";
  if (!ort.env.wasm) ort.env.wasm = {};

  ort.env.wasm.wasmPaths =
    backend === "webgpu"
      ? {
          mjs: ortWasmSimdThreadedAsyncifyMjsUrl,
          wasm: ortWasmSimdThreadedAsyncifyWasmUrl
        }
      : {
          mjs: ortWasmSimdThreadedMjsUrl,
          wasm: ortWasmSimdThreadedWasmUrl
        };
}

async function loadOrtModule(backend: RuntimeContext["backend"]): Promise<OrtLike> {
  if (backend === "webgpu") {
    const ort = (await import("onnxruntime-web/webgpu")) as unknown as OrtLike;
    configureOrtWasmPaths(ort, backend);
    return ort;
  }

  if (backend === "webgl2") {
    return (await import("onnxruntime-web/webgl")) as unknown as OrtLike;
  }

  const ort = (await import("onnxruntime-web/wasm")) as unknown as OrtLike;
  configureOrtWasmPaths(ort, backend);
  return ort;
}

function backendToOrtExecutionProviders(backend: RuntimeContext["backend"]): string[] {
  if (backend === "webgpu") return ["webgpu"];
  if (backend === "webgl2") return ["webgl"];
  return ["wasm"];
}

export const onnxRuntimeAdapter: InferenceAdapter = {
  name: "onnxruntime-web",
  supports: (format) => format === "onnx",
  async init(context): Promise<void> {
    const ort = await loadOrtModule(context.backend);
    const options = {
      executionProviders: backendToOrtExecutionProviders(context.backend)
    };
    const session = await ort.InferenceSession.create(new Uint8Array(context.model.bytes), options);
    sessions.set(context.model.id, session);
  },
  async infer(context): Promise<void> {
    const session = sessions.get(context.model.id);
    if (!session) throw new Error(`ORT session not initialized for ${context.model.id}`);

    const ort = await loadOrtModule(context.backend);
    const feeds = createOrtFeeds({
      metadata: session.inputMetadata,
      inputSpecs: context.model.metadata?.inputSpecs,
      batchSize: context.batchSize,
      ort
    });
    await session.run(feeds);
  },
  async dispose(context): Promise<void> {
    const session = sessions.get(context.model.id);
    sessions.delete(context.model.id);
    if (session?.release) await session.release();
  }
};
