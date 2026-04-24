import { loadExternalScript } from "../externalScript";
import type { InferenceAdapter, RuntimeContext } from "../types";

interface TfLike {
  setBackend(name: string): Promise<boolean>;
  ready(): Promise<void>;
  zeros(shape: number[], dtype: "float32" | "int32" | "bool"): unknown;
  dispose(tensor: unknown): void;
}

interface TfliteModelLike {
  predict(input: unknown): Promise<unknown> | unknown;
}

interface TfliteGlobal {
  setWasmPath(path: string): void;
  loadTFLiteModel(url: string, options?: { numThreads?: number; enableProfiling?: boolean }): Promise<TfliteModelLike>;
}

const models = new Map<string, TfliteModelLike>();

function getTfliteAssetBase(): string {
  const customBase = (window as Window & { __BACKBENCHER_TFLITE_BASE__?: string }).__BACKBENCHER_TFLITE_BASE__;
  return customBase ?? import.meta.env.VITE_TFLITE_ASSET_BASE ?? "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.10/dist/";
}

function getTfliteGlobal(): TfliteGlobal {
  const globalValue = (window as Window & { tflite?: TfliteGlobal }).tflite;
  if (!globalValue) {
    throw new Error("TFLite runtime script loaded but window.tflite is unavailable.");
  }
  return globalValue;
}

export const tfliteRuntimeAdapter: InferenceAdapter = {
  name: "tflite-runtime",
  supports: (format) => format === "tflite",
  async init(context): Promise<void> {
    const assetBase = getTfliteAssetBase();
    await loadExternalScript(`${assetBase}tf-tflite.min.js`);
    const tf = (await import("@tensorflow/tfjs")) as unknown as TfLike;
    await tf.setBackend("cpu");
    await tf.ready();

    const tflite = getTfliteGlobal();
    tflite.setWasmPath(assetBase);

    const model = await tflite.loadTFLiteModel(context.model.sourceUrl, {
      numThreads: Math.max(1, Math.floor(navigator.hardwareConcurrency / 2))
    });
    models.set(context.model.id, model);
  },
  async infer(context): Promise<void> {
    const model = models.get(context.model.id);
    if (!model) {
      throw new Error(`TFLite model not initialized for ${context.model.id}`);
    }

    const inputSpec = context.model.metadata?.inputSpecs?.[0];
    if (!inputSpec) {
      throw new Error(
        `TFLite model ${context.model.id} requires metadata.inputSpecs[0] so the runtime can build a real input tensor.`
      );
    }

    const tf = (await import("@tensorflow/tfjs")) as unknown as TfLike;
    const input = tf.zeros(inputSpec.shape, inputSpec.dtype === "int32" || inputSpec.dtype === "bool" ? inputSpec.dtype : "float32");
    const output = await model.predict(input);
    tf.dispose(input);

    if (Array.isArray(output)) {
      output.forEach((tensor) => tf.dispose(tensor));
    } else if (output && typeof output === "object") {
      Object.values(output as Record<string, unknown>).forEach((tensor) => tf.dispose(tensor));
    } else {
      tf.dispose(output);
    }
  },
  async dispose(context): Promise<void> {
    models.delete(context.model.id);
  }
};
