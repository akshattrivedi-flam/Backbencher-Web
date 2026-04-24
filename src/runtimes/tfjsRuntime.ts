import { createTfjsInputs } from "../inputFactory";
import type { InferenceAdapter, RuntimeContext } from "../types";

interface TfLike {
  setBackend(name: string): Promise<boolean>;
  ready(): Promise<void>;
  io: {
    browserFiles(files: File[]): unknown;
  };
  dispose(tensor: unknown): void;
  loadGraphModel(url: string): Promise<{
    executeAsync(input: Record<string, unknown>): Promise<unknown>;
    inputs: Array<{ name: string; dtype: string; shape: ReadonlyArray<number | null> }>;
  }>;
  loadGraphModel(source: unknown): Promise<{
    executeAsync(input: Record<string, unknown>): Promise<unknown>;
    inputs: Array<{ name: string; dtype: string; shape: ReadonlyArray<number | null> }>;
  }>;
  zeros(shape: number[], dtype: "float32" | "int32" | "bool"): unknown;
}

const models = new Map<
  string,
  {
    executeAsync(input: Record<string, unknown>): Promise<unknown>;
    inputs: Array<{ name: string; dtype: string; shape: ReadonlyArray<number | null> }>;
  }
>();

export const tfjsRuntimeAdapter: InferenceAdapter = {
  name: "tfjs-runtime",
  supports: (format) => format === "tfjs",
  async init(context): Promise<void> {
    const tf = (await import("@tensorflow/tfjs")) as unknown as TfLike;

    if (context.backend === "webgpu") {
      await tf.setBackend("webgpu");
    } else if (context.backend === "webgl2") {
      await tf.setBackend("webgl");
    } else {
      await tf.setBackend("cpu");
    }

    await tf.ready();
    const localFiles = context.model.metadata?.localFiles;
    const source = localFiles && localFiles.length > 0 ? tf.io.browserFiles(localFiles) : context.model.sourceUrl;
    const graph = await tf.loadGraphModel(source);
    models.set(context.model.id, graph);
  },
  async infer(context): Promise<void> {
    const tf = (await import("@tensorflow/tfjs")) as unknown as TfLike;
    const model = models.get(context.model.id);
    if (!model) throw new Error(`TFJS model not initialized for ${context.model.id}`);

    const inputs = createTfjsInputs({
      inputs: model.inputs,
      inputSpecs: context.model.metadata?.inputSpecs,
      batchSize: context.batchSize,
      tf
    });
    const output = await model.executeAsync(inputs);
    Object.values(inputs).forEach((tensor) => tf.dispose(tensor));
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
    return;
  }
};
