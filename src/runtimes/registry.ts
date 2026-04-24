import { onnxRuntimeAdapter } from "./onnxRuntime";
import { tfjsRuntimeAdapter } from "./tfjsRuntime";
import { tfliteRuntimeAdapter } from "./tfliteRuntime";
import type { InferenceAdapter, LoadedModel } from "../types";

const adapters: InferenceAdapter[] = [onnxRuntimeAdapter, tfjsRuntimeAdapter, tfliteRuntimeAdapter];

export function resolveAdapter(model: LoadedModel, preferred?: InferenceAdapter): InferenceAdapter {
  if (preferred) return preferred;

  const adapter = adapters.find((candidate) => candidate.supports(model.format));
  if (!adapter) {
    throw new Error(`No adapter for model format: ${model.format}`);
  }
  return adapter;
}
