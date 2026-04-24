import type { BackendType, DeviceCapabilities } from "./types";

export interface BackendSelection {
  backend: BackendType;
  fallbackEvents: string[];
}

export function selectBackend(priority: BackendType[], caps: DeviceCapabilities): BackendSelection {
  const fallbackEvents: string[] = [];

  for (const candidate of priority) {
    if (candidate === "webgpu") {
      if (caps.webgpu) return { backend: "webgpu", fallbackEvents };
      fallbackEvents.push("webgpu_unavailable");
      continue;
    }

    if (candidate === "webgl2") {
      if (caps.webgl2) return { backend: "webgl2", fallbackEvents };
      fallbackEvents.push("webgl2_unavailable");
      continue;
    }

    if (candidate === "wasm-simd") {
      if (caps.wasm && caps.wasmSIMD) return { backend: "wasm-simd", fallbackEvents };
      fallbackEvents.push("wasm_simd_unavailable");
      continue;
    }

    if (candidate === "wasm") {
      if (caps.wasm) return { backend: "wasm", fallbackEvents };
      fallbackEvents.push("wasm_unavailable");
    }
  }

  throw new Error("No backend available from backendPriority list.");
}
