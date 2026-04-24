import type { BrowserInfo, DeviceCapabilities } from "./types";

interface NavigatorExtended extends Navigator {
  deviceMemory?: number;
}

function parseBrowser(userAgent: string): BrowserInfo {
  const candidates: Array<{ name: string; regex: RegExp }> = [
    { name: "Edge", regex: /Edg\/(\d+[.\d]*)/ },
    { name: "Chrome", regex: /Chrome\/(\d+[.\d]*)/ },
    { name: "Firefox", regex: /Firefox\/(\d+[.\d]*)/ },
    { name: "Safari", regex: /Version\/(\d+[.\d]*).*Safari/ }
  ];

  let browserName = "Unknown";
  let version = "0";

  for (const entry of candidates) {
    const match = userAgent.match(entry.regex);
    if (match) {
      browserName = entry.name;
      version = match[1];
      break;
    }
  }

  let os = "Unknown";
  if (/Android/i.test(userAgent)) os = "Android";
  else if (/iPhone|iPad|iPod/i.test(userAgent)) os = "iOS";
  else if (/Windows/i.test(userAgent)) os = "Windows";
  else if (/Mac OS X/i.test(userAgent)) os = "macOS";
  else if (/Linux/i.test(userAgent)) os = "Linux";

  return {
    name: browserName,
    version,
    userAgent,
    os
  };
}

function getWebGlRenderer(): string | undefined {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2") ?? canvas.getContext("webgl");
  if (!gl) return undefined;

  const debugInfo = gl.getExtension("WEBGL_debug_renderer_info") as {
    UNMASKED_RENDERER_WEBGL?: number;
  } | null;

  if (!debugInfo?.UNMASKED_RENDERER_WEBGL) return undefined;
  return gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) as string;
}

async function hasWasmSimd(): Promise<boolean> {
  const simdWasm = new Uint8Array([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
    0x03, 0x02, 0x01, 0x00,
    0x0a, 0x0a, 0x01, 0x08, 0x00, 0xfd, 0x0c, 0x00, 0x0b
  ]);

  try {
    return WebAssembly.validate(simdWasm);
  } catch {
    return false;
  }
}

export async function detectWebCapabilities(): Promise<DeviceCapabilities> {
  const nav = navigator as NavigatorExtended;
  const browser = parseBrowser(navigator.userAgent);

  const webgpu = "gpu" in navigator;
  const webgl2 = !!document.createElement("canvas").getContext("webgl2");
  const wasm = typeof WebAssembly !== "undefined";

  return {
    browser,
    webgpu,
    webgl2,
    wasm,
    wasmSIMD: wasm ? await hasWasmSimd() : false,
    sharedArrayBuffer: typeof SharedArrayBuffer !== "undefined",
    hardwareConcurrency: navigator.hardwareConcurrency || 1,
    deviceMemoryGB: nav.deviceMemory,
    gpuRenderer: getWebGlRenderer()
  };
}
