import { defineConfig } from "vite";

export default defineConfig({
  server: {
    host: true,
    port: 5173
  },
  worker: {
    format: "es"
  },
  build: {
    target: "es2022",
    sourcemap: true,
    rollupOptions: {
      output: {
        manualChunks: {
          ort: ["onnxruntime-web/webgpu", "onnxruntime-web/wasm"],
          tfjs: ["@tensorflow/tfjs"]
        }
      }
    }
  }
});
