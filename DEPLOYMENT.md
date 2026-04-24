# Deployment Notes

This benchmark app is ready to deploy on Vercel for real ONNX, TFJS, and TFLite benchmarking in the browser.

## Runtime support

- `onnx`
  Uses real `onnxruntime-web` execution.
  Supported backends in this build: `webgpu`, `wasm`, `wasm-simd`.

- `tfjs`
  Uses real `@tensorflow/tfjs` graph execution.
  Supported backends in this build: `webgpu`, `webgl2`.

- `tflite`
  Uses real `@tensorflow/tfjs-tflite` browser runtime loaded at runtime.
  Default asset source is jsDelivr unless overridden.

## Vercel deployment

- `vercel.json` is included and configures:
  - `Cross-Origin-Opener-Policy: same-origin`
  - `Cross-Origin-Embedder-Policy: credentialless`
  - immutable caching for hashed assets
  - service worker revalidation
  - a strict baseline CSP that still allows the default TFLite CDN path

- Vercel project settings:
  - Framework Preset: `Vite`
  - Build Command: `npm run build`
  - Output Directory: `dist`

## TFLite asset hosting

For tighter control and stricter CSP, self-host the TFLite assets instead of using the default CDN.

Expected files under your chosen base path:

- `tf-tflite.min.js`
- wasm assets referenced by that script

Preferred production path on Vercel:

1. Upload the TFLite runtime assets under a controlled path such as `/public/tflite/`
2. Set the Vercel environment variable `VITE_TFLITE_ASSET_BASE=/tflite/`

At runtime, you can also set:

```html
<script>
  window.__BACKBENCHER_TFLITE_BASE__ = "https://your-origin.example.com/tflite/";
</script>
```

The dashboard also exposes the same value in the `TFLite Asset Base` field for operator override.

## CSP guidance

If you self-host TFLite assets and model files from controlled origins, the included Vercel config is already close to the target posture. A good starting point is:

```text
default-src 'self';
script-src 'self';
style-src 'self' 'unsafe-inline';
img-src 'self' data: blob:;
font-src 'self' data:;
connect-src 'self' https://your-model-origin.example.com;
worker-src 'self' blob:;
child-src 'self' blob:;
object-src 'none';
base-uri 'self';
frame-ancestors 'none';
```

If you keep the default CDN TFLite setup, the included Vercel config already allows:

```text
script-src 'self' https://cdn.jsdelivr.net;
connect-src 'self' https://cdn.jsdelivr.net https://your-model-origin.example.com;
```

## Operational notes

- Uploaded local TFJS models should include the `.json` graph plus referenced `.bin` shard files in the same upload selection.
- TFLite models need a real input shape override when model metadata is ambiguous.
- ONNX worker mode is only used for real WASM-based ONNX execution.
- Large bundle warnings are currently expected because TFJS and ONNX runtime assets are substantial.
- For the cleanest Vercel production posture, prefer self-hosting TFLite assets and model files instead of relying on external CDNs.

## Pre-deploy checklist

1. Confirm model hosting origins and CORS policy.
2. Decide whether TFLite assets are self-hosted or CDN-backed.
3. If self-hosting TFLite, set `VITE_TFLITE_ASSET_BASE`.
4. Set production `buildVersion` and `runTag` conventions.
5. Test one ONNX, one TFJS, and one TFLite model on the Vercel deployment URL.
6. Validate CSP, COOP, and COEP in the browser console after deployment.
