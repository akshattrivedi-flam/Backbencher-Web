import type { LoadedModel, ModelSpec } from "./types";

async function computeSha256Hex(input: ArrayBuffer): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", input);
  const arr = new Uint8Array(digest);
  return Array.from(arr, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function validateSignedUrlExpiry(model: ModelSpec): void {
  if (!model.signedUrlExpiresAtIso) return;

  const expiresAt = Date.parse(model.signedUrlExpiresAtIso);
  if (Number.isNaN(expiresAt)) {
    throw new Error(`Invalid signedUrlExpiresAtIso for model ${model.id}`);
  }

  if (Date.now() > expiresAt) {
    throw new Error(`Signed URL expired for model ${model.id}`);
  }
}

export async function loadModel(model: ModelSpec): Promise<LoadedModel> {
  validateSignedUrlExpiry(model);

  let bytes: ArrayBuffer;
  if (model.metadata?.localFiles && model.metadata.localFiles.length > 0) {
    const primaryFile = model.metadata.localFiles.find((file) => file.name.toLowerCase().endsWith(".json")) ?? model.metadata.localFiles[0];
    bytes = await primaryFile.arrayBuffer();
  } else {
    const response = await fetch(model.url, { cache: "no-store", mode: "cors" });
    if (!response.ok) {
      throw new Error(`Model download failed: ${model.id} (${response.status})`);
    }
    bytes = await response.arrayBuffer();
  }

  if (model.checksumSha256) {
    const actual = await computeSha256Hex(bytes);
    if (actual.toLowerCase() !== model.checksumSha256.toLowerCase()) {
      throw new Error(`Checksum verification failed for ${model.id}`);
    }
  }

  return {
    id: model.id,
    version: model.version,
    format: model.format,
    bytes,
    sourceUrl: model.url,
    checksumSha256: model.checksumSha256,
    loadedAtIso: new Date().toISOString(),
    metadata: model.metadata
  };
}
