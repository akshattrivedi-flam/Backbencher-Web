import type { BenchmarkResult, TelemetryClient } from "./types";

const DEFAULT_QUEUE_KEY = "backbencher.telemetry.queue.v1";

interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

function getStorage(): StorageLike | undefined {
  if (typeof localStorage === "undefined") return undefined;
  return localStorage;
}

function readQueue(storage: StorageLike, key: string): BenchmarkResult[] {
  const raw = storage.getItem(key);
  if (!raw) return [];
  try {
    return JSON.parse(raw) as BenchmarkResult[];
  } catch {
    return [];
  }
}

function writeQueue(storage: StorageLike, key: string, queue: BenchmarkResult[]): void {
  storage.setItem(key, JSON.stringify(queue));
}

export function createQueuedTelemetryClient(base: TelemetryClient, queueKey = DEFAULT_QUEUE_KEY): TelemetryClient {
  const storage = getStorage();

  async function flushQueued(): Promise<void> {
    if (!storage) return;
    if (typeof navigator !== "undefined" && !navigator.onLine) return;

    const existing = readQueue(storage, queueKey);
    if (existing.length === 0) return;

    await base.uploadMany(existing);
    storage.removeItem(queueKey);
  }

  if (typeof window !== "undefined") {
    window.addEventListener("online", () => {
      void flushQueued();
    });
  }

  return {
    async uploadMany(results: BenchmarkResult[]): Promise<void> {
      try {
        await flushQueued();
        await base.uploadMany(results);
      } catch (error) {
        if (!storage) throw error;
        const existing = readQueue(storage, queueKey);
        writeQueue(storage, queueKey, [...existing, ...results]);
      }
    }
  };
}

export function createNoopTelemetryClient(): TelemetryClient {
  return {
    async uploadMany(): Promise<void> {
      return;
    }
  };
}

export async function registerBackgroundSync(): Promise<void> {
  if (typeof navigator === "undefined" || !("serviceWorker" in navigator)) return;

  const reg = await navigator.serviceWorker.register("/sw.js");
  if ("sync" in reg) {
    try {
      await (reg as ServiceWorkerRegistration & { sync: { register(tag: string): Promise<void> } }).sync.register(
        "benchmark-telemetry-sync"
      );
    } catch {
      return;
    }
  }
}
