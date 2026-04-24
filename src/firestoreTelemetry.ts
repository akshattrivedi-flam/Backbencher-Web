import { initializeApp, type FirebaseApp, type FirebaseOptions } from "firebase/app";
import { addDoc, collection, getFirestore } from "firebase/firestore";
import type { BenchmarkResult, TelemetryClient } from "./types";

export interface FirestoreTelemetryOptions {
  firebaseConfig: FirebaseOptions;
  collectionName?: string;
}

export function createFirestoreTelemetryClient(options: FirestoreTelemetryOptions): TelemetryClient {
  const app: FirebaseApp = initializeApp(options.firebaseConfig, `bench-${Math.random().toString(16).slice(2)}`);
  const db = getFirestore(app);
  const collectionName = options.collectionName ?? "benchmarkResults";

  return {
    async uploadMany(results: BenchmarkResult[]): Promise<void> {
      await Promise.all(results.map((result) => addDoc(collection(db, collectionName), result)));
    }
  };
}
