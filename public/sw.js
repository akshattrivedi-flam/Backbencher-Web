self.addEventListener("install", () => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("sync", () => {
  // Queue flush is handled in-page because telemetry queue is persisted in localStorage.
});
