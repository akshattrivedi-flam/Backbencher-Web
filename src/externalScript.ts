const scriptPromises = new Map<string, Promise<void>>();

export function loadExternalScript(url: string): Promise<void> {
  const existing = scriptPromises.get(url);
  if (existing) {
    return existing;
  }

  const promise = new Promise<void>((resolve, reject) => {
    const script = document.createElement("script");
    script.src = url;
    script.async = true;
    script.onload = () => resolve();
    script.onerror = () => reject(new Error(`Failed to load external script: ${url}`));
    document.head.appendChild(script);
  });

  scriptPromises.set(url, promise);
  return promise;
}
