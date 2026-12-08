const API_ROOT = "/api/";

export async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(API_ROOT + path, { signal });
  if (!response.ok)
    throw new Error(`Unable to load ${path} (${response.status})`);
  return response.json();
}

export async function post<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(API_ROOT + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    const error: { detail?: string | { loc: string[]; msg: string }[] } =
      await response.json().catch(() => ({}));
    const message = Array.isArray(error.detail)
      ? error.detail
          .map((entry) => `${entry.loc?.slice(1).join(".")}: ${entry.msg}`)
          .join("; ")
      : error.detail;
    throw new Error(message || response.statusText);
  }
  return response.json();
}
