export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(
  url: string,
  options: RequestInit = {}
): Promise<T> {
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    let code: string | undefined;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        msg = body.detail;
      } else if (body?.detail && typeof body.detail === "object") {
        msg = body.detail.message || msg;
        code = body.detail.code;
      }
    } catch {
      // ignore non-json errors
    }
    throw new ApiError(msg, res.status, code);
  }
  return (await res.json()) as T;
}

export const api = {
  get: <T>(path: string, signal?: AbortSignal) =>
    requestJson<T>(path, { method: "GET", signal }),
  post: <T>(path: string, body: unknown, signal?: AbortSignal) =>
    requestJson<T>(path, {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
};
