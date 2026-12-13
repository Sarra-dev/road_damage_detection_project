import { apiErrorMessage } from "./lib.js";

// "/api" is forwarded to the FastAPI backend (Vite proxy in development, nginx in Docker).
const BASE = import.meta.env.VITE_API_BASE ?? "/api";

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(apiErrorMessage(0), 0);
  }
  if (!response.ok) {
    let detail;
    try {
      detail = (await response.json()).detail;
    } catch {
      /* the body was not JSON */
    }
    throw new ApiError(apiErrorMessage(response.status, detail), response.status);
  }
  return response.json();
}

export function predict(file, conf, signal) {
  const form = new FormData();
  form.append("file", file);
  return request(`/predict?conf=${conf}`, { method: "POST", body: form, signal });
}

export const getHealth = (signal) => request("/health", { signal });
export const getDrift = (signal) => request("/drift", { signal });

export const sendFeedback = (body) =>
  request("/feedback", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const getFeedbackSummary = (signal) => request("/feedback/summary", { signal });
