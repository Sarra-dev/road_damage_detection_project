import { render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import ModelHealth from "./ModelHealth.jsx";

const health = { status: "ok", model_loaded: true, error: null, model: { source: "file", path: "/app/models/champion/best.pt" } };
const drift = {
  reference_loaded: true,
  images_in_window: 60,
  window: 100,
  threshold: 0.3,
  drift_detected: true,
  mean_confidence: 0.45,
  share_no_detection: 0.67,
  features: {
    brightness: { window_mean: 32, reference_mean: 128.8, share_outside_reference: 0.8, drift: true },
    contrast: { window_mean: 60, reference_mean: 66.9, share_outside_reference: 0.1, drift: false },
    sharpness: { window_mean: 10, reference_mean: 18.3, share_outside_reference: 0.2, drift: false },
  },
};
const feedback = { total: 5, counts: { correct: 3, wrong: 1, missed: 1 }, precision: 0.75, per_class: {} };
const reply = (body) => ({ ok: true, status: 200, json: async () => body });

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) => {
      if (String(url).includes("/drift")) return reply(drift);
      if (String(url).includes("/feedback")) return reply(feedback);
      return reply(health);
    }),
  );
});
afterEach(() => vi.unstubAllGlobals());

describe("ModelHealth", () => {
  it("shows the service, the model, the drift and the prediction quality", async () => {
    render(<ModelHealth />);
    expect(await screen.findByText(/Drift detected/)).toBeInTheDocument();
    expect(screen.getByText("local file: /app/models/champion/best.pt")).toBeInTheDocument();
    expect(screen.getByText("80%")).toBeInTheDocument(); // brightness share outside
    expect(screen.getByText("45%")).toBeInTheDocument(); // mean confidence
    expect(screen.getByText("67%")).toBeInTheDocument(); // images with no detection
    expect(screen.getByText(/Grafana dashboard/)).toHaveAttribute("href", "http://localhost:3000");
    expect(screen.getByText("Estimated precision")).toBeInTheDocument();
    expect(screen.getByText("75%")).toBeInTheDocument(); // estimated precision
  });

  it("says when there is no drift", async () => {
    fetch.mockImplementation(async (url) =>
      reply(String(url).includes("/drift") ? { ...drift, drift_detected: false } : String(url).includes("/feedback") ? feedback : health),
    );
    render(<ModelHealth />);
    expect(await screen.findByText("No drift detected.")).toBeInTheDocument();
  });
});
