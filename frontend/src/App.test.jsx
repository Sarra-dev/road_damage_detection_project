import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App.jsx";

const model = { source: "registry", name: "road-damage-detector", alias: "champion", version: "1", test_mAP50: "0.3842" };
const health = { status: "ok", model_loaded: true, error: null, model };
const box = { x1: 20, y1: 10, x2: 120, y2: 60 };
const prediction = {
  image: { width: 200, height: 100 },
  detections: [
    { class_id: 3, class_name: "pothole", confidence: 0.9, box },
    { class_id: 0, class_name: "longitudinal_crack", confidence: 0.3, box },
    { class_id: 1, class_name: "transverse_crack", confidence: 0.1, box },
  ],
  counts: { pothole: 1, longitudinal_crack: 1, transverse_crack: 1 },
  inference_ms: 123.4,
  model,
  prediction_id: "abc123",
  image_check: {
    reference_loaded: true,
    out_of_range: 2,
    unusual: true,
    features: {
      brightness: { value: 30, p05: 99, p95: 158, status: "low" },
      contrast: { value: 60, p05: 40, p95: 86, status: "ok" },
      sharpness: { value: 3, p05: 7, p95: 40, status: "low" },
    },
  },
};

const reply = (status, body) => ({ ok: status < 400, status, json: async () => body });
const png = () => new File(["x"], "road.png", { type: "image/png" });
const choose = (file) => fireEvent.change(screen.getByLabelText("Choose an image"), { target: { files: [file] } });

let fetchMock;
beforeEach(() => {
  URL.createObjectURL = vi.fn(() => "blob:test");
  URL.revokeObjectURL = vi.fn();
  fetchMock = vi.fn(async (url) => (String(url).includes("/health") ? reply(200, health) : reply(200, prediction)));
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("shows no status badge while the API and the model are fine", async () => {
    render(<App />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(expect.stringContaining("/health"), expect.anything()));
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.queryByText(/Model ready/)).not.toBeInTheDocument();
  });

  it("warns when the API is running but the model is not loaded", async () => {
    fetchMock.mockImplementation(async () =>
      reply(200, { status: "degraded", model_loaded: false, error: "best.pt not found", model: {} }),
    );
    render(<App />);
    expect(await screen.findByText("API running, model not loaded")).toBeInTheDocument();
  });


  it("lists detections, asks the API for conf 0.05 and filters with the slider", async () => {
    render(<App />);
    choose(png());

    // default slider = 25%: pothole (90%) and longitudinal crack (30%) are shown, transverse (10%) is not
    expect(await screen.findByText("2 detections")).toBeInTheDocument();
    expect(screen.getAllByText("Pothole 90%").length).toBeGreaterThan(0);
    expect(screen.queryByText("Transverse crack 10%")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Transverse crack: correct" })).not.toBeInTheDocument();
    const predictCall = fetchMock.mock.calls.find(([url]) => String(url).includes("/predict"));
    expect(String(predictCall[0])).toContain("conf=0.05");

    fireEvent.change(screen.getByLabelText(/Minimum confidence/), { target: { value: "0.5" } });
    expect(screen.getByText("1 detection")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Minimum confidence/), { target: { value: "0.05" } });
    expect(screen.getByText("3 detections")).toBeInTheDocument();
    expect(screen.getByText("Test mAP50")).toBeInTheDocument();
  });

  it("compares the image with the training images", async () => {
    render(<App />);
    choose(png());
    expect(await screen.findByText("Image check")).toBeInTheDocument();
    expect(screen.getByText(/Unlike the training images/)).toBeInTheDocument();
    expect(screen.getByText("too dark")).toBeInTheDocument();
    expect(screen.getByText("blurry")).toBeInTheDocument();
  });

  it("shows the message of the API when the image is rejected", async () => {
    fetchMock.mockImplementation(async (url) =>
      String(url).includes("/health") ? reply(200, health) : reply(400, { detail: "The file is not a valid image." }),
    );
    render(<App />);
    choose(png());
    expect(await screen.findByRole("alert")).toHaveTextContent("The file is not a valid image.");
  });

  it("does not upload a file that is not an image", async () => {
    render(<App />);
    choose(new File(["hello"], "notes.txt", { type: "text/plain" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("image file");
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/predict"))).toBe(false);
  });

  it("sends feedback on a detection and on a missed damage", async () => {
    render(<App />);
    choose(png());
    await screen.findByText("2 detections");
    fireEvent.click(screen.getByRole("button", { name: "Pothole: correct" }));
    expect(await screen.findByText("✓ correct")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "+ Transverse crack" }));
    expect(await screen.findByText("Transverse crack: reported ✓")).toBeInTheDocument();

    const bodies = fetchMock.mock.calls
      .filter(([url]) => String(url).includes("/feedback"))
      .map(([, options]) => JSON.parse(options.body));
    expect(bodies).toEqual([
      { prediction_id: "abc123", verdict: "correct", detection_index: 0 },
      { prediction_id: "abc123", verdict: "missed", class_name: "transverse_crack" },
    ]);
  });

  it("switches to the Model & health page", async () => {
    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Model & health" }));
    expect(await screen.findByText("Service")).toBeInTheDocument();
  });

  it("says so when the API cannot be reached", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    render(<App />);
    await waitFor(() => expect(screen.getByText("API offline")).toBeInTheDocument());
  });
});
