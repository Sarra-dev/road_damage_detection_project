import { describe, expect, it } from "vitest";

import {
  apiErrorMessage,
  boxStyle,
  countByClass,
  filterDetections,
  formatConfidence,
  imageCheckRows,
  imageCheckVerdict,
  labelAnchor,
  validateFile,
} from "./lib.js";

const det = (class_name, confidence) => ({ class_name, confidence });

describe("detections", () => {
  const list = [det("pothole", 0.9), det("pothole", 0.3), det("transverse_crack", 0.5), det("alligator_crack", 0.1)];

  it("filters by minimum confidence (inclusive)", () => {
    expect(filterDetections(list, 0.3).map((d) => d.confidence)).toEqual([0.9, 0.3, 0.5]);
    expect(filterDetections(list, 0.95)).toEqual([]);
  });

  it("counts per class, most frequent first", () => {
    expect(countByClass(list)).toEqual([
      { name: "pothole", count: 2 },
      { name: "alligator_crack", count: 1 },
      { name: "transverse_crack", count: 1 },
    ]);
  });
});

describe("boxStyle", () => {
  const image = { width: 200, height: 100 };

  it("converts pixels to percent of the image", () => {
    expect(boxStyle({ x1: 20, y1: 10, x2: 120, y2: 60 }, image)).toEqual({
      left: "10%", top: "10%", width: "50%", height: "50%",
    });
  });

  it("keeps boxes that stick out of the image inside it", () => {
    expect(boxStyle({ x1: -10, y1: -5, x2: 250, y2: 120 }, image)).toEqual({
      left: "0%", top: "0%", width: "100%", height: "100%",
    });
  });
});

describe("labelAnchor", () => {
  const image = { width: 200, height: 100 };

  it("anchors the label left for boxes in the left half and right for the right half", () => {
    expect(labelAnchor({ x1: 20 }, image)).toBe("left");
    expect(labelAnchor({ x1: 150 }, image)).toBe("right");
  });
});

describe("misc", () => {
  it("formats confidence as a rounded percentage", () => {
    expect(formatConfidence(0.3036)).toBe("30%");
    expect(formatConfidence(0.995)).toBe("100%");
  });

  it("validates the chosen file", () => {
    expect(validateFile({ type: "text/plain", size: 10 })).toMatch(/image file/);
    expect(validateFile({ type: "image/png", size: 11 * 1024 * 1024 })).toMatch(/larger than 10 MB/);
    expect(validateFile({ type: "image/jpeg", size: 1024 })).toBeNull();
  });

  it("explains API errors", () => {
    expect(apiErrorMessage(0)).toMatch(/Cannot reach/);
    expect(apiErrorMessage(400, "The file is not a valid image.")).toBe("The file is not a valid image.");
    expect(apiErrorMessage(503, "Model not loaded: x")).toMatch(/not loaded/);
    expect(apiErrorMessage(500)).toMatch(/Unexpected error \(500\)/);
  });
});

describe("image check", () => {
  const check = (statuses) => ({
    reference_loaded: true,
    out_of_range: Object.values(statuses).filter((s) => s !== "ok").length,
    features: Object.fromEntries(Object.entries(statuses).map(([k, status]) => [k, { status }])),
  });

  it("explains each feature in plain words", () => {
    const rows = imageCheckRows(check({ brightness: "low", contrast: "ok", sharpness: "low" }));
    expect(rows.map((r) => r.text)).toEqual(["too dark", "in range", "blurry"]);
  });

  it("gives a verdict from the number of features out of range", () => {
    expect(imageCheckVerdict(check({ brightness: "ok", contrast: "ok", sharpness: "ok" })).level).toBe("ok");
    expect(imageCheckVerdict(check({ brightness: "low", contrast: "ok", sharpness: "ok" })).level).toBe("warn");
    expect(imageCheckVerdict(check({ brightness: "low", contrast: "ok", sharpness: "low" })).level).toBe("alert");
  });
});
