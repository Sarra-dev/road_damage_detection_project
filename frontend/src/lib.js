// Pure helpers (no React, no network): easy to unit-test.

export const MIN_CONF = 0.05; // the API is asked for everything above this; the slider then filters in the browser
export const DEFAULT_CONF = 0.25;
export const MAX_UPLOAD_MB = 10; // same limit as the API (MAX_UPLOAD_MB)

export const CLASS_INFO = {
  longitudinal_crack: { label: "Longitudinal crack", color: "#2563eb" },
  transverse_crack: { label: "Transverse crack", color: "#d97706" },
  alligator_crack: { label: "Alligator crack", color: "#dc2626" },
  pothole: { label: "Pothole", color: "#7c3aed" },
};

export function classInfo(name) {
  return CLASS_INFO[name] ?? { label: name.replace(/_/g, " "), color: "#64748b" };
}

export function filterDetections(detections, minConf) {
  return detections.filter((d) => d.confidence >= minConf);
}

/** [{name, count}] sorted by count (then by name). */
export function countByClass(detections) {
  const counts = {};
  for (const d of detections) counts[d.class_name] = (counts[d.class_name] ?? 0) + 1;
  return Object.entries(counts)
    .map(([name, count]) => ({ name, count }))
    .sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
}

const clampPercent = (v) => Math.min(100, Math.max(0, v));

/** Position of a box over the displayed image, in percent (so it scales with the image). */
export function boxStyle(box, image) {
  const left = clampPercent((box.x1 / image.width) * 100);
  const top = clampPercent((box.y1 / image.height) * 100);
  const right = clampPercent((box.x2 / image.width) * 100);
  const bottom = clampPercent((box.y2 / image.height) * 100);
  return { left: `${left}%`, top: `${top}%`, width: `${right - left}%`, height: `${bottom - top}%` };
}

/** Labels start at the box's left edge, or end at its right edge for boxes in the right half (so they stay on the image). */
export const labelAnchor = (box, image) => (box.x1 / image.width > 0.5 ? "right" : "left");

export const formatConfidence = (c) => `${Math.round(c * 100)}%`;

/** Client-side check before uploading. Returns an error message or null. */
export function validateFile(file) {
  if (!file.type.startsWith("image/")) return "Please choose an image file (JPEG, PNG or WebP).";
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) return `The image is larger than ${MAX_UPLOAD_MB} MB.`;
  return null;
}

/** Human-readable message for an API error (status 0 = the request never reached the server). */
export function apiErrorMessage(status, detail) {
  const text = typeof detail === "string" ? detail : "";
  if (status === 0) return "Cannot reach the API. Is the backend running?";
  if (status === 400 || status === 413) return text || "The image was rejected by the API.";
  if (status === 422) return "The request was not valid.";
  if (status === 503) return `The model is not loaded on the server.${text ? ` ${text}` : ""}`;
  if (status === 502 || status === 504) return "The API is not reachable right now.";
  return text || `Unexpected error (${status}).`;
}
