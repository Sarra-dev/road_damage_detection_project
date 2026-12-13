import { useCallback, useEffect, useState } from "react";

import { getDrift, getHealth } from "./api.js";
import { TOOL_LINKS, driftRows, formatPercent } from "./lib.js";

const REFRESH_MS = 10000;

function modelText(model) {
  if (!model?.source) return "unknown";
  if (model.source === "registry") return `${model.name}@${model.alias} v${model.version}${model.run_name ? ` (${model.run_name})` : ""}`;
  return `local file: ${model.path}`;
}

// One page with the state of the service, the model and the data drift (reads /health and /drift every 10 s)
export default function ModelHealth() {
  const [health, setHealth] = useState(null);
  const [drift, setDrift] = useState(null);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    try {
      const [h, d] = await Promise.all([getHealth(), getDrift()]);
      setHealth(h);
      setDrift(d);
      setError(null);
    } catch (e) {
      setError(e.message);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, REFRESH_MS);
    return () => clearInterval(id);
  }, [load]);

  if (error && !health) return <p className="error" role="alert">{error}</p>;
  if (!health || !drift) return <p className="muted">Loading…</p>;

  const scores = health.model ?? {};
  return (
    <div className="health-grid">
      <div className="card">
        <h2>Service</h2>
        <dl className="details">
          <dt>API</dt>
          <dd>
            <span className={`dot inline ${health.status === "ok" ? "ok" : "bad"}`} aria-hidden="true" />
            {health.status}
          </dd>
          <dt>Model loaded</dt>
          <dd>{health.model_loaded ? "yes" : `no (${health.error})`}</dd>
          <dt>Model</dt>
          <dd>{modelText(health.model)}</dd>
          {scores.test_mAP50 && (
            <>
              <dt>Test mAP50</dt>
              <dd>{Number(scores.test_mAP50).toFixed(3)}</dd>
            </>
          )}
          {scores["test_mAP50-95"] && (
            <>
              <dt>Test mAP50-95</dt>
              <dd>{Number(scores["test_mAP50-95"]).toFixed(3)}</dd>
            </>
          )}
        </dl>
      </div>

      <div className="card">
        <h2>Data drift</h2>
        <p className={`verdict ${drift.drift_detected ? "verdict-alert" : "verdict-ok"}`}>
          {drift.drift_detected ? "Drift detected: recent images differ from the training set." : "No drift detected."}
        </p>
        <p className="hint">
          Last {drift.images_in_window} images (window {drift.window}). Share outside the training range: normal ≈ 10%,
          alert above {formatPercent(drift.threshold)}.
        </p>
        <ul className="bars">
          {driftRows(drift).map((row) => (
            <li key={row.name}>
              <span className="bar-label">{row.label}</span>
              <span className="bar" aria-hidden="true">
                <span className={`bar-fill${row.drift ? " drifting" : ""}`} style={{ width: formatPercent(row.share ?? 0) }} />
              </span>
              <span className="bar-value">{formatPercent(row.share)}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="card">
        <h2>Prediction quality</h2>
        <dl className="details">
          <dt>Mean confidence</dt>
          <dd>{formatPercent(drift.mean_confidence)}</dd>
          <dt>Images with no detection</dt>
          <dd>{formatPercent(drift.share_no_detection)}</dd>
        </dl>
        <p className="hint">No labels in production: a drop in confidence or more images with no detection is a sign the model struggles.</p>
      </div>

      <div className="card">
        <h2>Tools</h2>
        <ul className="links">
          {TOOL_LINKS.map((l) => (
            <li key={l.label}>
              <a href={l.url} target="_blank" rel="noreferrer">
                {l.label} ↗
              </a>
            </li>
          ))}
        </ul>
        <button type="button" className="button secondary" onClick={load}>
          Refresh now
        </button>
      </div>
    </div>
  );
}
