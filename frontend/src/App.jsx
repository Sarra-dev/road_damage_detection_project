import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import ModelHealth from "./ModelHealth.jsx";
import { getHealth, predict, sendFeedback } from "./api.js";
import {
  CLASS_INFO,
  DEFAULT_CONF,
  MIN_CONF,
  boxStyle,
  classInfo,
  countByClass,
  filterDetections,
  formatConfidence,
  imageCheckRows,
  imageCheckVerdict,
  labelAnchor,
  validateFile,
} from "./lib.js";

// Only shown when something is wrong; nothing is displayed while the API and the model are fine.
function StatusPill({ health }) {
  const text = {
    offline: "API offline",
    degraded: "API running, model not loaded",
  }[health.state];
  if (!text) return null;
  return (
    <span className={`pill pill-${health.state}`} role="status">
      <span className="dot" aria-hidden="true" />
      {text}
    </span>
  );
}

// ✓ / ✗ next to a detection; once given, the answer is shown instead of the buttons
function FeedbackButtons({ given, label, onGive }) {
  if (given) return <span className={`fb-given fb-${given}`}>{given === "correct" ? "✓ correct" : "✗ wrong"}</span>;
  return (
    <span className="fb">
      <button type="button" className="fb-btn" onClick={() => onGive("correct")} aria-label={`${label}: correct`}>
        ✓
      </button>
      <button type="button" className="fb-btn" onClick={() => onGive("wrong")} aria-label={`${label}: wrong`}>
        ✗
      </button>
    </span>
  );
}

// This image compared with the training images (brightness, contrast, sharpness)
function ImageCheck({ check }) {
  const verdict = imageCheckVerdict(check);
  return (
    <div className="card">
      <h2>Image check</h2>
      <p className={`verdict verdict-${verdict.level}`}>{verdict.text}</p>
      <ul className="check-list">
        {imageCheckRows(check).map((row) => (
          <li key={row.name}>
            <span className={`check-icon check-${row.status}`} aria-hidden="true">
              {row.status === "ok" ? "✓" : "!"}
            </span>
            <span className="grow">{row.label}</span>
            <span className={row.status === "ok" ? "muted" : "check-text-out"}>{row.text}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function modelLabel(model) {
  if (!model || !model.source) return "unknown";
  if (model.source === "registry") return `${model.name}@${model.alias} v${model.version}`;
  return "local weights file";
}

export default function App() {
  const [health, setHealth] = useState({ state: "checking", model: null });
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [minConf, setMinConf] = useState(DEFAULT_CONF);
  const [hovered, setHovered] = useState(null);
  const [dragging, setDragging] = useState(false);
  const [page, setPage] = useState("detector");
  const [feedback, setFeedback] = useState({}); // key -> "correct" | "wrong" | "missed" (for the current result)
  const [feedbackError, setFeedbackError] = useState(null);
  const abortRef = useRef(null);
  const urlRef = useRef(null);

  const checkHealth = useCallback(async () => {
    try {
      const body = await getHealth();
      setHealth({ state: body.model_loaded ? "ready" : "degraded", model: body.model, error: body.error });
    } catch {
      setHealth({ state: "offline", model: null });
    }
  }, []);

  useEffect(() => {
    checkHealth();
    return () => {
      abortRef.current?.abort();
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    };
  }, [checkHealth]);

  const analyze = useCallback(
    async (file) => {
      const problem = validateFile(file);
      if (problem) {
        setError(problem);
        return;
      }
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
      urlRef.current = URL.createObjectURL(file);
      setPreview({ url: urlRef.current, name: file.name });
      setError(null);
      setResult(null);
      setHovered(null);
      setFeedback({});
      setFeedbackError(null);
      setLoading(true);
      try {
        // ask for everything above MIN_CONF once; the slider then filters in the browser
        const data = await predict(file, MIN_CONF, controller.signal);
        if (abortRef.current === controller) setResult(data);
      } catch (e) {
        if (e.name === "AbortError") return;
        setError(e.message);
        checkHealth();
      } finally {
        if (abortRef.current === controller) setLoading(false);
      }
    },
    [checkHealth],
  );

  const onPick = (event) => {
    const file = event.target.files?.[0];
    event.target.value = ""; // allow choosing the same file again
    if (file) analyze(file);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) analyze(file);
  };

  // key: "d<index in result.detections>" for a detection, "m<class>" for a missed damage
  const giveFeedback = async (key, body) => {
    try {
      await sendFeedback({ prediction_id: result.prediction_id, ...body });
      setFeedback((f) => ({ ...f, [key]: body.verdict }));
      setFeedbackError(null);
    } catch (e) {
      setFeedbackError(e.message);
    }
  };

  const visible = useMemo(() => (result ? filterDetections(result.detections, minConf) : []), [result, minConf]);
  const counts = useMemo(() => countByClass(visible), [visible]);
  const testScore = result?.model?.test_mAP50;

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>Road Damage Detector</h1>
          <p className="subtitle">Upload a road photo to find cracks and potholes.</p>
        </div>
        <StatusPill health={health} />
      </header>

      <nav className="tabs" aria-label="Pages">
        <button type="button" className={page === "detector" ? "tab active" : "tab"} onClick={() => setPage("detector")}>
          Detector
        </button>
        <button type="button" className={page === "health" ? "tab active" : "tab"} onClick={() => setPage("health")}>
          Model &amp; health
        </button>
      </nav>

      {page === "health" && <ModelHealth />}

      <main className="layout" hidden={page !== "detector"}>
        <section className="stage-panel" aria-label="Image">
          {preview ? (
            <div className="stage-image">
              <img src={preview.url} alt={`Uploaded road photo ${preview.name}`} />
              {result && (
                <div className="boxes">
                  {visible.map((d, i) => {
                    const { label, color } = classInfo(d.class_name);
                    return (
                      <div
                        key={i}
                        className={`box${hovered === i ? " active" : ""}`}
                        style={{ ...boxStyle(d.box, result.image), borderColor: color }}
                        onMouseEnter={() => setHovered(i)}
                        onMouseLeave={() => setHovered(null)}
                      >
                        <span className={`tag ${labelAnchor(d.box, result.image)}`} style={{ background: color }}>
                          {label} {formatConfidence(d.confidence)}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
              {loading && (
                <div className="overlay" role="status">
                  <span className="spinner" aria-hidden="true" /> Analyzing…
                </div>
              )}
            </div>
          ) : (
            <label
              className={`dropzone${dragging ? " dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              <span className="dropzone-icon" aria-hidden="true">🛣️</span>
              <strong>Drop a road photo here</strong>
              <span>or use the button below (JPEG, PNG or WebP, up to 10 MB)</span>
            </label>
          )}

          <div className="actions">
            <label className="button">
              {preview ? "Choose another image" : "Choose an image"}
              <input className="sr-only" type="file" accept="image/*" onChange={onPick} aria-label="Choose an image" />
            </label>
          </div>

          {error && (
            <p className="error" role="alert">
              {error}
            </p>
          )}
        </section>

        <aside className="side" aria-label="Results">
          <div className="card">
            <label htmlFor="conf" className="slider-label">
              Minimum confidence: <strong>{Math.round(minConf * 100)}%</strong>
            </label>
            <input
              id="conf"
              type="range"
              min={MIN_CONF}
              max={0.95}
              step={0.05}
              value={minConf}
              onChange={(e) => setMinConf(Number(e.target.value))}
            />
            <p className="hint">Lower values show more (and less certain) detections.</p>
          </div>

          <div className="card" aria-live="polite">
            <h2>Detections</h2>
            {!result && !loading && <p className="muted">Results appear here after you choose an image.</p>}
            {loading && <p className="muted">Analyzing the image…</p>}
            {result && visible.length === 0 && (
              <p>No damage detected above {Math.round(minConf * 100)}% confidence.</p>
            )}
            {result && visible.length > 0 && (
              <>
                <p>
                  <strong>{`${visible.length} ${visible.length === 1 ? "detection" : "detections"}`}</strong>
                </p>
                <ul className="chips">
                  {counts.map(({ name, count }) => (
                    <li key={name} className="chip">
                      <span className="swatch" style={{ background: classInfo(name).color }} aria-hidden="true" />
                      {classInfo(name).label}: {count}
                    </li>
                  ))}
                </ul>
                <ol className="list">
                  {visible.map((d, i) => (
                    <li
                      key={i}
                      tabIndex={0}
                      className={hovered === i ? "active" : ""}
                      onMouseEnter={() => setHovered(i)}
                      onMouseLeave={() => setHovered(null)}
                      onFocus={() => setHovered(i)}
                      onBlur={() => setHovered(null)}
                    >
                      <span className="swatch" style={{ background: classInfo(d.class_name).color }} aria-hidden="true" />
                      <span className="grow">{classInfo(d.class_name).label}</span>
                      <span>{formatConfidence(d.confidence)}</span>
                      <FeedbackButtons
                        given={feedback[`d${result.detections.indexOf(d)}`]}
                        label={classInfo(d.class_name).label}
                        onGive={(verdict) =>
                          giveFeedback(`d${result.detections.indexOf(d)}`, {
                            verdict,
                            detection_index: result.detections.indexOf(d),
                          })
                        }
                      />
                    </li>
                  ))}
                </ol>
              </>
            )}
            {result?.prediction_id && (
              <div className="missed">
                <p className="hint">Missed something? Tell us which damage:</p>
                <div className="missed-buttons">
                  {Object.entries(CLASS_INFO).map(([name, info]) =>
                    feedback[`m${name}`] ? (
                      <span key={name} className="chip">{info.label}: reported ✓</span>
                    ) : (
                      <button
                        key={name}
                        type="button"
                        className="chip chip-button"
                        onClick={() => giveFeedback(`m${name}`, { verdict: "missed", class_name: name })}
                      >
                        + {info.label}
                      </button>
                    ),
                  )}
                </div>
              </div>
            )}
            {feedbackError && (
              <p className="error" role="alert">
                {feedbackError}
              </p>
            )}
          </div>

          {result?.image_check?.reference_loaded && <ImageCheck check={result.image_check} />}

          {result && (
            <div className="card">
              <h2>Details</h2>
              <dl className="details">
                <dt>Image</dt>
                <dd>
                  {result.image.width} × {result.image.height} px
                </dd>
                <dt>Inference time</dt>
                <dd>{Math.round(result.inference_ms)} ms</dd>
                <dt>Model</dt>
                <dd>{modelLabel(result.model)}</dd>
                {testScore && (
                  <>
                    <dt>Test mAP50</dt>
                    <dd>{Number(testScore).toFixed(3)}</dd>
                  </>
                )}
              </dl>
            </div>
          )}
        </aside>
      </main>

    </div>
  );
}
