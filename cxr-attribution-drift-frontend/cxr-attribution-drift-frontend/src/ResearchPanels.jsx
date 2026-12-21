import React, { useEffect, useState } from "react";

const API = "http://127.0.0.1:8000";
const models = ["Swin", "XCiT", "VMamba"];
const fmt = (v) => Number(v).toFixed(3);
const pct = (v) => `${(Number(v) * 100).toFixed(1)}%`;

export function LiveInferenceSection() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [results, setResults] = useState(null);
  const [explanations, setExplanations] = useState(null);
  const [loading, setLoading] = useState(false);
  const [explaining, setExplaining] = useState(false);
  const [error, setError] = useState("");
  const [monitoringSession, setMonitoringSession] = useState(null);
  const [monitoring, setMonitoring] = useState(null);
  const [monitoringWindows, setMonitoringWindows] = useState([]);
  const [monitoringError, setMonitoringError] = useState("");
  const [monitoringStarting, setMonitoringStarting] = useState(false);

  useEffect(() => {
    return () => {
      if (preview) URL.revokeObjectURL(preview);
    };
  }, [preview]);

  function selectImage(e) {
    const selected = e.target.files?.[0];
    if (!selected) return;

    if (!selected.type.startsWith("image/")) {
      setError("Please select a valid image.");
      return;
    }

    if (preview) URL.revokeObjectURL(preview);

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResults(null);
    setExplanations(null);
    setError("");
  }

  async function startMonitoringSession() {
    setMonitoringStarting(true);
    setMonitoringError("");

    try {
      const response = await fetch(`${API}/api/monitoring/start`, {
        method: "POST",
      });
      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Could not start monitoring session.");
      }

      setMonitoringSession(data);
      setMonitoring(null);
      setMonitoringWindows([]);
      return data;
    } catch (err) {
      setMonitoringError(err.message);
      throw err;
    } finally {
      setMonitoringStarting(false);
    }
  }

  async function runInference() {
    if (!file) return;

    setLoading(true);
    setError("");
    setResults(null);
    setExplanations(null);
    setMonitoringError("");

    try {
      let session = monitoringSession;
      if (!session?.session_id) {
        session = await startMonitoringSession();
      }

      const form = new FormData();
      form.append("file", file);

      const response = await fetch(
        `${API}/api/infer?monitoring_session_id=${encodeURIComponent(session.session_id)}`,
        {
          method: "POST",
          body: form,
        },
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Inference failed.");
      }

      setResults(data);

      if (data.monitoring) {
        setMonitoring(data.monitoring);

        if (Array.isArray(data.monitoring.window_results)) {
          setMonitoringWindows((previous) => [
            ...previous,
            ...data.monitoring.window_results,
          ]);
        }

        if (data.monitoring.status === "not_recorded") {
          setMonitoringError(
            data.monitoring.message ||
              "Inference succeeded, but monitoring did not record this observation.",
          );
        }
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      setMonitoringStarting(false);
    }
  }

  async function runExplanations() {
    if (!file) return;

    setExplaining(true);
    setError("");
    setExplanations(null);

    try {
      const form = new FormData();
      form.append("file", file);

      const response = await fetch(`${API}/api/explain`, {
        method: "POST",
        body: form,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Explanation failed.");
      }

      setExplanations(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setExplaining(false);
    }
  }

  return (
    <section id="live-inference" className="section-anchor">
      <div className="section-title">
        <div className="eyebrow">06 / LIVE MODEL INFERENCE</div>
        <h2>Test an individual chest X-ray</h2>
        <p>
          Compare three trained research architectures and inspect their
          gradient-based explanations.
        </p>
      </div>

      <div className="research-panel">
        <div className="upload-area">
          <div className="upload-icon">↑</div>
          <h3>Upload chest X-ray</h3>
          <p>PNG, JPG, WEBP or BMP</p>

          <label className="upload-button">
            Choose image
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp"
              onChange={selectImage}
            />
          </label>

          {file && <div className="selected-file">{file.name}</div>}
        </div>

        {preview && (
          <div className="inference-preview">
            <img src={preview} alt="Uploaded chest X-ray" />

            <button
              className="run-button"
              onClick={runInference}
              disabled={loading || explaining}
            >
              {loading ? "Running models..." : "Run all three models"}
            </button>

            <button
              className="run-button"
              onClick={runExplanations}
              disabled={loading || explaining}
            >
              {explaining
                ? "Generating explanations and tests..."
                : "Generate Grad-CAM++ explanations"}
            </button>
          </div>
        )}
      </div>

      {error && <div className="research-error">{error}</div>}

      {loading && (
        <div className="research-loading">
          Running sequential GPU inference...
        </div>
      )}

      {explaining && (
        <div className="research-loading">
          Generating heatmaps and running deletion and stability diagnostics.
          This may take a little longer.
        </div>
      )}

      {results && (
        <>
          <div className="inference-heading">
            <h3>Inference results</h3>
            <span>
              {results.filename} · {results.device} · {results.image_size}
            </span>
          </div>

          <div className="inference-results">
            {models.map((name) => {
              const item = results.predictions?.[name];
              if (!item) return null;

              return (
                <div className="inference-card" key={name}>
                  <div className="inference-model">{name}</div>

                  {item.status === "success" ? (
                    <>
                      <div className="inference-score">
                        {item.percentage.toFixed(2)}%
                      </div>
                      <div className="inference-track">
                        <div style={{ width: `${item.percentage}%` }} />
                      </div>
                      <span className="result-status">
                        {item.predicted_class}
                      </span>
                      <div className="inference-threshold">
                        Experimental threshold: {item.threshold}
                      </div>
                    </>
                  ) : (
                    <div className="result-error">
                      {item.message || "Inference failed"}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <div
            className="research-panel"
            style={{ marginTop: 24, display: "block" }}
          >
            <div className="section-title">
              <div className="eyebrow">08 / LIVE DRIFT MONITORING</div>
              <h2>Distribution shift monitor</h2>
              <p>
                Sliding-window MMD² monitoring against the frozen PA reference
                distribution for model outputs and embeddings.
              </p>
            </div>

            <div className="inference-heading">
              <h3>Monitoring session</h3>
              <span>
                {monitoringSession
                  ? `${monitoringSession.session_id.slice(0, 8)} · ${
                      monitoring?.observations >= 290
                        ? "Session limit reached"
                        : "Active"
                    }`
                  : "Session starts with first inference"}
              </span>
            </div>

            <div className="inference-results">
              <div className="inference-card">
                <div className="inference-model">Observations</div>
                <div className="inference-score">
                  {monitoring?.observations ?? 0}
                </div>
                <div className="inference-threshold">Maximum: 290</div>
              </div>

              <div className="inference-card">
                <div className="inference-model">Windows evaluated</div>
                <div className="inference-score">
                  {Math.floor(monitoringWindows.length / 6)}
                </div>
                <div className="inference-threshold">
                  Window: 32 · Stride: 8
                </div>
              </div>

              <div className="inference-card">
                <div className="inference-model">Drift alerts</div>
                <div className="inference-score">
                  {
                    monitoringWindows.filter((item) => item.drift_detected)
                      .length
                  }
                </div>
                <div className="inference-threshold">
                  Across evaluated windows
                </div>
              </div>
            </div>

            {monitoringError && (
              <div className="research-error">{monitoringError}</div>
            )}

            <div className="inference-heading" style={{ marginTop: 20 }}>
              <h3>Latest monitoring scores</h3>
              <button
                type="button"
                className="run-button"
                onClick={startMonitoringSession}
                disabled={monitoringStarting || loading || explaining}
              >
                {monitoringStarting ? "Starting..." : "Start new session"}
              </button>
            </div>

            {monitoringWindows.length === 0 ? (
              <p className="inference-threshold">
                The first monitoring window is evaluated after 32 successful
                observations.
              </p>
            ) : (
              <div className="inference-results">
                {monitoringWindows.slice(-6).map((item, index) => (
                  <div
                    className="inference-card"
                    key={`${item.model}-${item.feature_space}-${item.window_start}-${index}`}
                  >
                    <div className="inference-model">
                      {item.model} · {item.feature_space}
                    </div>
                    <div className="inference-score">{fmt(item.score)}</div>
                    <div className="inference-threshold">
                      Threshold: {fmt(item.threshold)}
                    </div>
                    <span className="result-status">
                      {item.drift_detected
                        ? "Drift detected"
                        : "No drift detected"}
                    </span>
                    <div className="inference-threshold">
                      Window: {item.window_start}–{item.window_end}
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="research-notice">
              <b>Monitoring interpretation and limitations</b>
              <p>
                Alerts indicate statistical differences from the frozen PA
                reference distribution; they do not establish clinical drift.
                Each evaluated window contains 32 observations.
              </p>
              <p>
                Live monitoring currently covers output and embedding
                representations. Attribution drift is not enabled because
                complete train/validation calibration data is unavailable.
              </p>
            </div>
          </div>

          <div className="research-notice">
            <b>Research interpretation notice</b>
            <p>{results.notice}</p>
            <p>Scores are not calibrated clinical probabilities.</p>
          </div>
        </>
      )}

      {explanations && (
        <div className="explanation-section">
          <div className="section-title">
            <div className="eyebrow">07 / MODEL EXPLAINABILITY</div>
            <h2>Attribution visualizations</h2>
            <p>
              Gradient-based Grad-CAM++ approximations for the three trained
              architectures.
            </p>
          </div>

          <div className="explanation-grid">
            {models.map((name) => {
              const item = explanations.models?.[name];

              return (
                <div className="explanation-card" key={name}>
                  <h3>{name}</h3>

                  {!item || item.status !== "success" ? (
                    <div className="research-error">
                      {item?.message || "Explanation unavailable"}
                    </div>
                  ) : (
                    <>
                      <img
                        src={`data:image/png;base64,${item.overlay_png_base64}`}
                        alt={`${name} attribution overlay`}
                      />

                      <div className="inference-threshold">
                        Target: {item.target_layer}
                      </div>

                      <div className="validation-stat">
                        <span>Deletion score drop at 50%</span>
                        <b>
                          {fmt(item.deletion_test?.score_drop_at_50_percent)}
                        </b>
                      </div>

                      <div className="validation-stat">
                        <span>Attribution stability</span>
                        <b>{fmt(item.stability_test?.cosine_similarity)}</b>
                      </div>

                      <details>
                        <summary>Deletion curve</summary>
                        <div className="deletion-curve">
                          {item.deletion_test?.curve?.map((point) => (
                            <div key={point.fraction_removed}>
                              <span>
                                {Math.round(point.fraction_removed * 100)}%
                                removed
                              </span>
                              <b>{fmt(point.score)}</b>
                            </div>
                          ))}
                        </div>
                      </details>
                    </>
                  )}
                </div>
              );
            })}
          </div>

          <div className="research-notice">
            <b>Interpretation and validation limitations</b>
            <p>{explanations.notice}</p>
            <p>
              Deletion and stability scores are diagnostics, not proof of
              attribution faithfulness. Zero masking can create
              out-of-distribution inputs. Weight-randomization sanity checks are
              a separate validation step and are not performed by this endpoint.
            </p>
          </div>
        </div>
      )}
    </section>
  );
}

export function PadChestSection() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [monitoringSession, setMonitoringSession] = useState(null);
  const [monitoringWindows, setMonitoringWindows] = useState([]);
  const [monitoringError, setMonitoringError] = useState("");
  const [monitoringStarting, setMonitoringStarting] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API}/api/padchest`)
      .then(async (response) => {
        if (!response.ok) {
          throw new Error("Could not load PadChest results.");
        }
        return response.json();
      })
      .then(setData)
      .catch((err) => setError(err.message))
      .finally(() => setLoading(false));
  }, []);

  return (
    <section id="padchest" className="section-anchor">
      <div className="section-title">
        <div className="eyebrow">08 / EXTERNAL VALIDATION</div>
        <h2>PadChest evaluation</h2>
        <p>
          Saved external-validation predictions evaluated against the PadChest
          dataset-level binary label mapping.
        </p>
      </div>

      {loading && (
        <div className="research-loading">
          Loading saved validation results...
        </div>
      )}

      {error && <div className="research-error">{error}</div>}

      {data && (
        <>
          <div className="metrics-grid">
            <Metric
              label="IMAGES"
              value={data.cohort.images.toLocaleString()}
              sub="PadChest cohort"
            />
            <Metric
              label="PATIENTS"
              value={data.cohort.patients.toLocaleString()}
              sub="Unique patients"
            />
            <Metric
              label="PA IMAGES"
              value={data.cohort.PA_images.toLocaleString()}
              sub="Posteroanterior"
            />
            <Metric
              label="AP IMAGES"
              value={data.cohort.AP_images.toLocaleString()}
              sub="Anteroposterior"
            />
          </div>

          <div className="external-model-grid">
            {models.map((name) => {
              const m = data.models[name]?.overall;
              if (!m) return null;

              return (
                <div className="model-card" key={name}>
                  <div className="model-top">
                    <div>
                      <span className="model-index">EXTERNAL VALIDATION</span>
                      <h3>{name}</h3>
                    </div>
                    <span className="model-chip">PadChest</span>
                  </div>

                  <div className="model-primary">
                    <span>AUROC</span>
                    <b>{fmt(m.auroc)}</b>
                    <Bar value={m.auroc} />
                  </div>

                  <div className="mini-metrics">
                    <div>
                      <span>AUPRC</span>
                      <b>{fmt(m.auprc)}</b>
                    </div>
                    <div>
                      <span>Accuracy</span>
                      <b>{fmt(m.accuracy)}</b>
                    </div>
                    <div>
                      <span>F1</span>
                      <b>{fmt(m.f1)}</b>
                    </div>
                  </div>

                  <div className="model-foot">
                    <span>
                      Sensitivity <b>{pct(m.sensitivity)}</b>
                    </span>
                    <span>
                      Specificity <b>{pct(m.specificity)}</b>
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          <div className="filter-panel">
            <div className="filter-title">
              Projection-stratified performance
            </div>
            <Table
              headers={[
                "Model",
                "Projection",
                "Images",
                "AUROC",
                "AUPRC",
                "Sensitivity",
                "Specificity",
              ]}
              rows={models.flatMap((name) =>
                ["PA", "AP"]
                  .map((projection) => {
                    const m = data.models[name]?.[projection];
                    if (!m) return null;
                    return [
                      name,
                      projection,
                      m.n,
                      fmt(m.auroc),
                      fmt(m.auprc),
                      pct(m.sensitivity),
                      pct(m.specificity),
                    ];
                  })
                  .filter(Boolean),
              )}
            />
          </div>

          <div className="filter-panel">
            <div className="filter-title">
              Overall confusion matrices · threshold {data.threshold}
            </div>
            <div className="external-model-grid">
              {models.map((name) => {
                const cm = data.models[name]?.overall?.confusion_matrix;
                if (!cm) return null;
                return (
                  <div className="mini-panel" key={name}>
                    <h3>{name}</h3>
                    <Table
                      headers={["TN", "FP", "FN", "TP"]}
                      rows={[[cm.tn, cm.fp, cm.fn, cm.tp]]}
                    />
                  </div>
                );
              })}
            </div>
          </div>

          <div className="filter-panel">
            <div className="filter-title">Saved validation plots</div>
            <div className="validation-plots">
              {[
                ["overall_roc.png", "Overall ROC"],
                ["overall_pr.png", "Overall precision-recall"],
                ["pa_roc.png", "PA ROC"],
                ["pa_pr.png", "PA precision-recall"],
              ].map(([filename, label]) => (
                <div className="validation-plot" key={filename}>
                  <h3>{label}</h3>
                  <a
                    href={`${API}/api/padchest/plots/${filename}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    <img
                      src={`${API}/api/padchest/plots/${filename}`}
                      alt={label}
                    />
                  </a>
                </div>
              ))}
            </div>
          </div>

          <div className="research-notice">
            <b>Dataset and interpretation limitations</b>
            <ul>
              {data.limitations.map((item, index) => (
                <li key={index}>{item}</li>
              ))}
            </ul>
            <p>Label mapping: {data.cohort.label_mapping}</p>
          </div>
        </>
      )}
    </section>
  );
}

function Metric({ label, value, sub }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-sub">{sub}</div>
    </div>
  );
}

function Bar({ value }) {
  return (
    <div className="bar-track">
      <div
        className="bar-fill"
        style={{
          width: `${Math.max(0, Math.min(100, value * 100))}%`,
        }}
      />
    </div>
  );
}

function Table({ headers, rows }) {
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => (
                <td key={j}>{cell}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
