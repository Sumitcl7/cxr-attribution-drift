import React, { useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { classification, drift, stratified, demographics, cohort } from './data';
import { LiveInferenceSection, PadChestSection } from './ResearchPanels';
import './styles.css';

const sections = [
  ['overview', 'Overview', '◫'],
  ['models', 'Model evaluation', '◈'],
  ['drift', 'Drift comparison', '⌁'],
  ['stratified', 'Disease strata', '▦'],
  ['confounding', 'Confounding', '◉'],
  ['method', 'Methodology', '≋'],
  ['live-inference', 'Live inference', '↗'],
  ['padchest', 'PadChest validation', '▦'],
];

const fmt = (v, n = 3) => Number(v).toFixed(n);

function Metric({ label, value, sub }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-sub">{sub}</div>
    </div>
  );
}

function SectionTitle({ eyebrow, title, description }) {
  return (
    <div className="section-title">
      <div className="eyebrow">{eyebrow}</div>
      <h2>{title}</h2>
      <p>{description}</p>
    </div>
  );
}

function Bar({ value }) {
  return (
    <div className="bar-track">
      <div
        className="bar-fill"
        style={{
          width: `${Math.max(0, Math.min(100, value * 100))}%`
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
          {rows.map((r, i) => (
            <tr key={i}>
              {r.map((c, j) => (
                <td key={j}>{c}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function AucChart({ rows }) {
  const groups = [
    'Swin · Validation',
    'Swin · Test',
    'XCiT · Validation',
    'XCiT · Test'
  ];

  const spaces = [
    'Embedding',
    'Output probability',
    'Attribution'
  ];

  return (
    <div className="chart-card">
      <div className="chart-head">
        <div>
          <h3>AP–PA separability by representation</h3>
          <p>Classifier two-sample test · ROC-AUC</p>
        </div>
        <span className="pill">Higher = more separable</span>
      </div>

      <div className="legend">
        <span><i className="dot d-embedding" />Embedding</span>
        <span><i className="dot d-output" />Output</span>
        <span><i className="dot d-attribution" />Attribution</span>
      </div>

      <div className="auc-chart">
        {groups.map((g) => {
          const [model, split] = g.split(' · ');

          return (
            <div className="auc-group" key={g}>
              <div className="auc-group-title">{g}</div>

              {spaces.map((s) => {
                const r = rows.find(
                  (x) =>
                    x.model === model &&
                    x.split === split &&
                    x.space === s
                );

                return (
                  <div className="auc-row" key={s}>
                    <span>
                      {s === 'Output probability' ? 'Output' : s}
                    </span>

                    <div className="auc-track">
                      {r && (
                        <div
                          className={`auc-fill ${
                            s === 'Embedding'
                              ? 'fill-embedding'
                              : s === 'Attribution'
                              ? 'fill-attribution'
                              : 'fill-output'
                          }`}
                          style={{ width: `${r.auc * 100}%` }}
                        />
                      )}
                    </div>

                    <b>{r ? fmt(r.auc) : '—'}</b>
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>

      <div className="chart-foot">
        <span>Chance reference: AUC = 0.50</span>
        <span>Validation and untouched test partitions</span>
      </div>
    </div>
  );
}

function App() {
  const [active, setActive] = useState('overview');

  const [model, setModel] = useState('All');
  const [split, setSplit] = useState('Test');
  const [space, setSpace] = useState('All');

  const [strataModel, setStrataModel] = useState('All');
  const [strataSplit, setStrataSplit] = useState('All');
  const [strataGroup, setStrataGroup] = useState('All');

  const filteredDrift = useMemo(
    () =>
      drift.filter(
        (r) =>
          (model === 'All' || r.model === model) &&
          (split === 'All' || r.split === split) &&
          (space === 'All' || r.space === space)
      ),
    [model, split, space]
  );

  const filteredStrata = useMemo(
    () =>
      stratified.filter(
        (r) =>
          (strataModel === 'All' || r.model === strataModel) &&
          (strataSplit === 'All' || r.split === strataSplit) &&
          (strataGroup === 'All' || r.group === strataGroup)
      ),
    [strataModel, strataSplit, strataGroup]
  );

  const nav = (id) => {
    setActive(id);

    document.getElementById(id)?.scrollIntoView({
      behavior: 'smooth',
      block: 'start'
    });
  };

  return (
    <div className="app-shell">

      {/* SIDEBAR */}

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">CX</div>
          <div>
            <strong>CXR DRIFT LAB</strong>
            <small>Research workspace</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {sections.map(([id, label, icon]) => (
            <button
              key={id}
              className={
                active === id
                  ? 'nav-item active'
                  : 'nav-item'
              }
              onClick={() => nav(id)}
            >
              <span className="nav-icon">{icon}</span>
              {label}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="status-line">
            <span className="status-dot" />
            NIH experiments completed
          </div>

          <div className="sidebar-note">
            External validation
            <br />
            <b>PadChest completed · MIMIC-CXR not evaluated</b>
          </div>

          <div className="sidebar-version">
            Research dashboard · v1.1
          </div>
        </div>
      </aside>

      {/* MAIN CONTENT */}

      <main className="main">

        <header className="topbar">
          <div className="crumb">
            Research /{' '}
            <b>
              {sections.find((s) => s[0] === active)?.[1] || 'Overview'}
            </b>
          </div>

          <div className="top-actions">
            <span className="dataset-tag">NIH + PadChest</span>
            <span className="avatar">R</span>
          </div>
        </header>

        <div className="content">

          {/* OVERVIEW */}

          <section id="overview" className="hero section-anchor">
            <div className="hero-copy">
              <div className="eyebrow">
                EXPERIMENTAL RESEARCH · NIH CHESTX-RAY14 + PADCHEST
              </div>

              <h1>
                Cross-Architecture
                <br />
                <em>Explainability Drift</em>
              </h1>

              <p>
                Comparing output-, embedding-, and attribution-space
                signals for AP–PA view-associated distribution shift
                in chest radiographs, with a separate PadChest
                external evaluation.
              </p>

              <div className="hero-tags">
                <span>Swin Transformer Tiny</span>
                <span>XCiT Small</span>
                <span>VMamba V2V Tiny</span>
                <span>Grad-CAM++ research</span>
              </div>
            </div>

            <div className="hero-art">
              <div className="scan scan-a">
                <span>AP</span>
                <div className="lung left" />
                <div className="lung right" />
                <div className="spine" />
              </div>

              <div className="scan scan-b">
                <span>PA</span>
                <div className="lung left" />
                <div className="lung right" />
                <div className="spine" />
              </div>

              <div className="art-caption">
                VIEW-ASSOCIATED SHIFT
                <br />
                <b>AP ↔ PA</b>
              </div>
            </div>
          </section>

          <div className="metrics-grid">
            <Metric
              label="NIH MATCHED COHORT"
              value="3,874"
              sub="1,937 AP · 1,937 PA"
            />

            <Metric
              label="RESEARCH MODELS"
              value="03"
              sub="Swin · XCiT · VMamba"
            />

            <Metric
              label="MAIN EXPERIMENTS"
              value="12"
              sub="2 architectures × 2 splits × 3 spaces"
            />

            <Metric
              label="PADCHEST EXTERNAL"
              value="1,869"
              sub="1,759 patients · 3 models evaluated"
            />
          </div>

          {/* NIH MODEL EVALUATION */}

          <section className="section-anchor" id="models">
            <SectionTitle
              eyebrow="01 / MODEL EVALUATION"
              title="NIH classification performance"
              description="Untouched NIH test partition (584 images). Threshold = 0.5; NIH report-derived binary labels are not definitive clinical diagnoses."
            />

            <div className="model-cards">
              {classification.map((m, i) => (
                <div className="model-card" key={m.model}>
                  <div className="model-top">
                    <div>
                      <span className="model-index">
                        MODEL 0{i + 1}
                      </span>
                      <h3>{m.model}</h3>
                    </div>

                    <span className="model-chip">Test set</span>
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
                      Sensitivity <b>{fmt(m.sensitivity)}</b>
                    </span>

                    <span>
                      Specificity <b>{fmt(m.specificity)}</b>
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <div className="note-box">
              <b>Interpretation</b>
              <p>
                These cards retain the supplied NIH test results for
                Swin and XCiT. VMamba's NIH test metrics are not
                included here because they have not been supplied
                in the current dashboard data.
              </p>
            </div>
          </section>

          {/* DRIFT ANALYSIS */}

          <section className="section-anchor" id="drift">
            <SectionTitle
              eyebrow="02 / MAIN EXPERIMENTS"
              title="Where does view shift appear?"
              description="Compare how well a classifier distinguishes AP from PA samples in each representation space. The AUC is a separability measure, not disease-prediction performance."
            />

            <AucChart rows={drift} />

            <div className="filter-panel">
              <div className="filter-title">
                Explore experiment results
              </div>

              <div className="filters">
                <label>
                  Architecture
                  <select
                    value={model}
                    onChange={(e) => setModel(e.target.value)}
                  >
                    <option>All</option>
                    <option>Swin</option>
                    <option>XCiT</option>
                  </select>
                </label>

                <label>
                  Partition
                  <select
                    value={split}
                    onChange={(e) => setSplit(e.target.value)}
                  >
                    <option>All</option>
                    <option>Validation</option>
                    <option>Test</option>
                  </select>
                </label>

                <label>
                  Feature space
                  <select
                    value={space}
                    onChange={(e) => setSpace(e.target.value)}
                  >
                    <option>All</option>
                    <option>Embedding</option>
                    <option>Output probability</option>
                    <option>Attribution</option>
                  </select>
                </label>

                <button
                  className="reset-btn"
                  onClick={() => {
                    setModel('All');
                    setSplit('Test');
                    setSpace('All');
                  }}
                >
                  Reset
                </button>
              </div>

              <Table
                headers={[
                  'Model',
                  'Split',
                  'Feature space',
                  'MMD²',
                  'Raw p',
                  'C2ST AUC',
                  'Accuracy'
                ]}
                rows={filteredDrift.map((r) => [
                  r.model,
                  r.split,
                  r.space,
                  fmt(r.mmd, 5),
                  fmt(r.p),
                  fmt(r.auc),
                  fmt(r.acc)
                ])}
              />
            </div>

            <div className="finding-grid">
              <div className="finding-card">
                <span className="finding-kicker">
                  CONSISTENT SIGNAL
                </span>
                <b>Embedding space</b>
                <p>
                  Highest AP–PA C2ST AUC across both architectures
                  and both partitions (0.971–0.983).
                </p>
              </div>

              <div className="finding-card">
                <span className="finding-kicker">
                  COMPLEMENTARY SIGNAL
                </span>
                <b>Attribution space</b>
                <p>
                  Attribution AUC exceeds output-probability AUC
                  in all four model/partition comparisons, but
                  remains below embedding AUC.
                </p>
              </div>

              <div className="finding-card">
                <span className="finding-kicker">
                  INTERPRET WITH CARE
                </span>
                <b>Cross-sectional shift</b>
                <p>
                  AP–PA comparison is view-associated distribution
                  shift, not temporal drift or causal evidence.
                </p>
              </div>
            </div>
          </section>

          {/* STRATIFIED ANALYSIS */}

          <section className="section-anchor" id="stratified">
            <SectionTitle
              eyebrow="03 / SENSITIVITY ANALYSIS"
              title="Disease-stratified results"
              description="AP–PA comparisons within finding-positive and No Finding subsets. The 24 MMD p-values are corrected together using Holm–Bonferroni."
            />

            <div className="strata-summary">
              <div>
                <b>13 / 24</b>
                <span>Significant after Holm correction</span>
              </div>

              <div>
                <b>8 / 8</b>
                <span>Embedding tests significant</span>
              </div>

              <div>
                <b>3 / 8</b>
                <span>Output tests significant</span>
              </div>

              <div>
                <b>2 / 8</b>
                <span>Attribution tests significant</span>
              </div>
            </div>

            <div className="filters strata-filters">
              <label>
                Architecture
                <select
                  value={strataModel}
                  onChange={(e) => setStrataModel(e.target.value)}
                >
                  <option>All</option>
                  <option>Swin</option>
                  <option>XCiT</option>
                </select>
              </label>

              <label>
                Partition
                <select
                  value={strataSplit}
                  onChange={(e) => setStrataSplit(e.target.value)}
                >
                  <option>All</option>
                  <option>Validation</option>
                  <option>Test</option>
                </select>
              </label>

              <label>
                Disease group
                <select
                  value={strataGroup}
                  onChange={(e) => setStrataGroup(e.target.value)}
                >
                  <option>All</option>
                  <option>Finding-positive</option>
                  <option>No Finding</option>
                </select>
              </label>

              <button
                className="reset-btn"
                onClick={() => {
                  setStrataModel('All');
                  setStrataSplit('All');
                  setStrataGroup('All');
                }}
              >
                Reset
              </button>
            </div>

            <Table
              headers={[
                'Model',
                'Split',
                'Group',
                'Space',
                'C2ST AUC',
                'Raw p',
                'Holm p',
                'Decision'
              ]}
              rows={filteredStrata.map((r) => [
                r.model,
                r.split,
                r.group,
                r.space,
                fmt(r.auc),
                fmt(r.raw),
                fmt(r.holm),
                <span className={r.significant ? 'sig yes' : 'sig no'}>
                  {r.significant ? 'Significant' : 'Not significant'}
                </span>
              ])}
            />

            <div className="note-box">
              <b>Interpretation</b>
              <p>
                Embedding separation persists in all eight strata.
                Attribution-space results vary by architecture and
                disease stratum; for example, Swin test attribution
                AUC is 0.498 in the finding-positive subset and
                0.658 in No Finding. Significance does not establish
                practical importance or causality.
              </p>
            </div>
          </section>

          {/* CONFOUNDING */}

          <section className="section-anchor" id="confounding">
            <SectionTitle
              eyebrow="04 / COHORT AUDIT"
              title="Confounding and demographics"
              description="Descriptive AP/PA cohort comparisons and an age-plus-sex-only C2ST baseline. This is a sensitivity check, not formal adjustment of learned representations."
            />

            <div className="demographic-grid">
              <div className="mini-panel">
                <h3>Age + sex only C2ST</h3>
                <p>All six AUCs are near chance.</p>

                {demographics.map((r) => (
                  <div className="demo-row" key={r.split + r.group}>
                    <span>{r.split} · {r.group}</span>
                    <div className="demo-track">
                      <i style={{ left: `${r.auc * 100}%` }} />
                    </div>
                    <b>{fmt(r.auc)}</b>
                  </div>
                ))}

                <div className="chance-line-label">
                  Reference: AUC 0.50
                </div>
              </div>

              <div className="mini-panel">
                <h3>NIH cohort audit</h3>
                <p>
                  Validation and test AP/PA groups each contain
                  equal sample counts.
                </p>

                <Table
                  headers={[
                    'Split',
                    'View',
                    'n',
                    'Finding +',
                    'Mean age'
                  ]}
                  rows={cohort.map((r) => [
                    r.split,
                    r.view,
                    r.n,
                    `${r.positive} (${(r.positiveRate * 100).toFixed(1)}%)`,
                    fmt(r.meanAge, 1)
                  ])}
                />
              </div>
            </div>

            <div className="note-box">
              <b>Important caveat</b>
              <p>
                Age and sex alone show little AP–PA discrimination,
                but this does not prove they have no influence on
                learned representations. Binary finding prevalence
                differed between views, particularly in validation.
                Disease stratification addresses only the binary
                label grouping.
              </p>
            </div>
          </section>

          {/* METHODOLOGY */}

          <section className="section-anchor" id="method">
            <SectionTitle
              eyebrow="05 / METHODS & SCOPE"
              title="How the experiments were run"
              description="A concise record of the implemented research pipeline and its current boundaries."
            />

            <div className="method-grid">
              <div className="method-card">
                <span>01</span>
                <h3>Dataset</h3>
                <p>
                  NIH ChestX-ray14 matched cohort: 3,874 images,
                  one image per patient, patient-disjoint 70/15/15
                  split. Binary label: exact No Finding = 0;
                  all other finding labels = 1.
                </p>
              </div>

              <div className="method-card">
                <span>02</span>
                <h3>Architectures</h3>
                <p>
                  Swin Tiny, XCiT Small, and VMamba V2V Tiny
                  checkpoints are available for inference.
                  NIH drift experiments shown above were run for
                  Swin and XCiT. VMamba is not included in those
                  drift comparisons.
                </p>
              </div>

              <div className="method-card">
                <span>03</span>
                <h3>Representations</h3>
                <p>
                  One-dimensional sigmoid probability;
                  pre-classifier embedding (768-D Swin, 384-D XCiT);
                  Grad-CAM++ attribution downsampled to 16×16
                  (256-D) in the existing NIH experiments.
                </p>
              </div>

              <div className="method-card">
                <span>04</span>
                <h3>Statistics</h3>
                <p>
                  RBF-kernel biased squared MMD with 999 permutations;
                  repeated C2ST using standardized logistic regression
                  and 10 stratified splits; Holm correction for
                  24 stratified MMD tests.
                </p>
              </div>
            </div>

            <div className="scope-card">
              <div>
                <span className="scope-status done">COMPLETED</span>
                <h3>NIH ChestX-ray14 experiments</h3>
                <p>
                  Training, test evaluation, representation extraction,
                  attribution extraction, drift metrics, sensitivity
                  analysis, and result tables for Swin and XCiT.
                </p>
              </div>

              <div>
                <span className="scope-status done">COMPLETED</span>
                <h3>PadChest external evaluation</h3>
                <p>
                  Saved predictions and overall / PA / AP metrics
                  for Swin, XCiT, and VMamba on 1,869 images from
                  1,759 patients.
                </p>
              </div>
            </div>

            <div className="disclaimer">
              <b>Research interpretation notice</b>
              <p>
                All reported AP–PA comparisons are cross-sectional
                view-associated shift analyses. They are not temporal
                drift monitoring, causal estimates, or clinical
                validation. PadChest label mapping is a dataset-level
                proxy. The AP subgroup is small and unstable.
                These results do not support clinical deployment
                or diagnostic claims.
              </p>
            </div>
          </section>

          {/* LIVE INFERENCE */}

          <LiveInferenceSection />

          {/* PADCHEST EXTERNAL VALIDATION */}

          <PadChestSection />

          <footer className="footer">
            <div>
              <b>CXR DRIFT LAB</b>
              <span>Research dashboard · NIH ChestX-ray14 + PadChest</span>
            </div>

            <span>
              Experimental research outputs · Not for clinical use
            </span>
          </footer>

        </div>
      </main>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);