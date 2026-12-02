import { useState } from "react";
import Icon from "../components/Icon";
import Slider from "../components/Slider";
import TrendChart from "../components/TrendChart";
import useDemoRun from "../hooks/useDemoRun";
import {
  CANDIDATES,
  chooseDemoFeatures,
  classificationMetrics,
  demoConfusion,
  downloadJSON,
} from "../lib/demo";
export default function Classifier() {
  const [enabled, setEnabled] = useState<string[]>(CANDIDATES.map((f) => f.id)),
    [particles, setParticles] = useState(30),
    [iterations, setIterations] = useState(40),
    [penalty, setPenalty] = useState(0.3),
    [kernel, setKernel] = useState("RBF");
  const run = useDemoRun(iterations, 45),
    selected = chooseDemoFeatures(enabled, penalty),
    matrix = demoConfusion(selected.length),
    metrics = classificationMetrics(matrix),
    baseline = classificationMetrics({ tn: 10, fp: 2, fn: 2, tp: 10 });
  const pct = (n: number) => (n * 100).toFixed(1) + "%";
  const reduced = enabled.length
    ? (1 - selected.length / enabled.length) * 100
    : 0;
  const toggle = (id: string) => {
    setEnabled((prev) =>
      prev.includes(id) ? prev.filter((i) => i !== id) : [...prev, id],
    );
    run.reset();
  };
  const history = Array.from(
    { length: run.step },
    (_, i) =>
      0.64 +
      (0.31 - penalty * 0.06) *
        (1 - Math.exp(-i / Math.max(3, iterations / 6))),
  );
  const exportRun = () =>
    downloadJSON(
      {
        mode: "SIMULATED_FRONTEND_DEMO",
        backend_connected: false,
        dataset: "synthetic_fabric_feature_fixture",
        total_samples: 120,
        training_samples: 96,
        evaluation_samples: 24,
        settings: {
          optimizer: "Binary PSO",
          classifier: "SVM",
          kernel,
          population: particles,
          iterations,
          feature_penalty: penalty,
        },
        candidate_features: enabled,
        illustrative_selected_features: selected,
        illustrative_confusion_matrix: matrix,
        illustrative_metrics: metrics,
        note: "No feature CSV was loaded, no data split was performed and no optimizer or classifier was trained. Feature ranks, predictions and scores are illustrative fixtures.",
      },
      "swarmvision-classifier-demo.json",
    );
  return (
    <div className="new-screen classifier-screen">
      <div className="inspection-toolbar">
        <div>
          <Icon name="activity" size={19} />
          <b>Feature selection & classifier</b>
          <span className="subtle-badge">Binary PSO + SVM</span>
        </div>
        <button
          className="text-button"
          disabled={!run.done}
          onClick={exportRun}
        >
          <Icon name="download" size={16} />
          Export demo results
        </button>
      </div>
      <div className="screen-notice">
        <Icon name="info" size={17} />
        <p>
          <b>A research interface, ready for integration</b>
          <span>
            The sample matrix, selection, and scores are simulated. This screen
            does not train a model or run Binary PSO.
          </span>
        </p>
        <span className="new-badge">NEW SCREEN</span>
      </div>
      <div className="dataset-strip">
        <span className="dataset-symbol">
          <Icon name="layers" size={23} />
        </span>
        <div>
          <b>Synthetic fabric feature fixture</b>
          <small>
            Balanced good / defective classes · illustrative sample setup
          </small>
        </div>
        <div className="dataset-stat">
          <b>120</b>
          <span>samples</span>
        </div>
        <div className="dataset-stat">
          <b>12</b>
          <span>candidate features</span>
        </div>
        <div className="dataset-stat">
          <b>80 / 20</b>
          <span>example train / test split</span>
        </div>
      </div>
      <div className="workbench">
        <section className="card settings classifier-settings">
          <div className="card-heading">
            <div className="card-title">
              <span className="icon-tile">
                <Icon name="sliders" size={18} />
              </span>
              <h3>Selection configuration</h3>
            </div>
          </div>
          <p className="description">
            Balance the example feature count with a compactness penalty.
          </p>
          <label className="field">
            <span>Planned selection algorithm</span>
            <select disabled>
              <option>Binary Particle Swarm (BPSO)</option>
            </select>
          </label>
          <label className="field">
            <span>SVM kernel setting</span>
            <select
              disabled={run.running}
              value={kernel}
              onChange={(e) => {
                setKernel(e.target.value);
                run.reset();
              }}
            >
              <option>RBF</option>
              <option>Linear</option>
            </select>
          </label>
          <Slider
            disabled={run.running}
            label="Population size"
            value={particles}
            min={10}
            max={60}
            step={5}
            onChange={(v) => {
              setParticles(v);
              run.reset();
            }}
          />
          <Slider
            disabled={run.running}
            label="Iterations"
            value={iterations}
            min={10}
            max={100}
            step={10}
            onChange={(v) => {
              setIterations(v);
              run.reset();
            }}
          />
          <Slider
            disabled={run.running}
            label="Feature-count penalty"
            value={penalty}
            min={0}
            max={1}
            step={0.1}
            onChange={(v) => {
              setPenalty(v);
              run.reset();
            }}
          />
          <div className="setting-explainer">
            <Icon name="info" size={15} />
            <p>
              A higher penalty selects fewer features from the predefined
              ranking. Kernel and population are saved settings for backend
              integration.
            </p>
          </div>
          <button
            className="button primary run-button"
            disabled={run.running || enabled.length === 0}
            onClick={run.start}
          >
            <Icon name={run.running ? "activity" : "play"} size={18} />
            {run.running
              ? "Running selection demo…"
              : run.done
                ? "Run demo again"
                : "Run selection demo"}
          </button>
          <div className="run-state" role="status">
            <span>
              {!enabled.length
                ? "Select at least one candidate"
                : run.done
                  ? "Demo comparison ready"
                  : run.running
                    ? "Animating example search"
                    : "Ready to explore"}
            </span>
            <span>
              {run.step}/{iterations}
            </span>
          </div>
          <div className="progress-track">
            <span style={{ width: run.progress + "%" }} />
          </div>
        </section>
        <div className="results-column">
          <section className="card candidate-card">
            <div className="card-heading">
              <div className="card-title">
                <span className="icon-tile">
                  <Icon name="grid" size={18} />
                </span>
                <h3>Candidate feature pool</h3>
              </div>
              <span className="pool-total">{enabled.length} / 12 enabled</span>
            </div>
            <p className="panel-copy">
              Choose the feature families available to the illustrative
              selector.
            </p>
            <div className="feature-family-grid">
              {["Shape", "Color", "Texture"].map((group) => (
                <div className="feature-family" key={group}>
                  <h4>
                    <Icon
                      name={
                        group === "Shape"
                          ? "scan"
                          : group === "Color"
                            ? "sun"
                            : "layers"
                      }
                      size={15}
                    />
                    {group}
                  </h4>
                  {CANDIDATES.filter((f) => f.group === group).map((f) => (
                    <label
                      className={
                        "feature-check " +
                        (run.done && selected.includes(f.id) ? "retained" : "")
                      }
                      key={f.id}
                    >
                      <input
                        type="checkbox"
                        disabled={run.running}
                        checked={enabled.includes(f.id)}
                        onChange={() => toggle(f.id)}
                      />
                      <span>{f.name}</span>
                      {run.done && selected.includes(f.id) && (
                        <Icon name="check" size={13} />
                      )}
                    </label>
                  ))}
                </div>
              ))}
            </div>
            <div className="pool-actions">
              <button
                className="text-button"
                disabled={run.running}
                onClick={() => {
                  setEnabled(CANDIDATES.map((f) => f.id));
                  run.reset();
                }}
              >
                Enable all
              </button>
              <span>·</span>
              <button
                className="text-button"
                disabled={run.running}
                onClick={() => {
                  setEnabled([]);
                  run.reset();
                }}
              >
                Clear selection
              </button>
              <span className="selected-legend">
                <i />
                Retained in demo
              </span>
            </div>
          </section>
          <section className="card convergence-card">
            <div className="card-heading">
              <div className="card-title">
                <Icon name="activity" size={18} />
                <h3>Feature selection history</h3>
              </div>
              <span className="chart-legend">
                <i />
                Simulated fitness
              </span>
            </div>
            <TrendChart data={history} total={iterations} />
            <div className="chart-caption">
              <span>Illustrative fitness</span>
              <span>Iteration</span>
            </div>
          </section>
        </div>
      </div>
      <div className="metrics-heading">
        <h3>Compact features. Clearer comparisons.</h3>
        <span>Illustrative held-out evaluation · 24 sample predictions</span>
      </div>
      <div className="classifier-summary">
        <section className="card">
          <span className="metric-label">Selected features</span>
          <b>{run.done ? `${selected.length} / ${enabled.length}` : "—"}</b>
          <small>
            {run.done
              ? `${reduced.toFixed(0)}% fewer than enabled pool`
              : "A smaller, illustrative feature subset"}
          </small>
        </section>
        <section className="card">
          <span className="metric-label">Demo accuracy</span>
          <b>{run.done ? pct(metrics.accuracy) : "—"}</b>
          <small>
            {run.done
              ? `${pct(baseline.accuracy)} all-features baseline`
              : "Computed from the sample confusion matrix"}
          </small>
        </section>
        <section className="card">
          <span className="metric-label">Demo F1 score</span>
          <b>{run.done ? metrics.f1.toFixed(3) : "—"}</b>
          <small>Defective class is the positive class</small>
        </section>
      </div>
      <div className="classifier-bottom">
        <section className="card evaluation-card">
          <div className="card-heading">
            <div className="card-title">
              <Icon name="grid" size={18} />
              <h3>Confusion matrix</h3>
            </div>
            <span className="detail-caption">Sample predictions</span>
          </div>
          {run.done ? (
            <>
              <div className="matrix-axis-title">Predicted class</div>
              <div className="confusion-layout">
                <span className="matrix-axis-side">Actual class</span>
                <div className="matrix-grid">
                  <span />
                  <span>Good</span>
                  <span>Defective</span>
                  <span>Good</span>
                  <div className="matrix-cell correct">
                    <b>{matrix.tn}</b>
                    <small>True negative</small>
                  </div>
                  <div className="matrix-cell incorrect">
                    <b>{matrix.fp}</b>
                    <small>False positive</small>
                  </div>
                  <span>Defective</span>
                  <div className="matrix-cell incorrect">
                    <b>{matrix.fn}</b>
                    <small>False negative</small>
                  </div>
                  <div className="matrix-cell correct">
                    <b>{matrix.tp}</b>
                    <small>True positive</small>
                  </div>
                </div>
              </div>
              <p className="matrix-note">
                All four cells total {metrics.total} illustrative evaluation
                samples.
              </p>
            </>
          ) : (
            <div className="analysis-empty">
              <span className="empty-icon">
                <Icon name="grid" size={25} />
              </span>
              <h4>A place for every prediction.</h4>
              <p>Run the selection demo to reveal the example matrix.</p>
            </div>
          )}
        </section>
        <section className="card evaluation-card">
          <div className="card-heading">
            <div className="card-title">
              <Icon name="layers" size={18} />
              <h3>Selected vs all features</h3>
            </div>
            <span className="detail-caption">SVM · demo comparison</span>
          </div>
          <div className="table-scroll">
            <table className="data-table comparison-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>Selected subset</th>
                  <th>All 12 features</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Accuracy", pct(metrics.accuracy), pct(baseline.accuracy)],
                  [
                    "Precision",
                    pct(metrics.precision),
                    pct(baseline.precision),
                  ],
                  ["Recall", pct(metrics.recall), pct(baseline.recall)],
                  ["F1 score", metrics.f1.toFixed(3), baseline.f1.toFixed(3)],
                  ["Feature count", String(selected.length), "12"],
                ].map((row) => (
                  <tr key={row[0]}>
                    <td>{row[0]}</td>
                    <td className="selected-score">
                      {run.done ? row[1] : "—"}
                    </td>
                    <td>{run.done ? row[2] : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="selection-chips">
            {run.done ? (
              selected.map((id) => (
                <span key={id}>
                  <Icon name="check" size={12} />
                  {CANDIDATES.find((f) => f.id === id)?.name}
                </span>
              ))
            ) : (
              <p>Selected feature names will appear here after the demo.</p>
            )}
          </div>
          <div className="preview-note">
            <Icon name="info" size={15} />
            Scores are derived from fixtures. A smaller subset is not guaranteed
            to improve real model accuracy.
          </div>
        </section>
      </div>
    </div>
  );
}
