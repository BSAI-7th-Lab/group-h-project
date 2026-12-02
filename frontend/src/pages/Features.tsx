import { useEffect, useRef, useState } from "react";
import Icon from "../components/Icon";
import Slider from "../components/Slider";
import FeatureScene from "../components/FeatureScene";
import useDemoRun from "../hooks/useDemoRun";
import {
  downloadJSON,
  eligibleRegions,
  regionMetrics,
  REGIONS,
  samplePalette,
} from "../lib/demo";
type Mode = "shape" | "color" | "texture";
const TABS: { id: Mode; label: string; icon: string }[] = [
  { id: "shape", label: "Shapes & counting", icon: "scan" },
  { id: "color", label: "Color analysis", icon: "sun" },
  { id: "texture", label: "Texture analysis", icon: "layers" },
];
const TEXT: Record<Mode, string> = {
  shape:
    "Explore contours, region geometry, and object counts on a synthetic mask.",
  color: "Explore a sample palette and the distribution of its color groups.",
  texture:
    "Explore how GLCM and LBP descriptors will be presented in the interface.",
};
export default function Features() {
  const [mode, setMode] = useState<Mode>("shape"),
    [minArea, setMinArea] = useState(1200),
    [colors, setColors] = useState(4),
    [distance, setDistance] = useState(1),
    [angle, setAngle] = useState("0");
  const [showContours, setShowContours] = useState(true),
    [showLabels, setShowLabels] = useState(true),
    [source, setSource] = useState(""),
    [filename, setFilename] = useState("synthetic_regions.svg"),
    [error, setError] = useState("");
  const file = useRef<HTMLInputElement>(null);
  const run = useDemoRun(30);
  const regions = eligibleRegions(minArea),
    palette = samplePalette(colors);
  useEffect(
    () => () => {
      if (source) URL.revokeObjectURL(source);
    },
    [source],
  );
  const reset = run.reset;
  const useSample = () => {
    setSource("");
    setFilename(
      mode === "shape"
        ? "synthetic_regions.svg"
        : mode === "color"
          ? "textile_swatches.svg"
          : "fabric_texture.png",
    );
    setError("");
    reset();
  };
  const changeMode = (next: Mode) => {
    setMode(next);
    setFilename(
      source
        ? filename
        : next === "shape"
          ? "synthetic_regions.svg"
          : next === "color"
            ? "textile_swatches.svg"
            : "fabric_texture.png",
    );
    reset();
  };
  const exportFeatures = () =>
    downloadJSON(
      {
        source: "synthetic_frontend_fixture",
        mode,
        backend_connected: false,
        parameters: {
          min_area: minArea,
          palette_size: colors,
          distance,
          angle: +angle,
        },
        ...(mode === "shape"
          ? {
              count: regions.length,
              regions: regions.map((r) => ({ id: r.id, ...regionMetrics(r) })),
            }
          : mode === "color"
            ? { palette }
            : { illustrative_descriptors: texture }),
        note:
          mode === "shape"
            ? "Geometry computed from SVG primitives; no image segmentation performed."
            : "Illustrative data only; not an image-analysis result.",
      },
      "swarmvision-demo-features.json",
    );
  const texture = {
    contrast: +(1.72 + distance * 0.18 + (+angle / 90) * 0.12).toFixed(3),
    homogeneity: +(0.89 - distance * 0.025).toFixed(3),
    energy: +(0.74 - distance * 0.04).toFixed(3),
    lbp_entropy: +(3.19 + distance * 0.12).toFixed(3),
  };
  const covered =
    (regions.reduce((sum, r) => sum + regionMetrics(r).area, 0) / (800 * 480)) *
    100;
  return (
    <div className="new-screen features-screen">
      <div className="section-toolbar">
        <div
          className="module-tabs"
          role="tablist"
          aria-label="Feature analysis module"
        >
          {TABS.map((t) => (
            <button
              key={t.id}
              role="tab"
              aria-selected={mode === t.id}
              className={mode === t.id ? "active" : ""}
              disabled={run.running}
              onClick={() => changeMode(t.id)}
            >
              <Icon name={t.icon} size={17} />
              {t.label}
            </button>
          ))}
        </div>
        <button
          className="text-button"
          disabled={!run.done || !!source}
          onClick={exportFeatures}
        >
          <Icon name="download" size={16} />
          Export features
        </button>
      </div>
      <div className="screen-notice">
        <Icon name="info" size={17} />
        <p>
          <b>Feature workspace preview</b>
          <span>
            Geometry is calculated from synthetic shapes. Color and texture
            values are illustrative. Real image analysis will come from the
            backend.
          </span>
        </p>
        <span className="new-badge">NEW SCREEN</span>
      </div>
      <div className="workbench">
        <section className="card settings feature-settings">
          <div className="card-heading">
            <div className="card-title">
              <span className="icon-tile">
                <Icon name="grid" size={18} />
              </span>
              <h3>Feature configuration</h3>
            </div>
          </div>
          <p className="description">{TEXT[mode]}</p>
          <label className="field">
            <span>Input source</span>
            <select
              value={source ? "upload" : "sample"}
              disabled={run.running}
              onChange={(e) => {
                if (e.target.value === "upload") file.current?.click();
                else useSample();
              }}
            >
              <option value="sample">Built-in synthetic sample</option>
              <option value="upload">Upload preview only</option>
            </select>
          </label>
          <button
            className="button secondary upload-feature"
            disabled={run.running}
            onClick={() => file.current?.click()}
          >
            <Icon name="upload" size={17} />
            Upload image preview
          </button>
          <input
            hidden
            ref={file}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!f) return;
              if (
                !["image/png", "image/jpeg", "image/webp"].includes(f.type) ||
                f.size > 15 * 1024 * 1024
              ) {
                setError(
                  "Choose a PNG, JPEG, or WebP image smaller than 15 MB.",
                );
                return;
              }
              setSource(URL.createObjectURL(f));
              setFilename(f.name);
              setError("");
              reset();
              e.target.value = "";
            }}
          />
          {error && (
            <p role="alert" className="error-message">
              {error}
            </p>
          )}
          {mode === "shape" ? (
            <>
              <Slider
                disabled={run.running || !!source}
                label="Minimum area (px²)"
                min={500}
                max={6000}
                step={100}
                value={minArea}
                onChange={(v) => {
                  setMinArea(v);
                  reset();
                }}
              />
              <div className="toggle-list">
                <label>
                  <span>Contour outlines</span>
                  <input
                    type="checkbox"
                    checked={showContours}
                    onChange={(e) => setShowContours(e.target.checked)}
                  />
                </label>
                <label>
                  <span>Region labels</span>
                  <input
                    type="checkbox"
                    checked={showLabels}
                    onChange={(e) => setShowLabels(e.target.checked)}
                  />
                </label>
              </div>
              <div className="setting-explainer">
                <Icon name="info" size={15} />
                <p>
                  Small regions below the area limit are excluded from the
                  displayed count.
                </p>
              </div>
            </>
          ) : mode === "color" ? (
            <>
              <Slider
                disabled={run.running || !!source}
                label="Palette groups"
                min={2}
                max={5}
                value={colors}
                onChange={(v) => {
                  setColors(v);
                  reset();
                }}
              />
              <div className="static-parameter">
                <span>Planned optimizer</span>
                <b>PSO quantization</b>
              </div>
              <div className="static-parameter">
                <span>Planned baseline</span>
                <b>K-means</b>
              </div>
              <div className="setting-explainer">
                <Icon name="info" size={15} />
                <p>
                  The demo groups predefined swatches; it does not execute PSO
                  or K-means.
                </p>
              </div>
            </>
          ) : (
            <>
              <Slider
                disabled={run.running || !!source}
                label="GLCM pixel distance"
                min={1}
                max={5}
                value={distance}
                onChange={(v) => {
                  setDistance(v);
                  reset();
                }}
              />
              <label className="field">
                <span>GLCM direction</span>
                <select
                  disabled={run.running || !!source}
                  value={angle}
                  onChange={(e) => {
                    setAngle(e.target.value);
                    reset();
                  }}
                >
                  <option value="0">0° · horizontal</option>
                  <option value="45">45° · diagonal</option>
                  <option value="90">90° · vertical</option>
                  <option value="135">135° · diagonal</option>
                </select>
              </label>
              <div className="static-parameter">
                <span>LBP configuration</span>
                <b>8 points · radius 1</b>
              </div>
              <div className="setting-explainer">
                <Icon name="info" size={15} />
                <p>
                  Descriptors change illustratively with these controls. GLCM
                  and LBP extraction awaits backend integration.
                </p>
              </div>
            </>
          )}
          <button
            className="button primary run-button"
            disabled={run.running || !!source}
            onClick={run.start}
          >
            <Icon name={run.running ? "activity" : "play"} size={18} />
            {run.running
              ? "Preparing sample…"
              : run.done
                ? "Run sample again"
                : "Extract demo features"}
          </button>
          <div className="run-state" role="status">
            <span>
              {source
                ? "Preview only · choose sample to run"
                : run.done
                  ? "Sample features ready"
                  : run.running
                    ? "Preparing demo visualization"
                    : "Ready to explore"}
            </span>
            <span>{Math.round(run.progress)}%</span>
          </div>
          <div className="progress-track">
            <span style={{ width: run.progress + "%" }} />
          </div>
          {source && (
            <button className="sample-button" onClick={useSample}>
              Return to synthetic sample
            </button>
          )}
        </section>
        <div className="results-column">
          <section className="card image-card">
            <div className="card-heading">
              <div className="card-title">
                <span className="icon-tile">
                  <Icon name="scan" size={18} />
                </span>
                <h3>
                  {mode === "shape"
                    ? "Regions & contours"
                    : mode === "color"
                      ? "Color workspace"
                      : "Texture workspace"}
                </h3>
              </div>
              <span className="subtle-badge">
                {source
                  ? "Local preview"
                  : run.done
                    ? "Sample result"
                    : "Synthetic input"}
              </span>
            </div>
            <div className="image-meta">
              <span>
                <Icon name="file" size={14} />
                {filename}
              </span>
              <span>
                {mode === "shape"
                  ? "800 × 480 · synthetic mask"
                  : mode === "color"
                    ? "Predefined textile swatches"
                    : "Synthetic woven texture"}
              </span>
            </div>
            <div className="feature-canvas">
              <FeatureScene
                mode={mode}
                minArea={minArea}
                showContours={showContours}
                showLabels={showLabels}
                done={run.done}
                colors={colors}
                source={source}
              />
              <span className="image-tag left">
                {source ? "UPLOAD PREVIEW" : "SYNTHETIC SAMPLE"}
              </span>
              {run.done && !source && (
                <span className="feature-canvas-tag">
                  <Icon name="check" size={14} />
                  {mode === "shape"
                    ? `${regions.length} regions included`
                    : mode === "color"
                      ? `${colors} palette groups`
                      : "Illustrative descriptor windows"}
                </span>
              )}
            </div>
            <div className="preview-note">
              <Icon name="info" size={14} />
              {source
                ? "Your file stays in the browser. Analysis is disabled until the backend is connected."
                : mode === "shape"
                  ? "Contours and counts describe only the drawn sample regions."
                  : "This visualization demonstrates the interface, not a measured analysis."}
            </div>
          </section>
          <section className="card feature-details">
            <div className="card-heading">
              <div className="card-title">
                <Icon name={mode === "color" ? "sun" : "layers"} size={18} />
                <h3>
                  {mode === "shape"
                    ? "Region measurements"
                    : mode === "color"
                      ? "Palette distribution"
                      : "Texture signature"}
                </h3>
              </div>
              <span className="detail-caption">
                {mode === "shape"
                  ? "Computed sample geometry"
                  : "Illustrative values"}
              </span>
            </div>
            {!run.done || source ? (
              <div className="analysis-empty">
                <span className="empty-icon">
                  <Icon name="grid" size={26} />
                </span>
                <h4>
                  {source
                    ? "Image preview loaded"
                    : "Give details a little context."}
                </h4>
                <p>
                  {source
                    ? "Use the synthetic sample to explore the feature interface."
                    : "Run feature extraction to reveal measurements and descriptors."}
                </p>
              </div>
            ) : mode === "shape" ? (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Region</th>
                      <th>Area (px²)</th>
                      <th>Perimeter (px)</th>
                      <th>Circularity</th>
                      <th>Aspect ratio</th>
                    </tr>
                  </thead>
                  <tbody>
                    {regions.map((r) => {
                      const m = regionMetrics(r);
                      return (
                        <tr key={r.id}>
                          <td>
                            <span
                              className="region-dot"
                              style={{ background: r.color }}
                            />
                            {r.id}
                          </td>
                          <td>{m.area.toFixed(0)}</td>
                          <td>{m.perimeter.toFixed(1)}</td>
                          <td>{m.circularity.toFixed(3)}</td>
                          <td>{m.aspectRatio.toFixed(2)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : mode === "color" ? (
              <div className="palette-results">
                <div className="palette-strip">
                  {palette.map((c) => (
                    <div
                      key={c.hex}
                      style={{ background: c.hex, flex: c.weight }}
                      title={`${c.name}: ${c.weight}%`}
                    />
                  ))}
                </div>
                {palette.map((c) => (
                  <div className="palette-row" key={c.hex}>
                    <span
                      className="color-chip"
                      style={{ background: c.hex }}
                    />
                    <div>
                      <b>{c.name}</b>
                      <small>{c.hex.toUpperCase()}</small>
                    </div>
                    <div className="palette-bar">
                      <span
                        style={{ width: c.weight + "%", background: c.hex }}
                      />
                    </div>
                    <strong>{c.weight}%</strong>
                  </div>
                ))}
              </div>
            ) : (
              <div className="texture-results">
                {Object.entries(texture).map(([key, value]) => (
                  <div key={key}>
                    <span>
                      {
                        (
                          {
                            contrast: "GLCM contrast",
                            homogeneity: "GLCM homogeneity",
                            energy: "GLCM energy",
                            lbp_entropy: "LBP entropy",
                          } as Record<string, string>
                        )[key]
                      }
                    </span>
                    <b>{value.toFixed(3)}</b>
                    <small>
                      {key === "contrast"
                        ? "Local intensity variation"
                        : key === "homogeneity"
                          ? "Similarity of neighboring tones"
                          : key === "energy"
                            ? "Regularity of texture"
                            : "Diversity of local patterns"}
                    </small>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
      <div className="feature-summary">
        <section className="card">
          <span className="metric-label">
            {mode === "shape"
              ? "Objects included"
              : mode === "color"
                ? "Palette groups"
                : "Descriptor families"}
          </span>
          <b>
            {run.done && !source
              ? mode === "shape"
                ? regions.length
                : mode === "color"
                  ? colors
                  : "02"
              : "—"}
          </b>
          <small>
            {mode === "shape"
              ? `Out of ${REGIONS.length} drawn regions`
              : mode === "color"
                ? "Predefined swatch groups"
                : "GLCM + LBP"}
          </small>
        </section>
        <section className="card">
          <span className="metric-label">
            {mode === "shape"
              ? "Included area"
              : mode === "color"
                ? "Color space"
                : "Analysis direction"}
          </span>
          <b>
            {run.done && !source
              ? mode === "shape"
                ? `${covered.toFixed(1)}%`
                : mode === "color"
                  ? "RGB"
                  : `${angle}°`
              : "—"}
          </b>
          <small>
            {mode === "shape"
              ? "Of the synthetic canvas"
              : mode === "color"
                ? "Sample palette representation"
                : "Configured GLCM direction"}
          </small>
        </section>
        <section className="card feature-handoff">
          <span className="icon-tile">
            <Icon name="layers" size={22} />
          </span>
          <div>
            <h3>A foundation for classification</h3>
            <p>
              These feature families form the inputs to the classifier screen.
              Both pages use explicit demo fixtures until the backend is
              connected.
            </p>
          </div>
        </section>
      </div>
    </div>
  );
}
