import { useEffect, useState } from "react";
import Icon, { Logo } from "./components/Icon";
import Preprocess from "./pages/Preprocess";
import Inspect from "./pages/Inspect";
import Features from "./pages/Features";
import Classifier from "./pages/Classifier";
const SCREENS = {
  preprocess: {
    label: "Preprocess",
    title: "Image preprocessing",
    description:
      "Less noise. More detail. A better starting point for every inspection.",
    line: "Small adjustments.",
    emphasis: "Remarkable clarity.",
    tagline: "Explore how swarm algorithms search for better image parameters.",
  },
  inspect: {
    label: "Defect inspection",
    title: "Defect inspection",
    description:
      "Compare, locate, and measure. Turn surface details into clear decisions.",
    line: "Every detail matters.",
    emphasis: "Inspect with confidence.",
    tagline:
      "A guided workflow from reference alignment to a surface-quality verdict.",
  },
  features: {
    label: "Feature analysis",
    title: "Feature analysis",
    description:
      "From surface details to meaningful features. Explore shapes, colors, and texture.",
    line: "See beyond the surface.",
    emphasis: "Discover the details.",
    tagline:
      "Give every contour, color group, and texture pattern a place in your workflow.",
  },
  classifier: {
    label: "Classifier",
    title: "Feature selection & classifier",
    description:
      "Explore compact feature subsets and clear model comparisons in one workspace.",
    line: "Fewer features.",
    emphasis: "More perspective.",
    tagline:
      "Explore how feature selection and classification will work together.",
  },
};
type Screen = keyof typeof SCREENS;
const TEAM = [
  [
    "Nayab Sajid",
    "NS",
    "Frontend & integration",
    "React interface · API integration · project coordination",
  ],
  [
    "Amna Bukhari",
    "AB",
    "Swarm engine & denoising",
    "PSO · Firefly · registration · defect detection",
  ],
  [
    "Eesha Sattar",
    "ES",
    "Image enhancement & shapes",
    "Enhancement · sharpening · contours · counting",
  ],
  [
    "Hafiz M. Saim Khan",
    "SK",
    "Segmentation & analysis",
    "Segmentation · background removal · color · texture",
  ],
  [
    "Sadia Javed",
    "SJ",
    "Edges & classification",
    "ACO · corner detection · Binary PSO · classifier",
  ],
];
export default function App() {
  const [tab, setTab] = useState<Screen>("preprocess");
  const current = SCREENS[tab];
  const [modal, setModal] = useState<"team" | "guide" | null>(null);
  useEffect(() => {
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") setModal(null);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, []);
  useEffect(() => {
    if (!modal) return;
    const previous = document.activeElement as HTMLElement | null;
    const trap = (e: KeyboardEvent) => {
      if (e.key !== "Tab") return;
      const items = document.querySelectorAll<HTMLElement>(
        "[role=dialog] button, [role=dialog] a, [role=dialog] input",
      );
      if (!items.length) return;
      const first = items[0],
        last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", trap);
    return () => {
      document.removeEventListener("keydown", trap);
      previous?.focus();
    };
  }, [modal]);
  return (
    <div className="shell">
      <aside className="sidebar">
        <a
          href="#"
          className="brand"
          onClick={(e) => {
            e.preventDefault();
            setTab("preprocess");
          }}
        >
          <Logo />
          <span>
            SwarmVision<small>INSPECTION INTELLIGENCE</small>
          </span>
        </a>
        <div className="workspace-label">
          <span className="workspace-mark">S</span>
          <div>
            Project workspace<small>Swarm Intelligence Lab</small>
          </div>
          <Icon name="chevron" size={16} />
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          <button
            className={"nav " + (tab === "preprocess" ? "active" : "")}
            onClick={() => setTab("preprocess")}
          >
            <Icon name="sliders" />
            Preprocess<span className="nav-short">01</span>
          </button>
          <button
            className={"nav " + (tab === "inspect" ? "active" : "")}
            onClick={() => setTab("inspect")}
          >
            <Icon name="scan" />
            Defect inspection<span className="nav-short">02</span>
          </button>
          <button
            className={"nav " + (tab === "features" ? "active" : "")}
            onClick={() => setTab("features")}
          >
            <Icon name="grid" />
            Feature analysis<span className="nav-short">03</span>
          </button>
          <button
            className={"nav " + (tab === "classifier" ? "active" : "")}
            onClick={() => setTab("classifier")}
          >
            <Icon name="activity" />
            Classifier<span className="nav-short">04</span>
          </button>
        </nav>
        <div className="nav-label roadmap-label">PROJECT ROADMAP</div>
        <div className="roadmap">
          <div>
            <Icon name="layers" />
            Segment & edges<span>Planned</span>
          </div>
          <div>
            <Icon name="activity" />
            Algorithm arena<span>Planned</span>
          </div>
          <div>
            <Icon name="file" />
            Batch & reports<span>Planned</span>
          </div>
        </div>
        <div className="side-bottom">
          <div className="team-card">
            <div className="eyebrow">BUILT TOGETHER</div>
            <h3>Five minds. One vision.</h3>
            <p>
              A shared vision for smarter
              <br />
              visual inspection.
            </p>
            <div className="avatar-stack">
              {TEAM.map((t) => (
                <span key={t[1]} title={t[0]}>
                  {t[1]}
                </span>
              ))}
            </div>
            <button onClick={() => setModal("team")}>
              Meet the project team
              <Icon name="users" size={15} />
            </button>
          </div>
          <button className="profile" onClick={() => setModal("team")}>
            <span className="avatar">NS</span>
            <span>
              Nayab Sajid<small>Frontend & integration</small>
            </span>
            <Icon name="chevron" size={16} />
          </button>
        </div>
      </aside>
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace
            <Icon name="chevron" size={13} />
            <b>{current.label}</b>
          </div>
          <div className="top-actions">
            <span className="demo-badge">
              <i />
              Interactive demo
            </span>
            <button className="help-button" onClick={() => setModal("guide")}>
              <Icon name="info" size={17} />
              Quick guide
            </button>
            <button
              className="top-avatar"
              onClick={() => setModal("team")}
              aria-label="Open project team"
            >
              NS
            </button>
          </div>
        </header>
        <main>
          <div className="page-heading">
            <div>
              <div className="eyebrow">SWARM-POWERED COMPUTER VISION</div>
              <h1>{current.title}</h1>
              <p>{current.description}</p>
            </div>
            <div className="mode-switch" aria-label="Workspace mode">
              <button
                className={tab !== "inspect" ? "selected" : ""}
                onClick={() => setTab("preprocess")}
              >
                <Icon name="sliders" size={16} />
                Explore
              </button>
              <button
                className={tab === "inspect" ? "selected" : ""}
                onClick={() => setTab("inspect")}
              >
                <Icon name="shield" size={16} />
                Inspect
              </button>
            </div>
          </div>
          <section className="hero">
            <div className="hero-copy">
              <span className="hero-tag">
                <span />
                THE POWER OF COLLECTIVE INTELLIGENCE
              </span>
              <h2>
                {current.line}
                <br />
                <em>{current.emphasis}</em>
              </h2>
              <p>{current.tagline}</p>
            </div>
            <div className="swarm-visual" aria-hidden="true">
              <div className="orbit orbit-one" />
              <div className="orbit orbit-two" />
              <svg viewBox="0 0 300 180">
                <g stroke="#84c5a5" strokeOpacity=".3" fill="none">
                  <path d="M150 90 80 38 36 101 89 150 150 90 216 143 267 71 204 26 150 90 36 101M80 38l124-12 12 117L89 150 80 38m124-12 63 45-117 19" />
                </g>
                {[
                  [150, 90],
                  [80, 38],
                  [36, 101],
                  [89, 150],
                  [216, 143],
                  [267, 71],
                  [204, 26],
                ].map(([x, y], i) => (
                  <g key={i}>
                    <circle
                      cx={x}
                      cy={y}
                      r={i ? 13 : 25}
                      fill={i ? "#254a42" : "#bdfb62"}
                      stroke={i ? "#6fa48f" : "#d8ffa8"}
                    />
                    <circle
                      cx={x}
                      cy={y}
                      r={i ? 4 : 8}
                      fill={i ? "#bdfb62" : "#17362a"}
                    />
                  </g>
                ))}
              </svg>
              <span className="swarm-caption">CONNECTED BY INTELLIGENCE</span>
            </div>
            <div className="hero-facts">
              <div>
                <b>15</b>
                <span>
                  vision modules
                  <span className="planned-text">in the project scope</span>
                </span>
              </div>
              <div>
                <b>04</b>
                <span>
                  swarm methods
                  <span className="planned-text">PSO · FA · ACO · BPSO</span>
                </span>
              </div>
            </div>
          </section>
          {tab === "preprocess" ? (
            <Preprocess />
          ) : tab === "inspect" ? (
            <Inspect />
          ) : tab === "features" ? (
            <Features />
          ) : (
            <Classifier />
          )}
          <footer>
            <span>
              <Icon name="code" size={14} />
              SwarmVision Inspector · Swarm Intelligence Lab
            </span>
            <span>
              UI prototype · Results are simulated · Backend connection pending
            </span>
          </footer>
        </main>
      </div>
      {modal && (
        <div className="modal-backdrop" onClick={() => setModal(null)}>
          <section
            role="dialog"
            aria-modal="true"
            aria-labelledby="modal-title"
            className="modal"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              autoFocus
              className="icon-button close-modal"
              onClick={() => setModal(null)}
              aria-label="Close dialog"
            >
              <Icon name="close" />
            </button>
            <div className="eyebrow">SWARMVISION INSPECTOR</div>
            <h2 id="modal-title">
              {modal === "team"
                ? "Meet the team"
                : "Your workspace, explained."}
            </h2>
            {modal === "team" ? (
              <>
                <p>Five contributors. One connected inspection platform.</p>
                <div className="team-list">
                  {TEAM.map((t) => (
                    <div className="team-person" key={t[1]}>
                      <span className="avatar">{t[1]}</span>
                      <div>
                        <b>{t[0]}</b>
                        <strong>{t[2]}</strong>
                        <small>{t[3]}</small>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <div className="guide-list">
                <h3>Explore an image</h3>
                <p>
                  Choose Denoising, Enhancement, or Sharpening. Adjust the
                  settings and run the demo. Drag the comparison slider to
                  explore the preview.
                </p>
                <h3>Try an inspection</h3>
                <p>
                  Use the sample pair or upload two images, choose a defect
                  tolerance, and run the illustrated workflow. Uploaded files
                  stay in your browser.
                </p>
                <h3>Explore features and classification</h3>
                <p>
                  Feature Analysis includes shapes, counting, color, and texture
                  views. Classifier lets you choose a candidate feature pool,
                  run an illustrative Binary PSO selection, and inspect a sample
                  confusion matrix. Exports are labelled JSON demo data.
                </p>
                <h3>Understand the results</h3>
                <p>
                  This frontend uses a synthetic fabric sample and illustrative
                  metrics. Swarm algorithms, real defect detection, and PDF
                  reports require the Python backend.
                </p>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
