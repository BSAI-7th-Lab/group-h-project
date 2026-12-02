import { useId } from "react";
import { REGIONS, regionMetrics, samplePalette } from "../lib/demo";
export default function FeatureScene({
  mode,
  minArea,
  showContours,
  showLabels,
  done,
  colors = 4,
  source = "",
}: {
  mode: "shape" | "color" | "texture";
  minArea: number;
  showContours: boolean;
  showLabels: boolean;
  done: boolean;
  colors?: number;
  source?: string;
}) {
  const id = useId().replace(/:/g, "");
  if (source)
    return (
      <img
        src={source}
        className="feature-upload-preview"
        alt="Uploaded image, preview only; backend analysis is not connected"
      />
    );
  if (mode === "color")
    return (
      <svg
        className="feature-scene"
        viewBox="0 0 800 480"
        role="img"
        aria-label="Synthetic textile color swatches"
      >
        <defs>
          <pattern id={id} width="6" height="6" patternUnits="userSpaceOnUse">
            <path
              d="M0 1H6M1 0V6"
              stroke="#ffffff"
              strokeOpacity=".13"
              strokeWidth="1"
            />
          </pattern>
        </defs>
        <rect width="800" height="480" fill="#e4e9e2" />
        {Array.from({ length: 100 }, (_, i) => {
          const palette = done ? samplePalette(colors) : samplePalette(5);
          const target = (i * 37) % 100;
          let cumulative = 0;
          const p = palette.find((c) => {
            cumulative += c.weight;
            return target < cumulative;
          })!;
          return (
            <g
              key={i}
              transform={`translate(${33 + (i % 10) * 74},${32 + Math.floor(i / 10) * 42})`}
            >
              <rect width="66" height="34" rx="3" fill={p.hex} />
              <rect width="66" height="34" rx="3" fill={`url(#${id})`} />
              <path
                d="M3 32h60"
                stroke="#000"
                strokeOpacity=".08"
                strokeWidth="2"
              />
            </g>
          );
        })}
      </svg>
    );
  if (mode === "texture")
    return (
      <svg
        className="feature-scene"
        viewBox="0 0 800 480"
        role="img"
        aria-label="Synthetic fabric texture with illustrative local analysis windows"
      >
        <image
          href="/fabric-clean.png"
          width="800"
          height="480"
          preserveAspectRatio="none"
        />
        {done &&
          [
            [150, 100],
            [420, 190],
            [270, 320],
          ].map(([x, y], i) => (
            <g key={i}>
              <rect
                x={x}
                y={y}
                width="120"
                height="90"
                rx="3"
                fill="#c5f78d15"
                stroke="#dbf8b5"
                strokeWidth="2"
              />
              <path
                d={`M${x + 40} ${y}v90m40-90v90M${x} ${y + 30}h120m-120 30h120`}
                stroke="#efffd0"
                strokeOpacity=".5"
              />
              <rect
                x={x}
                y={y - 25}
                width="93"
                height="25"
                rx="3"
                fill="#24483d"
              />
              <text x={x + 9} y={y - 8} fill="white" fontSize="12">
                Window {i + 1}
              </text>
            </g>
          ))}
      </svg>
    );
  return (
    <svg
      className="feature-scene"
      viewBox="0 0 800 480"
      role="img"
      aria-label="Eight synthetic regions; geometry and displayed counts are computed from this sample"
    >
      <image
        href="/fabric-clean.png"
        width="800"
        height="480"
        preserveAspectRatio="none"
      />
      <rect width="800" height="480" fill="#193e35" opacity=".48" />
      {REGIONS.map((r) => {
        const included = regionMetrics(r).area >= minArea;
        const cx = r.kind === "ellipse" ? r.x : r.x + r.a / 2,
          cy = r.kind === "ellipse" ? r.y : r.y + r.b / 2;
        const stroke =
          done && showContours && included ? "#d7fc9d" : "#e5ece338";
        return (
          <g key={r.id} opacity={done && !included ? 0.25 : 1}>
            {r.kind === "ellipse" ? (
              <ellipse
                cx={r.x}
                cy={r.y}
                rx={r.a}
                ry={r.b}
                fill={r.color}
                stroke={stroke}
                strokeWidth={done && showContours ? 3 : 1}
              />
            ) : (
              <rect
                x={r.x}
                y={r.y}
                width={r.a}
                height={r.b}
                rx="2"
                fill={r.color}
                stroke={stroke}
                strokeWidth={done && showContours ? 3 : 1}
              />
            )}
            <path
              d={`M${cx - 10} ${cy}h20m-10-10v20`}
              stroke="#233b32"
              strokeOpacity=".25"
            />
            {done && showLabels && included && (
              <g>
                <rect
                  x={cx - 21}
                  y={cy - 11}
                  width="42"
                  height="22"
                  rx="4"
                  fill="#173e32"
                />
                <text
                  x={cx}
                  y={cy + 4}
                  fontSize="12"
                  fill="#e2ffb5"
                  textAnchor="middle"
                >
                  {r.id}
                </text>
              </g>
            )}
          </g>
        );
      })}
    </svg>
  );
}
