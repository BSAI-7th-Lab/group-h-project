import { useId } from "react";
export default function TrendChart({
  data,
  total,
}: {
  data: number[];
  total: number;
}) {
  const id = useId().replace(/:/g, "");
  const W = 640,
    H = 180,
    L = 44,
    R = 15,
    T = 15,
    B = 31;
  const x = (i: number) => L + (i / Math.max(total - 1, 1)) * (W - L - R),
    y = (v: number) => H - B - ((v - 0.6) / 0.4) * (H - T - B);
  const points = data.map((v, i) => `${x(i)},${y(v)}`).join(" "),
    last = data.length - 1;
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="trend-chart"
      role="img"
      aria-label={
        data.length
          ? "Simulated feature-selection fitness history"
          : "Empty demo fitness chart"
      }
    >
      <defs>
        <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
          <stop stopColor="#30906c" stopOpacity=".18" />
          <stop offset="1" stopColor="#30906c" stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0.6, 0.7, 0.8, 0.9, 1].map((v) => (
        <g key={v}>
          <line
            x1={L}
            x2={W - R}
            y1={y(v)}
            y2={y(v)}
            stroke="#e4ece7"
            strokeDasharray="4 5"
          />
          <text x={L - 11} y={y(v) + 4} textAnchor="end">
            {v.toFixed(1)}
          </text>
        </g>
      ))}
      {[0, Math.round(total / 2), total].map((v) => (
        <text
          x={L + (v / total) * (W - L - R)}
          y={H - 8}
          key={v}
          textAnchor={v === 0 ? "start" : v === total ? "end" : "middle"}
        >
          {v}
        </text>
      ))}
      {data.length > 0 ? (
        <>
          <polygon
            points={`${L},${H - B} ${points} ${x(last)},${H - B}`}
            fill={`url(#${id})`}
          />
          <polyline
            points={points}
            fill="none"
            stroke="#2a8663"
            strokeWidth="2.5"
            strokeLinejoin="round"
          />
          <circle
            cx={x(last)}
            cy={y(data[last])}
            r="4"
            fill="#2a8663"
            stroke="white"
            strokeWidth="2"
          />
        </>
      ) : (
        <text className="trend-empty" x={W / 2} y={H / 2} textAnchor="middle">
          Run the demo to explore the selection history
        </text>
      )}
    </svg>
  );
}
