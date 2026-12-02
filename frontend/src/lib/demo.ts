/** Frontend sample fixtures. These do not run computer-vision or learning algorithms. */
export type Region = {
  id: string;
  kind: "ellipse" | "rectangle";
  x: number;
  y: number;
  a: number;
  b: number;
  color: string;
};
export const REGIONS: Region[] = [
  {
    id: "R01",
    kind: "ellipse",
    x: 118,
    y: 115,
    a: 43,
    b: 31,
    color: "#afd3b1",
  },
  {
    id: "R02",
    kind: "ellipse",
    x: 317,
    y: 100,
    a: 33,
    b: 33,
    color: "#d8bb84",
  },
  {
    id: "R03",
    kind: "rectangle",
    x: 520,
    y: 70,
    a: 86,
    b: 55,
    color: "#95bac7",
  },
  {
    id: "R04",
    kind: "ellipse",
    x: 685,
    y: 153,
    a: 37,
    b: 51,
    color: "#bdd196",
  },
  {
    id: "R05",
    kind: "rectangle",
    x: 125,
    y: 291,
    a: 105,
    b: 70,
    color: "#c5a5a0",
  },
  {
    id: "R06",
    kind: "ellipse",
    x: 380,
    y: 314,
    a: 59,
    b: 36,
    color: "#9fc4b6",
  },
  {
    id: "R07",
    kind: "ellipse",
    x: 610,
    y: 350,
    a: 47,
    b: 29,
    color: "#c3b898",
  },
  {
    id: "R08",
    kind: "ellipse",
    x: 463,
    y: 202,
    a: 16,
    b: 12,
    color: "#c1caca",
  },
];
export function regionMetrics(region: Region) {
  const { a, b, kind } = region;
  const area = kind === "rectangle" ? a * b : Math.PI * a * b;
  const h = ((a - b) / (a + b)) ** 2;
  const perimeter =
    kind === "rectangle"
      ? 2 * (a + b)
      : Math.PI * (a + b) * (1 + (3 * h) / (10 + Math.sqrt(4 - 3 * h)));
  return {
    area,
    perimeter,
    circularity: Math.min(1, (4 * Math.PI * area) / perimeter ** 2),
    aspectRatio: a / b,
  };
}
export function eligibleRegions(minArea: number) {
  return REGIONS.filter((region) => regionMetrics(region).area >= minArea);
}
export const PALETTE = [
  { hex: "#355c50", weight: 32, name: "Forest" },
  { hex: "#829e8e", weight: 25, name: "Sage" },
  { hex: "#bdc9b6", weight: 20, name: "Mist" },
  { hex: "#d8bb84", weight: 14, name: "Sand" },
  { hex: "#556f7c", weight: 9, name: "Slate" },
];
export function samplePalette(k: number) {
  const n = Math.max(2, Math.min(5, Math.round(k))),
    entries = PALETTE.slice(0, n).map((p) => ({ ...p }));
  const remainder = 100 - entries.reduce((sum, p) => sum + p.weight, 0);
  entries[0].weight += remainder;
  return entries;
}
export const CANDIDATES = [
  { id: "area", name: "Region area", group: "Shape", rank: 0.97 },
  { id: "perimeter", name: "Perimeter", group: "Shape", rank: 0.76 },
  { id: "circularity", name: "Circularity", group: "Shape", rank: 0.92 },
  { id: "aspect_ratio", name: "Aspect ratio", group: "Shape", rank: 0.67 },
  { id: "object_count", name: "Object count", group: "Shape", rank: 0.55 },
  { id: "mean_r", name: "Mean red", group: "Color", rank: 0.47 },
  { id: "mean_g", name: "Mean green", group: "Color", rank: 0.64 },
  { id: "mean_b", name: "Mean blue", group: "Color", rank: 0.43 },
  { id: "contrast", name: "GLCM contrast", group: "Texture", rank: 0.95 },
  { id: "homogeneity", name: "GLCM homogeneity", group: "Texture", rank: 0.91 },
  { id: "energy", name: "GLCM energy", group: "Texture", rank: 0.84 },
  { id: "lbp_entropy", name: "LBP entropy", group: "Texture", rank: 0.89 },
] as const;
export function chooseDemoFeatures(
  enabled: readonly string[],
  penalty: number,
): string[] {
  const ranked = CANDIDATES.filter((f) => enabled.includes(f.id)).sort(
    (a, b) => b.rank - a.rank,
  );
  if (!ranked.length) return [];
  const fraction = Math.max(0.25, Math.min(0.9, 0.9 - penalty * 0.65));
  return ranked
    .slice(0, Math.max(1, Math.round(ranked.length * fraction)))
    .map((f) => f.id);
}
export type Confusion = { tn: number; fp: number; fn: number; tp: number };
export function classificationMetrics(matrix: Confusion) {
  const { tn, fp, fn, tp } = matrix,
    total = tn + fp + fn + tp;
  const precision = tp + fp ? tp / (tp + fp) : 0,
    recall = tp + fn ? tp / (tp + fn) : 0;
  return {
    total,
    accuracy: total ? (tn + tp) / total : 0,
    precision,
    recall,
    f1:
      precision + recall ? (2 * precision * recall) / (precision + recall) : 0,
  };
}
export function demoConfusion(selectedCount: number): Confusion {
  if (selectedCount >= 5) return { tn: 11, fp: 1, fn: 1, tp: 11 };
  if (selectedCount >= 3) return { tn: 11, fp: 1, fn: 2, tp: 10 };
  return { tn: 9, fp: 3, fn: 3, tp: 9 };
}
export function downloadJSON(value: unknown, filename: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
