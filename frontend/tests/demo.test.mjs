import test from "node:test";
import assert from "node:assert/strict";
import {
  REGIONS,
  regionMetrics,
  eligibleRegions,
  samplePalette,
  CANDIDATES,
  chooseDemoFeatures,
  classificationMetrics,
  demoConfusion,
} from "../.test-build/demo.js";

test("minimum-area filtering changes the synthetic object count at real boundaries", () => {
  assert.equal(eligibleRegions(500).length, 8);
  assert.equal(eligibleRegions(1200).length, 7);
  assert.equal(eligibleRegions(6000).length, 2);
  const area = regionMetrics(REGIONS[0]).area;
  assert.ok(eligibleRegions(area).some((r) => r.id === REGIONS[0].id));
  assert.ok(!eligibleRegions(area + 0.01).some((r) => r.id === REGIONS[0].id));
});
test("circle and rectangle measurements use correct geometry", () => {
  const base = { id: "test", x: 0, y: 0, color: "#fff" };
  const circle = regionMetrics({ ...base, kind: "ellipse", a: 10, b: 10 });
  assert.ok(Math.abs(circle.area - 100 * Math.PI) < 1e-10);
  assert.ok(Math.abs(circle.perimeter - 20 * Math.PI) < 1e-10);
  assert.ok(Math.abs(circle.circularity - 1) < 1e-10);
  const rectangle = regionMetrics({ ...base, kind: "rectangle", a: 10, b: 20 });
  assert.equal(rectangle.area, 200);
  assert.equal(rectangle.perimeter, 60);
  assert.equal(rectangle.aspectRatio, 0.5);
});
test("every palette has the requested count and sums to 100 percent", () => {
  for (let k = 2; k <= 5; k++) {
    const p = samplePalette(k);
    assert.equal(p.length, k);
    assert.equal(
      p.reduce((n, c) => n + c.weight, 0),
      100,
    );
  }
  assert.equal(samplePalette(-1).length, 2);
  assert.equal(samplePalette(8).length, 5);
});
test("feature selection respects the candidate pool and increasing penalty", () => {
  const all = CANDIDATES.map((f) => f.id);
  assert.ok(
    chooseDemoFeatures(all, 1).length < chooseDemoFeatures(all, 0).length,
  );
  assert.deepEqual(chooseDemoFeatures([], 0), []);
  assert.deepEqual(chooseDemoFeatures(["energy"], 1), ["energy"]);
  const subset = ["mean_r", "contrast", "homogeneity"];
  assert.ok(chooseDemoFeatures(subset, 0.3).every((id) => subset.includes(id)));
  assert.equal(
    new Set(chooseDemoFeatures(all, 0.3)).size,
    chooseDemoFeatures(all, 0.3).length,
  );
});
test("reported classifier scores agree with all sample confusion matrices", () => {
  for (let count = 1; count <= 12; count++) {
    const matrix = demoConfusion(count),
      m = classificationMetrics(matrix);
    assert.equal(m.total, 24);
    assert.equal(m.accuracy, (matrix.tn + matrix.tp) / 24);
    assert.equal(matrix.tn + matrix.fp, 12);
    assert.equal(matrix.fn + matrix.tp, 12);
    assert.ok(m.f1 >= 0 && m.f1 <= 1);
  }
  const m = classificationMetrics({ tn: 11, fp: 1, fn: 1, tp: 11 });
  assert.ok(Math.abs(m.accuracy - 22 / 24) < 1e-10);
  assert.ok(Math.abs(m.f1 - 11 / 12) < 1e-10);
  assert.deepEqual(classificationMetrics({ tn: 0, fp: 0, fn: 0, tp: 0 }), {
    total: 0,
    accuracy: 0,
    precision: 0,
    recall: 0,
    f1: 0,
  });
});
