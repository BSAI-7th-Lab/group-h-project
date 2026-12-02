# SwarmVision Inspector frontend

React + TypeScript + Vite frontend for the five-member SwarmVision Inspector project.

## Start locally

Open this `frontend` folder in VS Code. In Terminal > New Terminal, run:

```powershell
npm install
npm run dev
```

Open the Local address printed by Vite. Keep its terminal running.

## Four screens

1. **Preprocess:** denoising, enhancement, sharpening; simulated convergence and comparison.
2. **Defect inspection:** browser-local image previews, sample pipeline, illustrative defect overlays and a configurable demo verdict.
3. **Feature analysis:** shapes and counting, color palette, and texture descriptors. Minimum-area filtering and shape measurements are computed from SVG primitives. Color/texture values are illustrative fixtures.
4. **Feature selection & classifier:** selectable feature pool, sample Binary PSO settings, simulated history, confusion matrix, baseline comparison and JSON export.

## Scope and honesty

This is Nayab's React UI work (GG-10), not the implementation of the other members' CV algorithms. No optimizer, segmentation, contour extraction, GLCM/LBP extraction, or model training is performed here. All model scores are computed from explicitly synthetic confusion-matrix fixtures. Uploaded images remain in the browser and are only previewed. Feature analysis disables extraction for uploaded images until backend integration.

Planned modules in the sidebar are not active. The existing two screens are preserved. No new runtime dependencies were added.

## Checks

```powershell
npm test
npm run build
```

Tests cover synthetic geometry, area-filtered counts, palette totals, constrained feature selection, and confusion-matrix calculations. `.test-build`, `dist`, `node_modules`, and environment files are ignored by Git.

See `UI_SCREENS.md` for ownership and integration notes.
